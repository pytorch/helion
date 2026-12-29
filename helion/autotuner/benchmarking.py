from __future__ import annotations

import abc
from collections import Counter
import contextlib
import contextvars
import dataclasses
import functools
import gc
import glob
import itertools
import logging
import math
import os
import statistics
import sys
import tempfile
import time
from types import MethodType
from typing import TYPE_CHECKING
from typing import Any
from typing import Callable
from typing import Literal
from typing import NamedTuple
from typing import Protocol
from typing import TypedDict
from typing import TypeVar
from typing import cast
import weakref

import torch
import torch.autograd.profiler as autograd_profiler
import torch.distributed as dist
from torch.profiler import ProfilerActivity
from torch.profiler import profile
from torch.profiler import supported_activities
from torch.utils._pytree import tree_flatten

from ..runtime.settings import _env_get_bool
from ..runtime.settings import is_pallas_interpret
from .logger import match_device_out_of_memory
from .logger import match_unrecoverable_runtime_error
from .progress_bar import iter_with_progress
from helion._dist_utils import all_gather_object
from helion._dist_utils import all_ranks_agree
from helion._dist_utils import sync_object

if TYPE_CHECKING:
    from collections.abc import Iterator
    from collections.abc import Sequence

    from .logger import AutotuningLogger

T = TypeVar("T")

_log = logging.getLogger(__name__)
_BENCHMARK_CUDAGRAPH_ENV = "HELION_BENCHMARK_CUDAGRAPH"
# HELION_AUTOTUNE_L2_FLUSH=0 times candidates with their operands L2-resident
# (back-to-back calls, no cache clear between them), the regime of a kernel
# sequence whose small operands were just produced; the default flushes L2
# before every timed call (the streamed-once regime tritonbench measures).
_L2_FLUSH_ENV = "HELION_AUTOTUNE_L2_FLUSH"
_L2_FLUSH_REPLAY_LITERALS = frozenset({"replay", "batch", "burst"})
# ``replay`` mode sizes a batch to about this much back-to-back kernel time,
# the sweep harness's 16-call burst for kernels up to ~64 us ...
_REPLAY_BATCH_TARGET_US = 1024.0
# A batched graph keeps every call's outputs alive (a real sequence of calls
# writes distinct tensors; reusing one output buffer keeps the writes
# L2-resident and under-reads store-bound kernels), so its pool is ``calls``
# times one call's allocations and is capped to this share of free memory.
_BATCH_MEMORY_FRACTION = 0.25
# ``replay`` mode then grows the batch by powers of two until one replay takes
# at least this long (the catalogue's ``graph_long_ms`` rule: CUDA event times
# are quantized to 1.953 us on B200, so a 48 us replay of sixteen 3 us calls
# reads in 4% steps and its first call's cold start is a sixteenth of the
# reading), at most ``_REPLAY_BATCH_MAX_CALLS`` calls and within the memory
# guard.
_REPLAY_BATCH_MIN_REPLAY_US = 400.0
_REPLAY_BATCH_MAX_CALLS = 256


# The regime of the final selection's steady windows; unset derives it from
# the search regime and the backend's default (see
# ``final_selection_l2_flush_mode``).
_FINAL_L2_FLUSH_ENV = "HELION_AUTOTUNE_FINAL_L2_FLUSH"
_L2_FLUSH_MODES = ("call", "off", "replay", "kernel")
# ``kernel`` mode times at most this many flushed calls per window, after a
# warmup traced in the same session (an idle gap before the timed calls,
# such as a session start's, lets the device run 3-5% fast for tens of
# milliseconds).
_KERNEL_TIMER_MAX_CALLS = 1000
# Back-to-back flushed calls that size a ``kernel`` window: a single call
# after a session stop reads up to 3x long.
_KERNEL_TIMER_ESTIMATE_CALLS = 5
# The trace events of one flush, read once per process; zero (another tool
# holds the CUDA activity API) disables the kernel timer.
_flush_trace: int | None = None
# The same for a flush followed by the sweep (``l2_flush_sweep``).
_flush_sweep_trace: int | None = None
# Whether the timers follow every L2 flush with the sweep that displaces
# lines pinned with evict-last hints (``l2_flush_sweep``).
_L2_FLUSH_SWEEP: contextvars.ContextVar[bool] = contextvars.ContextVar(
    "helion_l2_flush_sweep", default=False
)
# The regime the final selection selects by (see
# ``final_selection_second_regime``): ``auto`` (unset) ranks in the final
# selection's regime and, when that is a warm one (``replay`` / ``off``),
# breaks ties within the policy's noise band by a per-call-flushed column;
# ``call`` / ``replay`` / ``0`` / ``kernel`` select by that regime's column
# outright.
_TARGET_REGIME_ENV = "HELION_AUTOTUNE_TARGET_REGIME"


def _l2_flush_mode() -> str:
    """How timed replays treat L2 (``HELION_AUTOTUNE_L2_FLUSH``).

    ``call`` (the default, any true literal): flush before every timed call,
    inside batches too, and subtract the flush-only graph. ``off`` (any false
    literal): never flush; the operands stay L2-resident. ``replay``: flush
    once before each timed replay of a batch of back-to-back calls and never
    inside it — the regime of a kernel sequence that starts cold, which is
    what the sweep harness times (a 16-call graph after an L2 flush) and
    where pipeline depth, epilogue ring depth and dependent-launch overlap
    separate candidates that read alike resident or per-call flushed.
    ``kernel``: for the search the same as ``call``; it names the CUDA
    activity trace as the timer of the final selection's steady windows
    (``final_selection_l2_flush_mode``).  Which timer reads a search's own
    per-call-flushed candidates is not this variable's to say: the search
    chooses (``PopulationBasedSearch._settle_candidate_timer``).

    Every regime times a candidate alone. A kernel that runs behind other
    kernels meets its operands as they left them, which no regime here
    reproduces: resident (``off``) only where the operands fit in L2 and
    nothing else was read, flushed (``call``) only for a sequence's first
    kernel. A harness that knows the sequence names the kernels that run
    before the candidate as a prelude (``benchmark_prelude.timed_behind``,
    internal: there is no variable or setting for it), and the per-call
    flushed regimes then run that work between the flush and every timed
    call (``do_bench``'s ``prelude``).
    """
    mode = _l2_flush_mode_from_env(_L2_FLUSH_ENV) or "call"
    # The kernel timer serves the final selection's steady windows; the
    # search's interleaved and batched timers keep the per-call flush.
    return "call" if mode == "kernel" else mode


def _l2_flush_mode_from_env(name: str) -> str | None:
    """The regime an environment variable names, ``None`` when it is unset."""
    raw = os.environ.get(name)
    if raw is None or not raw.strip():
        return None
    lowered = raw.strip().lower()
    if lowered in _L2_FLUSH_REPLAY_LITERALS:
        return "replay"
    if lowered in ("call", "kernel"):
        return lowered
    return "call" if _env_get_bool(name, default=True) else "off"


def _resolve_l2_flush_mode(override: str | None) -> str:
    """The regime a timer runs in: ``override`` when the caller names one
    (the final selection), else ``HELION_AUTOTUNE_L2_FLUSH``."""
    if override is None:
        return _l2_flush_mode()
    if override not in _L2_FLUSH_MODES:
        raise ValueError(
            f"l2_flush_mode must be one of {_L2_FLUSH_MODES}, got {override!r}"
        )
    return override


def times_replay_bursts() -> bool:
    """Whether a search times its candidates as bursts of back-to-back calls
    behind one L2 flush: the ``replay`` regime with the calls replayed from a
    CUDA graph (``HELION_BENCHMARK_CUDAGRAPH=1``; without the graph the
    regime flushes before every call, as ``call`` does). In a burst a call
    is launched while the one before it still runs, so what a config does
    about its launch shows in the reading (``_back_to_back_batch_calls``);
    behind a flush it does not. This is what the environment asks for, not
    what a timer did: where no graph can be captured, or a batch comes down
    to one call (its memory guard, a capture that fails), the calls are
    timed one at a time all the same."""
    return _l2_flush_mode() == "replay" and _env_get_bool(
        _BENCHMARK_CUDAGRAPH_ENV, default=False
    )


def final_selection_l2_flush_mode(backend_default: str | None = None) -> str:
    """The regime the final selection times its finalists in.

    The search's candidate timings rank the population in the regime of
    ``HELION_AUTOTUNE_L2_FLUSH``. Its resident regime (``off``) is quick and
    tells most candidates apart, but configs that tie with their operands
    L2-resident separate once each burst of back-to-back calls starts cold
    (the first call streams the operands in: pipeline and epilogue ring
    depth, launch geometry and dependent-launch overlap all show), and that
    is the regime a deployed kernel sequence and the sweep harness's
    flushed 16-call graph run in. The final selection therefore times its
    shortlist and finalists in the ``replay`` regime whenever the search
    runs resident; the per-call flush (default) and ``replay`` searches keep
    their own regime. A backend may name the regime that replaces the
    default per-call flush (``backend_default``: CuTe times its finalists by
    their trace kernel durations, ``kernel``; a search hands its backend's
    regime on unless its CUDA events resolved its candidates and the
    environment names no regime,
    ``PopulationBasedSearch._events_rank_finalists``).
    ``HELION_AUTOTUNE_FINAL_L2_FLUSH``
    (``0``/``1``/``replay``/``kernel``) names the final selection's regime
    explicitly.
    """
    explicit = _l2_flush_mode_from_env(_FINAL_L2_FLUSH_ENV)
    if explicit is not None:
        return explicit
    # the raw search variable: ``kernel`` reaches the final selection while
    # the search times per-call flushed (``_l2_flush_mode``)
    search = _l2_flush_mode_from_env(_L2_FLUSH_ENV)
    if search is None:
        return backend_default or "call"
    return "replay" if search == "off" else search


def final_selection_target_regime() -> str:
    """The regime the final selection selects by: ``auto`` or one of
    ``_L2_FLUSH_MODES`` (``HELION_AUTOTUNE_TARGET_REGIME``)."""
    raw = os.environ.get(_TARGET_REGIME_ENV)
    if raw is None or not raw.strip() or raw.strip().lower() == "auto":
        return "auto"
    regime = _l2_flush_mode_from_env(_TARGET_REGIME_ENV)
    assert regime is not None
    return regime


def final_selection_regime_named() -> bool:
    """Whether the environment names a regime of the final selection: its
    own (``HELION_AUTOTUNE_FINAL_L2_FLUSH``), the search's, which it then
    follows (``HELION_AUTOTUNE_L2_FLUSH``), or the one it selects by
    (``HELION_AUTOTUNE_TARGET_REGIME``).  A selection whose regimes are all
    the defaults may choose its timer (a search whose CUDA events resolve
    its configs ranks its finalists with them,
    ``PopulationBasedSearch._events_rank_finalists``); a named one is run
    as named."""
    return (
        _l2_flush_mode_from_env(_FINAL_L2_FLUSH_ENV) is not None
        or _l2_flush_mode_from_env(_L2_FLUSH_ENV) is not None
        or final_selection_target_regime() != "auto"
    )


def untraced_regime(regime: str | None) -> str | None:
    """The regime a warmup with ``regime``'s work runs untimed in: the trace
    timer's flushed calls without the trace (a warmup's reading is thrown
    away), else ``regime``."""
    return "call" if regime == "kernel" else regime


def final_selection_second_regime(
    regime: str, backend_default: str | None = None
) -> str | None:
    """The second regime the final selection times its finalists in when it
    ranks them in ``regime``, ``None`` when one column decides.

    A warm regime (``replay``: one flush, then a burst of back-to-back
    calls; ``off``: never flushed) dilutes a kernel's cold start to a
    fraction of a reading, so finalists that differ only in how they
    treat the first call's operands (an L2 eviction hint on a state load,
    a prefetch, a pipeline depth) tie there within the steady windows'
    noise while they differ by 20-40% per call flushed. Under the default
    target (``auto``) the final selection therefore times the finalists
    tied within its tie tolerance per call flushed as well -- in
    ``backend_default`` when that is a per-call flushed regime (``call`` or
    the trace's ``kernel``), else ``call`` -- and lets that cold column
    break the tie; a per-call flushed regime ranks alone (a cold reading
    already carries the warm one's steady state).
    An explicit ``HELION_AUTOTUNE_TARGET_REGIME`` names the regime the
    kernel is scored in: every finalist is timed in it in addition to
    ``regime`` and that column selects outright. ``regime`` names a timer
    that cannot honour the regimes (a backend's own steady bench, a
    wall-clock bench) when it is not one of ``_L2_FLUSH_MODES``: no
    second column then.
    """
    if regime not in _L2_FLUSH_MODES:
        return None
    target = final_selection_target_regime()
    if target == "auto":
        if regime not in ("replay", "off"):
            return None
        return backend_default if backend_default in ("call", "kernel") else "call"
    return None if target == regime else target


_MIRRORED_BENCH_MAX_SWEEPS = 64
_INTERLEAVED_EVENT_PAIRS_CAP = 1024


@dataclasses.dataclass(frozen=True)
class MirroredBenchmarkTrace:
    """Bounded wall-clock samples from deterministic mirrored benchmark sweeps."""

    orders: list[list[int]]
    elapsed_ms: list[list[float]]
    medians_ms: list[float]
    target_ms: float | None = None
    repeat_reference_perf_ms: float | None = None
    sweep_count: int | None = None
    calls_per_sample: int | None = None
    total_calls: int | None = None
    statuses: list[Literal["ok", "incomplete", "error", "timeout"]] | None = None


def _mirrored_bench_call_layout(desired_calls: int) -> tuple[int, int, int]:
    """Return balanced sweep, batch, and actual timed-call counts."""
    desired_calls = max(2, desired_calls)
    if desired_calls % 2:
        desired_calls += 1
    calls_per_sample = max(1, math.ceil(desired_calls / _MIRRORED_BENCH_MAX_SWEEPS))
    sweep_count = math.ceil(desired_calls / calls_per_sample)
    if sweep_count % 2:
        sweep_count += 1
    total_calls = sweep_count * calls_per_sample
    return sweep_count, calls_per_sample, total_calls


def _make_l2_cache_clearer() -> Callable[[], None]:
    """Return a callable that flushes the GPU L2 cache, or a no-op.

    The generic (wall-clock) bench for backends without event timing
    otherwise times kernels with the operands resident in L2 (warm), biasing
    the autotuner toward shallow-prefetch configs that starve the pipeline in
    the cold-L2 / streamed-once regime that deployment and tritonbench (which
    clears L2 by default) actually measure. Flushing L2 between timed calls
    makes the autotune regime match the deployment regime.

    Uses Triton's CUDA-only cache-clear primitive. Returns a no-op when not on
    CUDA (e.g. TPU/Pallas backends that also use the generic bench).
    """
    if not torch.cuda.is_available() or getattr(torch.version, "hip", None) is not None:
        return lambda: None
    from triton import runtime

    active = runtime.driver.active  # type: ignore[attr-defined]
    cache = active.get_empty_cache_for_benchmark()  # type: ignore[attr-defined]

    def clear() -> None:
        active.clear_cache(cache)  # type: ignore[attr-defined]

    # (inside an ``l2_flush_sweep`` block every flush is followed by the sweep)
    return _with_sweep(clear, cache)


def _cudagraph_unavailable_reason() -> str | None:
    # HIP graphs time as CUDA graphs do (MI350, ROCm 7.0.2: batched replays
    # of [flush, call] rank 15 vector_add configs as the benchmark harness's
    # graph timer does, Spearman 0.98-0.99), and a queue of thousands of
    # replays makes the host wait rather than crash, unlike tens of
    # thousands of eager launches (``_HIP_MAX_QUEUED_CALLS``). The batches
    # stay far below the graph sizes that overflow HIP's graph scheduler
    # (``benchmarks/rocm_utils.py`` bounds its graphs to 256 pairs): at most
    # ``_FINE_BATCH_MAX_CALLS`` flushed calls, ``_REPLAY_BATCH_MAX_CALLS``
    # unflushed ones.
    if not torch.cuda.is_available():
        return "CUDA is unavailable"
    if torch.cuda.is_current_stream_capturing():
        return "the current CUDA stream is already capturing"
    return None


# The CUDA graph dispatch state of a process (``steady_graph_dispatch``).
_GRAPH_WARMUP_ENV = "HELION_BENCHMARK_GRAPH_WARMUP"
_GRAPH_WARMUP_LAUNCHES = 16
_GRAPH_WARMUP_NOTE = (
    f"{_GRAPH_WARMUP_LAUNCHES} eager launches on side streams before the first "
    "timed graph (helion.autotuner.benchmarking.steady_graph_dispatch)"
)
_GRAPH_WARMUP_OPTED_OUT = f"skipped: {_GRAPH_WARMUP_ENV}=0"
# On ROCm a process that has launched kernels on a few distinct side streams
# before its first cooperative launch runs every later cooperative launch (an
# ``hl.barrier`` kernel's) far slower: on MI350 (ROCm 7.0.2) a barrier kernel
# read 247-250 us between CUDA events after the warm-up's launches, 190-251
# us after one launch on each of three or four side streams, and 49-56 us
# after one or two such streams, after 64 launches on one, or without any,
# in a fresh process, and as fast as ever when its first launch came first;
# plain launches read alike. It follows HIP's hardware queues per device
# (``GPU_MAX_HW_QUEUES``, 4 by default): with 8, four side streams kept the
# kernel fast and eight did not. The benchmark worker runs the warm-up before
# any job, so every cooperative candidate would read slow; graph captures
# take one side stream per device there for the same reason
# (``_capture_stream``). The steady state the warm-up drives a process into
# was measured on CUDA.
_GRAPH_WARMUP_HIP = (
    "skipped: on ROCm, side-stream launches ahead of a process's first "
    "cooperative launch slow every later one"
)
_graph_warmup_kept: list[object] = []
# Device index -> the note of the warm-up that ran there.
_graph_warmup_notes: dict[int, str] = {}


def _warm_up_on_a_side_stream(
    fn: Callable[[], T], device: torch.device | None = None
) -> T:
    """Run ``fn`` once on a fresh side stream of ``device`` (default: the
    current one), ordered after the device's current stream (the caller may
    still be writing ``fn``'s inputs there, and a side stream does not wait
    for it implicitly) and before its next work, also when ``fn`` raises
    behind work that it queued. Returns what ``fn`` returned."""
    side = torch.cuda.Stream(device=device)
    side.wait_stream(torch.cuda.current_stream(device))
    try:
        with torch.cuda.stream(side):
            return fn()
    finally:
        torch.cuda.current_stream(device).wait_stream(side)


def _graph_warmup_launch(x: torch.Tensor) -> object:
    """One eager launch on a fresh side stream of ``x``'s device, ordered
    after the device's current stream (``x`` is filled there) and before its
    next work.  Returns what must stay alive."""
    y = _warm_up_on_a_side_stream(lambda: x * 2, x.device)
    torch.cuda.synchronize(x.device)
    return y


def _graph_warmup_enabled() -> bool:
    """``HELION_BENCHMARK_GRAPH_WARMUP``; a value that is not a boolean
    literal keeps the default (on) with a warning instead of raising: the
    read happens inside every graph capture and every worker job, where an
    exception would silently drop CUDA-graph timing (in-process callers
    swallow it) or fail every candidate (the worker reports it per job)."""
    try:
        return _env_get_bool(_GRAPH_WARMUP_ENV, default=True)
    except ValueError as error:
        _log.warning(f"{error}; the CUDA graph dispatch warm-up stays on")
        return True


def _graph_warmup_device_index(device: torch.device | str | int | None) -> int:
    if device is None:
        return torch.cuda.current_device()
    index = torch.device(device).index
    return torch.cuda.current_device() if index is None else index


def steady_graph_dispatch(device: torch.device | str | int | None = None) -> str:
    """Drive this process into its steady CUDA graph dispatch state, once.

    A fresh process replays CUDA graphs with a shorter gap between kernel
    nodes (0.37 us against 0.55 us on B200, torch 2.16 / CUDA 13) until it
    has launched about ten kernels on streams other than the default one;
    from then on every graph of the process, old or new, replays in the
    slower steady state for the life of the process (destroying graphs,
    ``empty_cache``, the replay stream, the number of graphs captured and
    the memory they hold make no difference; eight launches on one side
    stream flip it, eight event waits without launches do not).  Every
    graph capture here warms its callable up on a side stream first, so
    without this the first two candidates of a benchmark are captured in
    one state and the rest in another, and a harness's second graph reads
    faster than its third (a 16-call graph of a 7.7 us call read 7.8 us per
    call, the 64-call graph after it 9.8).  Any long-running PyTorch process
    (autograd, data loading, collectives, ``torch.compile`` graph trees all
    launch on side streams) runs in the steady state, so that is the state
    to rank candidates in.

    Issues ``_GRAPH_WARMUP_LAUNCHES`` eager launches on fresh side streams of
    ``device`` (the current device by default; the state was measured per
    process on one device, so a benchmark whose arguments live elsewhere
    passes their device and the warm-up runs once per device), keeps their
    outputs alive, and returns a note describing the warm-up; later calls
    for that device return the same note without doing anything.  Always
    returns a description of the state the caller's graphs will run in:
    the note, ``skipped: HELION_BENCHMARK_GRAPH_WARMUP=0`` (the opt-out, for
    measuring the fast state itself), ``skipped: <why CUDA graphs are
    unavailable here>``, a skip on ROCm (``_GRAPH_WARMUP_HIP``: the
    launches would slow the process's cooperative launches), or
    ``failed: <error>`` when the launches raised
    (never fatal: the process stays in whatever state it is in and the next
    call tries again, the failure being cheap and immediate).  Every CUDA
    graph the benchmarking helpers capture (``do_bench``,
    ``interleaved_bench``, ``do_bench_cuda_graph``) is preceded by this
    call, as is the catalogue harness's first timed graph.
    """
    if not _graph_warmup_enabled():
        return _GRAPH_WARMUP_OPTED_OUT
    reason = _cudagraph_unavailable_reason()
    if reason is not None:
        return f"skipped: {reason}"
    if torch.version.hip is not None:
        return _GRAPH_WARMUP_HIP
    try:
        index = _graph_warmup_device_index(device)
        note = _graph_warmup_notes.get(index)
        if note is not None:
            return note
        x = torch.ones(1024, device=torch.device("cuda", index))
        kept = [_graph_warmup_launch(x) for _ in range(_GRAPH_WARMUP_LAUNCHES)]
    except Exception as error:
        _log.debug("CUDA graph dispatch warm-up failed; skipping", exc_info=True)
        return f"failed: {type(error).__name__}: {error}"
    _graph_warmup_kept.extend(kept)
    _graph_warmup_notes[index] = _GRAPH_WARMUP_NOTE
    return _GRAPH_WARMUP_NOTE


def _reset_graph_warmup_for_tests() -> None:
    _graph_warmup_kept.clear()
    _graph_warmup_notes.clear()


# Device index -> the side stream of every graph capture on that device on
# ROCm (``_capture_stream``).
_hip_capture_streams: dict[int, torch.cuda.Stream] = {}


def _capture_stream() -> torch.cuda.Stream:
    """A stream of the current device for the warm-up call of a graph capture
    and for the capture itself, behind what is queued on the current stream.

    The warm-up call runs behind the caller's work: what the caller queued
    on the current stream (the clone of an argument the kernel writes into,
    say) is written before the call reads it. The capture names this stream
    because ``torch.cuda.graph``'s default one is a single stream for the
    process, on the device that was current at the process's first capture:
    a capture on it of a call on another device records none of the call's
    launches, and its replays run nothing. The timers work on the current
    device throughout (their events, their synchronization, the warm-up of
    ``steady_graph_dispatch``).

    On CUDA every capture takes a new stream from PyTorch's pool. On ROCm
    every capture on a device takes the same one, kept for the process:
    there a process that has launched kernels on three or more distinct
    side streams before its first cooperative launch runs every later
    cooperative (``hl.barrier``) launch about 4.5x slower (MI350,
    ``_GRAPH_WARMUP_HIP``), and one capture stream per device stays below
    that however many graphs the process captures (four short-kernel
    searches in one process took four streams and slowed a barrier kernel
    of the same process from 55 us to 236-250 us).
    """
    if torch.version.hip is None:
        stream = torch.cuda.Stream()
    else:
        index = torch.cuda.current_device()
        stream = _hip_capture_streams.get(index)
        if stream is None:
            stream = _hip_capture_streams[index] = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    return stream


@contextlib.contextmanager
def _graph_capture(
    stream: torch.cuda.Stream, pool: object = None
) -> Iterator[torch.cuda.CUDAGraph]:
    """``cute_cuda_graph`` capturing on ``stream``, a ``_capture_stream``,
    into the memory pool ``pool`` (``torch.cuda.graph_pool_handle``) where
    one is named and into a pool of the graph's own otherwise.

    On ROCm a capture that raises and leaves ``stream`` still capturing
    retires it as its device's capture stream, and the next capture there
    takes a new one: HIP of ROCm 7.2 (fixed from ROCm 7.14, see
    ``.github/workflows/benchmark_dispatch.yml``) never resets a stream
    whose capture was invalidated, so after one candidate that cannot be
    captured (one that synchronizes with the host) every later capture on
    that stream would fail too. A stream that reset itself stays (ROCm
    7.0.2 does: after a failed capture the stream reports none, and the
    next capture on it works), as does one that a Python error left alone:
    every new side stream counts towards the few that slow the process's
    cooperative launches (``_capture_stream``).
    """
    from ..runtime import cute_cuda_graph

    # (a pool is named only where the caller has one)
    shared = {} if pool is None else {"pool": pool}
    try:
        with cute_cuda_graph(stream=stream, **shared) as graph:  # pyrefly: ignore[bad-argument-type]
            yield graph
    except BaseException:
        if any(kept is stream for kept in _hip_capture_streams.values()):
            with torch.cuda.stream(stream):
                stuck = torch.cuda.is_current_stream_capturing()
            if stuck:
                for index, kept in list(_hip_capture_streams.items()):
                    if kept is stream:
                        del _hip_capture_streams[index]
        raise


def _make_cudagraph_replay(fn: Callable[[], T]) -> Callable[[], T]:
    steady_graph_dispatch()
    stream = _capture_stream()
    try:
        with torch.cuda.stream(stream):
            fn()
    finally:
        # Also when the call raises behind work that it queued.
        torch.cuda.current_stream().wait_stream(stream)
    torch.cuda.synchronize()

    static_output: list[T] = []
    with _graph_capture(stream) as graph:
        static_output.append(fn())
    torch.cuda.synchronize()

    def replay() -> T:
        graph.replay()
        return static_output[0]

    return replay


# A single CUDA-graph replay per event pair carries the graph launch latency
# (~4-6 us on B200) quantized to ~2 us steps, so kernels shorter than a few
# tens of microseconds all read the same value.  Below this per-call estimate
# the interleaved bench times one graph holding ``calls`` x [L2 flush; call]
# and subtracts a graph holding the same flushes, which cancels the launch
# latency and keeps every call cold in L2.
_BATCHED_REPLAY_BELOW_US = 64.0
_BATCHED_REPLAY_MAX_CALLS = 16
# do_bench times the flush-only graph once per this many batched samples.
_BATCHED_FLUSH_EVERY = 4
# A search that times its candidates in this process and settled on graph
# replays (``PopulationBasedSearch._settle_candidate_timer``) ranks configs
# of one short kernel that differ by a few percent. A sample is the
# difference of two event readings, each in steps of the event clock
# (``event_tick_us``), so the batch of such a search holds at least this
# much kernel time (``replay_batch_us`` of ``do_bench`` and
# ``interleaved_bench``), up to ``_FINE_BATCH_MAX_CALLS`` calls: a sample
# then reads in steps of under half a percent of a kernel of 16 us or more,
# against 6% for the two-call batch ``_BATCHED_REPLAY_BELOW_US`` gives a
# 35 us kernel. It is also that search's bound: a kernel shorter than a batch
# is read from replays (``PopulationBasedSearch._settle_on_graph_replays``).
SEARCH_REPLAY_BATCH_US = 1024.0
_FINE_BATCH_MAX_CALLS = 64


class BatchedReplayUnavailable(Exception):
    """The batch that ``_build_batched_replays`` was asked for with
    ``replay_batch_us`` could not be captured."""


class ReplayTimerArgs(TypedDict, total=False):
    """What ``do_bench`` and ``interleaved_bench`` take to read a call from
    the batched graph replays of such a search
    (``LocalBenchmarkProvider.replay_timer_kwargs``); empty for a search on
    another timer."""

    default_cudagraph: bool
    replay_batch_us: float
    replay_batch_only: bool


# The step of a CUDA event reading (B200, GB300).
CUDA_EVENT_TICK_US = 1.953125
# The step of a HIP event reading (MI350, ROCm 7.0.2: readings of a small
# kernel take values 40 ns apart).
HIP_EVENT_TICK_US = 0.04


def event_tick_us() -> float:
    """The step of an event reading on this build's devices, in
    microseconds."""
    return HIP_EVENT_TICK_US if torch.version.hip is not None else CUDA_EVENT_TICK_US


# HIP keeps accepting launches while the device falls behind, and the process
# segfaults in a launch once a few tens of thousands are queued (torch 2.13
# rocm7.2 on MI300X: 20k back-to-back launches of a small kernel run, 40k
# crash, Triton or eager alike). A final-selection window of a microsecond
# kernel queues far more, so do_bench drains the queue every this many calls
# on ROCm; each sample is still timed between its own events.
_HIP_MAX_QUEUED_CALLS = 1000


def _no_cache_clear() -> None:
    """Cache clearer for the L2-resident regime (HELION_AUTOTUNE_L2_FLUSH=0)."""


# The regimes that flush L2 before every timed call.
PER_CALL_FLUSHED_REGIMES = ("call", "kernel")
# The regimes a prelude can be timed in (``do_bench``'s ``prelude``): the
# ones that flush before every timed call, which is where the prelude runs.
PRELUDE_REGIMES = PER_CALL_FLUSHED_REGIMES


def check_prelude_regime(regime: str) -> None:
    """A prelude runs between the L2 flush and the timed call, so the regime
    must flush before every call."""
    if regime not in PRELUDE_REGIMES:
        raise ValueError(
            f"a benchmark prelude needs a regime that flushes L2 before every "
            f"timed call {PRELUDE_REGIMES}, not {regime!r}"
        )


class TimedPrelude(Protocol):
    """Work that runs between the L2 flush and every timed call of a
    candidate (``benchmark_prelude``: the kernels that run before it in a
    sequence). ``run`` does the work and leaves the candidate's call its
    arguments; the candidate's callable reads them. Internal to the
    autotuner and its harnesses: a search's benchmark worker passes one, and
    so does better-benchmark's trace timer (``bench.py``'s
    ``ReleaseL2Pins``)."""

    def run(self) -> None: ...


class KernelSequenceWork(abc.ABC):
    """Base of a prelude whose work is the kernel calls that run right
    before the candidate in its sequence (``benchmark_prelude.LoadedPrelude``).

    The trace timer reads what a candidate behind such work adds to the
    sequence's span: from where the work's last kernel alone ends, its
    start plus its duration alone, to the end of the candidate's last
    kernel. A candidate starts after the work's last kernel does (at the
    earliest as its programmatic dependent), so that start does not depend
    on the candidate, and a candidate that starts under the last kernel's
    tail and slows it pays for the delay. The duration alone is the median
    duration of the last kernel in the runs of [flush, marker, work] that
    close the same traced session (``_SEQUENCE_WORK_ALONE_RUNS``): after the
    timed calls, in the regime the timer reads them in, and anew in every
    session, so drift between sessions does not enter. The noise of the last
    kernel's duration enters every candidate's samples alike, and the
    timer's median over a session's calls damps it: a call may read zero or
    less against it and its sample stands, and a window whose samples'
    median, or the statistic it is read by, is zero or less has no reading.
    Its window holds [flush, marker, work, call] per call, so nothing runs
    between the work and the candidate, as
    in the sequence. Reading the candidate's own span instead
    (behind [flush, work, marker]) leaves out the launch gap between the two
    kernels, and with it what a programmatic dependent launch (CuTe's
    ``cute_pdl``) saves: better-benchmark sum_7d8e580a55da_a190a59b emits
    three CuTe kernels (a where with a store and a sum over x, the sum of
    its partials, and a pad), which read 4.51, 1.76 and 3.78 us alone with
    or without the knob (+0.03 us with it, one tick of the trace clock),
    while the three in a row read 14.02 us with the knob on none, 11.46 us
    with it on the pad, and 9.28 us with it on the last two (GB300,
    flushed calls, each kernel behind the one before it). Read alone, the
    knob never wins.

    A sequence that runs as replays of one CUDA graph says so
    (``replayed``), and its windows are not traced: they read what the
    candidate adds to the time of the sequence's replay, between CUDA
    events (``_sequence_batch_samples``). A window captures two graphs,
    a batch of [flush, work, call] and the same batch of [flush, work],
    replays them in turn, and a sample is the difference of the two over
    the batch's calls: the device's time from the work's end to the
    candidate's, the launch gap between the two and any delay of the work
    included, with what a candidate's own launch does behind the work in
    a captured graph (a programmatic dependent's overlap, a detached
    launch beside the work). That is how a benchmark that replays the
    sequence from one graph reads it (better-benchmark's ``cold_us``: a
    graph of flushed calls of the port between events, less the flushes).

    A kernel that is its sequence's only call can be read the same way,
    behind work that is no call (``empty``): a batch of [flush, call] less
    the same batch of flushes, which is the replay of that sequence.
    Timed alone instead, from the trace, a search of the kernel follows
    what the trace shows of it, which is not what the sequence's replay
    takes: on a GB300 three cold searches of better-benchmark's
    one-kernel var_mean_749a69fc18a5 on the trace ended at kernels of
    22.1, 21.0 and 21.0 us by their traced steps and of 23.2 to 23.5 us
    by ``cold_us`` (0.975 of the fastest baseline), and a search whose
    candidates were read from batched replays between events ended at
    21.9 to 22.5 us by ``cold_us`` (1.024). In every such window the next
    flush follows the candidate, so the window is the sequence's for its
    last kernel: for the first of several kernels a harness keeps the
    timer of a kernel alone (better-benchmark's ``kernels_in_sequence``
    has the measurement).

    Such a window was traced before, as [flush, marker, replay] per call
    with the work and the candidate in one graph, and read by the rule
    above. But under an activity trace the kernels of a replayed graph run
    longer by an amount that is the capture's: in some captures of one
    graph every kernel takes 0.13 to 0.19 us more than in others, the
    tensors and the kernels the same, and the same captures replay in the
    same time without a trace. On a GB300, six captures of the second and
    third kernels of better-benchmark's var_mean_42fad1ece813 behind
    their work read 3.8 to 4.2 us and 2.9 to 3.4 us from the trace, each
    capture the same in every window, while [flush, replay] of the same
    six took 51.35 to 51.54 us and 55.26 to 55.44 us between events,
    without a trace; captures of three additions into the same three
    tensors show it as well (every kernel 1.09 us in some and 1.25 us in
    others, by the order of the captures). A window captures its graphs
    anew, so a config's reading moved by a tenth of a short kernel from
    one window to the next, and a search took steps of that size for
    ties. Twelve windows of the two kernels read 3.76 to 3.86 us and 2.92
    to 3.05 us between events.

    Launched from the host in turn, a candidate behind work that the
    device finishes before the host has queued the candidate starts when
    the host gets to it: the reading holds the host's launch path, which
    no config moves and which differs from call to call by more than the
    configs of a short kernel do. On a GB300, behind the two earlier
    kernels of var_mean_42fad1ece813, the third kernel read 52 to 55 us
    in three traced windows launched from the host; its second kernel
    read 65 to 69 us. A candidate that cannot be captured behind work
    that replays has no reading (the sequence could not run it). Work
    that is not replayed (``_sequence_replay_refusal``:
    ``HELION_BENCHMARK_CUDAGRAPH=0``, a process without CUDA graphs, a
    step that cannot be captured) has no reading of this kind at all, in
    any process: the search's worker says so when it is asked
    (``prelude_trace_unready_reason``) and the search keeps CUDA events,
    one scale for all its candidates, where windows launched from the
    host in one process and replayed in another would rank on two.

    Other preludes keep the candidate's own span, behind a marker that
    follows their work: better-benchmark's ``--cold-timer trace`` times a
    whole graph behind ``ReleaseL2Pins`` (a sweep that completes the flush,
    not a kernel of the graph's sequence), and its readings must not move.
    """

    # Whether the sequence runs as replays of one CUDA graph: a window then
    # replays the work and the candidate from graphs, between CUDA events.
    replayed: bool = False
    # Whether the work is no call at all: the candidate is the sequence's
    # first kernel (its only one, where the harness follows the docstring).
    # Behind such work of a sequence that runs from a CUDA graph a window
    # reads a graph of flushed calls of the candidate less a graph of the
    # flushes (``_sequence_batches``), as a benchmark that replays a
    # sequence of that kernel reads it; nothing is captured to learn the
    # work's events, of which there are none.
    empty: bool = False

    @abc.abstractmethod
    def run(self) -> None: ...


# The runs of a sequence's work alone, [flush, marker, work], that close each
# traced session behind it (``_do_bench_kernel_durations``): the median
# duration of the work's last kernel in them is its duration alone, from
# which the session's samples are read (``KernelSequenceWork``).
_SEQUENCE_WORK_ALONE_RUNS = 5


def _flush_then_prelude(flush: Callable[[], None], prelude: TimedPrelude) -> None:
    """What precedes a timed call behind a prelude: the flush, then the
    work. Every timer leaves it out of its reading as it leaves the flush
    out (``do_bench``)."""
    flush()
    prelude.run()


@contextlib.contextmanager
def l2_flush_sweep(enabled: bool) -> Iterator[None]:
    """Follow every L2 flush of the timers called inside the block with the
    sweep of ``_release_l2_pins`` when ``enabled`` (the
    ``autotune_l2_flush_sweep`` setting: a search enters the block for its
    whole run, and so do a best-of-K rebench round and an AOT measurement of
    a search's configs; the benchmark worker enters it for each job it was
    queued with).

    A flush writes ordinary lines, so the lines a candidate loaded or stored
    with an evict-last hint stay in L2 through it, and from its second timed
    call on a hinted candidate reads part of its operands warm. The timers
    release such lines once per window (``_release_l2_pins``), which keeps
    them from the next candidate but not from the candidate's own later
    calls. On a GB300 the searched configs of four memory-bound reductions
    read 14-33% slower per call flushed without their hints: a 196-row
    BatchNorm mean's read 5.25 us with them and 6.87 us without, against
    6.08 and 6.05 us with the sweep after every flush, which displaces the
    lines as a model's other kernels would. The search then ranks hinted
    configs ahead of ones that are faster wherever the kernel runs behind
    other work.

    Inside the block the timers run [flush, sweep, prelude (``do_bench``),
    call] per call, and the reading leaves the sweep out as it leaves the
    flush out: the trace timer reads the call's own kernels, and the event
    timers time single calls with the flush and the sweep before their start
    event. A batched graph of flushed calls minus a graph of the flushes
    alone (``_build_batched_replays``) is not used: with the sweep in both
    it read hinted calls 0.5-0.9 us under their kernels' span on a GB300,
    so a short graph-replayed call is timed as single flushed replays
    instead, launch latency included. A timer that never flushes (``off``)
    does not sweep either.
    """
    token = _L2_FLUSH_SWEEP.set(enabled)
    try:
        yield
    finally:
        _L2_FLUSH_SWEEP.reset(token)


def l2_flush_sweep_enabled() -> bool:
    """Whether the enclosing ``l2_flush_sweep`` block sweeps after every
    flush (False outside any block)."""
    return _L2_FLUSH_SWEEP.get()


def _flush_then_sweep(flush: Callable[[], None], buffer: torch.Tensor) -> None:
    """A flush followed by the sweep of its buffer (``l2_flush_sweep``)."""
    flush()
    _release_l2_pins(buffer)


def _with_sweep(flush: Callable[[], None], buffer: torch.Tensor) -> Callable[[], None]:
    """``flush`` followed by the sweep of ``buffer``, the flush's own, inside
    an ``l2_flush_sweep`` block that sweeps; ``flush`` itself otherwise. The
    sweep runs once here, so its compile and its sink's allocation happen
    before any graph capture or trace the timer starts."""
    if not _L2_FLUSH_SWEEP.get():
        return flush
    _release_l2_pins(buffer)
    return functools.partial(_flush_then_sweep, flush, buffer)


def _batched_replay_calls(estimate_us: float) -> int:
    """How many flushed calls to fold into one timed graph replay."""
    if not math.isfinite(estimate_us) or estimate_us <= 0:
        return 1
    if estimate_us >= _BATCHED_REPLAY_BELOW_US:
        return 1
    return max(
        1,
        min(
            _BATCHED_REPLAY_MAX_CALLS, math.ceil(_BATCHED_REPLAY_BELOW_US / estimate_us)
        ),
    )


def _fine_batch_calls(kernel_us: float, batch_us: float) -> int:
    """How many flushed calls of a kernel that takes ``kernel_us`` make a
    batch of ``batch_us`` of kernel time (at most ``_FINE_BATCH_MAX_CALLS``)."""
    if not math.isfinite(kernel_us) or kernel_us <= 0:
        return 1
    return max(1, min(_FINE_BATCH_MAX_CALLS, math.ceil(batch_us / kernel_us)))


# Device index -> the replay of a graph that holds one launch over a few
# elements (``_replay_launch_floor_us``).
_launch_floor_replays: dict[int, Callable[[], object]] = {}


def _replay_launch_floor_us(clear_cache: Callable[[], None], di: Any) -> float:  # noqa: ANN401
    """What a single flushed replay reads for a launch that takes next to
    nothing, in microseconds: the graph launch that every single replay
    holds beside its kernel (``_single_replay_estimate_us``; 4-6 us on a
    B200), with that launch's own microsecond or two. A single replay's
    estimate less this floor is the kernel's duration, a little short.

    Zero where that launch cannot be captured (a device without room for
    another graph, say): the caller then counts its batch from the estimate
    with the launch in it, and the batch holds fewer calls than it was asked
    for. The failure is this calibration's, not the timed call's."""
    index = torch.cuda.current_device()
    replay = _launch_floor_replays.get(index)
    if replay is None:
        try:
            few = torch.ones(8, device=torch.device("cuda", index))
            replay = _make_cudagraph_replay(functools.partial(few.mul_, 1.0))
        except Exception:
            _log.debug(
                "No CUDA graph of the launch floor; sizing replay batches "
                "from the estimates as they are",
                exc_info=True,
            )
            return 0.0
        _launch_floor_replays[index] = replay
    return _single_replay_estimate_us(replay, clear_cache, di)


def replay_batch_tick(
    perf_ms: float, batch_us: float = SEARCH_REPLAY_BATCH_US
) -> float:
    """The relative step of one batched-replay sample of a kernel that reads
    ``perf_ms``, in batches of ``batch_us`` of kernel time: the two event
    readings of a sample (the batch and its flushes) over the kernel time the
    batch holds."""
    if not math.isfinite(perf_ms) or perf_ms <= 0.0:
        return 0.0
    perf_us = perf_ms * 1000.0
    return 2.0 * event_tick_us() / (_fine_batch_calls(perf_us, batch_us) * perf_us)


class _GroupArgs(TypedDict, total=False):
    process_group_name: str


def _named_group(process_group_name: str | None) -> _GroupArgs:
    """``process_group_name`` as a keyword argument, named only where a group
    is given (a call without one is made as it was)."""
    if process_group_name is None:
        return {}
    return {"process_group_name": process_group_name}


def _back_to_back_batch_calls(
    fns: Sequence[Callable[[], object]],
    clear_cache: Callable[[], None],
    di: Any,  # noqa: ANN401
    calls: int,
    *,
    mode: str,
    process_group_name: str | None = None,
) -> int:
    """Re-size a back-to-back batch from a probe batch's per-call time.

    ``_batched_replay_calls`` sizes the batch from a one-call graph replay,
    which carries the graph's launch latency: a 3 us kernel estimates near
    11 us and gets a 6-call batch in which that latency still dominates the
    sample, so configs whose kernels differ by a few percent read the same.
    Deployment (and the sweep harness) run calls back to back, where those
    differences, dependent-launch overlap and tails show. When the calls of
    a batch run back to back (``off`` and ``replay`` modes) capture a probe
    batch, take its per-call time and size the batch from that; ``replay``
    also fills the batch towards ``_REPLAY_BATCH_TARGET_US`` of kernel time
    so the kernels the harness times as 16-call bursts are timed the same
    way, then doubles it until one replay lasts ``_REPLAY_BATCH_MIN_REPLAY_US``
    (up to ``_REPLAY_BATCH_MAX_CALLS`` calls, within ``_batch_memory_calls``),
    the graph the harness's ``graph_long_ms`` times. The per-call flushed
    regime keeps its sizing: its calls are separated by flushes. The ranks
    of ``process_group_name`` agree on the probe's captures before any of
    them replays it (``_batched_flushed_replays``): a probe that failed on
    one rank keeps every rank's ``calls`` (a kernel holding a collective
    hangs when ranks launch it different numbers of times).
    """
    if mode == "call" or (mode == "off" and calls >= _BATCHED_REPLAY_MAX_CALLS):
        return calls
    if mode == "off" and calls <= 1:
        return calls
    probe = _batched_flushed_replays(
        list(fns),
        _no_cache_clear,
        max(calls, 1),
        **_named_group(process_group_name),
    )
    if probe is None:
        return calls
    probe_functions, _flush_replay = probe
    per_call_us = min(
        _single_replay_estimate_us(replay, clear_cache, di)
        for replay in probe_functions
    ) / max(calls, 1)
    sized = max(calls, _batched_replay_calls(per_call_us))
    if mode == "replay" and math.isfinite(per_call_us) and per_call_us > 0:
        sized = max(
            sized,
            min(
                _BATCHED_REPLAY_MAX_CALLS,
                math.ceil(_REPLAY_BATCH_TARGET_US / per_call_us),
            ),
        )
        while (
            sized * per_call_us < _REPLAY_BATCH_MIN_REPLAY_US
            and sized * 2 <= _REPLAY_BATCH_MAX_CALLS
        ):
            sized *= 2
    return sized


def _gc_collections() -> int:
    """How many garbage collections this process has run."""
    return sum(stats["collections"] for stats in gc.get_stats())


def _allocated_bytes() -> tuple[int, int]:
    """The device memory allocated now, and allocated in all so far (a count
    that no free lowers; ``cudaMallocAsync`` keeps it at 0, and a reset of
    the accumulated statistics zeroes it)."""
    # memory_stats() also flattens and sorts every graph pool's counters.
    # Long searches can accumulate thousands of pools.
    stats = torch.cuda.memory_stats_as_nested_dict()["allocated_bytes"]["all"]
    return stats["current"], stats["allocated"]


def _batch_memory_calls(
    fns: Sequence[Callable[[], object]],
    calls: int,
    process_group_name: str | None = None,
) -> int:
    """The largest batch of at most ``calls`` whose graph pools fit on every
    rank: a batch that keeps every call's outputs
    (``_make_batched_cudagraph_replay``) holds ``calls`` times what one call
    allocates, every candidate of an interleaved bench holds its own batch at
    the same time, and together they must stay within
    ``_BATCH_MEMORY_FRACTION`` of the free device memory. Every rank answers
    the smallest of the ranks' caps. Runs one call of every ``fn`` (the same
    count on every rank).

    What a call keeps is read as the allocated memory after it less before
    it. A garbage collection between the two readings frees memory that the
    call did not allocate and reads as the call keeping less, down to
    nothing, which would leave the batch uncapped. So when the process's
    collection count, read before the first reading and after the last,
    shows one, the call reads as the larger of that and what it allocated in
    all: never below the live increase, and, where that count runs through
    the window without a reset, an upper bound of what the call keeps that
    no free lowers, equal to it for a call that allocates only what it
    returns. A pluggable allocator cannot report these counters, and
    ``cudaMallocAsync`` has no cumulative count to correct a collection.
    Pause automatic collection for that allocator during a probe. An
    explicit collection in the probe still limits every rank to one call.
    """
    if calls <= 1 or not torch.cuda.is_available():
        return calls
    backend = torch.cuda.get_allocator_backend()
    capped = calls if backend in ("native", "cudaMallocAsync") else 1
    per_call = 0
    for fn in fns:
        torch.cuda.synchronize()
        if capped == 1:
            # Even a rank that cannot size a batch must participate in
            # each probe's collectives before the ranks agree on a cap.
            fn()
            continue
        pause_gc = backend == "cudaMallocAsync" and gc.isenabled()
        if pause_gc:
            gc.disable()
        try:
            collections = _gc_collections()
            now, in_all = _allocated_bytes()
            kept = fn()
            now_after, in_all_after = _allocated_bytes()
            collected = _gc_collections() != collections
        finally:
            if pause_gc:
                gc.enable()
        reading = now_after - now
        if collected:
            if backend == "cudaMallocAsync" or in_all_after < in_all:
                capped = 1
            reading = max(reading, in_all_after - in_all)
        per_call = max(per_call, reading)
        del kept
    if capped > 1 and per_call > 0:
        free, _total = torch.cuda.mem_get_info()
        budget = int(free * _BATCH_MEMORY_FRACTION) // max(len(fns), 1)
        capped = max(1, min(calls, budget // per_call))
    return min(all_gather_object(capped, process_group_name))


def _batched_repetitions(warmup: float, rep: float, batch_ms: float) -> tuple[int, int]:
    """Warm-up and timed sample counts for a batched timer: one sample is one
    replay of the batch (``batch_ms``, flush included where the regime
    flushes before a replay), not ``calls`` single flushed replays."""
    if not math.isfinite(batch_ms) or batch_ms <= 0:
        return 1, 1
    return max(1, int(warmup / batch_ms)), max(1, int(rep / batch_ms))


def _build_batched_replays(
    fns: list[Callable[[], object]],
    benchmark_functions: list[Callable[[], object]],
    clear_cache: Callable[[], None],
    di: Any,  # noqa: ANN401
    *,
    mode: str,
    process_group_name: str | None,
    replay_batch_us: float | None = None,
    replay_batch_only: bool = False,
) -> tuple[int, list[Callable[[], object]], Callable[[], None] | None]:
    """Fold the graph-replayed ``fns`` into batches: ``(calls, replays,
    flush_replay)`` with ``calls == 1`` and the single replays when nothing
    is batched. ``replay_batch_us`` asks for batches that hold that much
    kernel time (``SEARCH_REPLAY_BATCH_US``), of a kernel of any length: the
    calls are counted from the kernel's duration, which is the single
    replay's estimate less the launch that a single replay holds
    (``_replay_launch_floor_us``). The estimates are event readings, so the
    batch holds that kernel time to within the event clock's step per call.

    Every rank agrees on each size before any kernel runs on it (a kernel
    holding a collective hangs when ranks launch it different numbers of
    times): the single-replay estimate's sizing is agreed, then the probe
    batch it sizes runs, its sizing is agreed, then the memory guard (one
    call per candidate) runs; the ranks take the smallest cap. Only the ``off`` and
    ``replay`` regimes keep every call's outputs (the per-call flush between
    the calls of a ``call`` batch already evicts the previous call's stores),
    so only they pay the guard's extra call and the per-call pool. A capture
    that fails on any rank halves the batch and says so; the last resort is
    the single replays, announced as such. A batch asked for with
    ``replay_batch_us`` is not halved: the readings of such a search step by
    what that batch resolves (``replay_batch_tick``), so when it cannot be
    captured this raises ``BatchedReplayUnavailable`` and the caller decides
    what a call without it reads. In the per-call regime such a batch is
    captured whatever its count: a kernel longer than the batch gets a batch
    of one [flush, call] and the graph of that flush, which read it without
    the graph launch that a single replay holds, on the scale of the longer
    batches. Without a per-call flush, a long kernel's single replay is its
    one-call batch. A strict resident timer rejects a short batch reduced to
    one call by the output-memory limit.
    """
    if mode == "call" and _L2_FLUSH_SWEEP.get():
        # A batch of [flush, sweep, call] minus one of [flush, sweep] reads
        # hinted calls low (``l2_flush_sweep``): single flushed replays,
        # timed after the flush and the sweep.
        return 1, list(benchmark_functions), None
    keep_outputs = mode != "call"
    batch_clear_cache = clear_cache if mode == "call" else _no_cache_clear
    estimate_us = min(
        _single_replay_estimate_us(bf, clear_cache, di) for bf in benchmark_functions
    )
    calls = _batched_replay_calls(estimate_us)
    if replay_batch_us is not None:
        kernel_us = max(
            estimate_us - _replay_launch_floor_us(clear_cache, di),
            event_tick_us(),
        )
        calls = max(calls, _fine_batch_calls(kernel_us, replay_batch_us))
    calls = sync_object(calls, process_group_name=process_group_name)
    calls = sync_object(
        _back_to_back_batch_calls(
            fns,
            clear_cache,
            di,
            calls,
            mode=mode,
            process_group_name=process_group_name,
        ),
        process_group_name=process_group_name,
    )
    if keep_outputs and calls > 1:
        capped = _batch_memory_calls(fns, calls, process_group_name)
        if (
            replay_batch_only
            and replay_batch_us is not None
            and mode == "off"
            and capped == 1
        ):
            # A single short replay includes a full graph launch when the
            # requested resident batch cannot keep a second set of outputs.
            raise BatchedReplayUnavailable(calls)
        calls = capped
    batch_of_one = replay_batch_us is not None and mode == "call"
    while calls > 1 or batch_of_one:
        # (a capture that failed on one rank drops the batch on every rank)
        batched = _batched_flushed_replays(
            fns,
            batch_clear_cache,
            calls,
            keep_outputs=keep_outputs,
            **_named_group(process_group_name),
        )
        if batched is not None:
            replays, flush_replay = batched
            return calls, list(replays), flush_replay
        if replay_batch_us is not None:
            _log.warning("Batched CUDA graph capture of %d calls failed", calls)
            raise BatchedReplayUnavailable(calls)
        smaller = calls // 2
        if smaller > 1:
            _log.warning(
                "Batched CUDA graph capture of %d calls failed; retrying with %d",
                calls,
                smaller,
            )
        else:
            _log.warning(
                "Batched CUDA graph capture of %d calls failed; timing single "
                "flushed replays instead (graph launch latency included, "
                "readings of this pass are not comparable to batched ones)",
                calls,
            )
        calls = smaller
    return 1, list(benchmark_functions), None


def _make_batched_cudagraph_replay(
    fn: Callable[[], object] | None,
    clear_cache: Callable[[], None],
    calls: int,
    *,
    keep_outputs: bool = False,
    pool: object = None,
    stream: torch.cuda.Stream | None = None,
) -> Callable[[], None]:
    """Capture ``calls`` x [``clear_cache``; ``fn``] (``fn`` may be None for the
    flush-only reference graph) and return its replay. ``pool`` and
    ``stream`` name the memory pool and the stream of captures that share
    their memory (``_sequence_batches``); without them the graph
    has a pool of its own and the capture a stream from ``_capture_stream``.

    With ``keep_outputs`` every call's outputs stay alive with the replay: a
    sequence of calls that dropped each output would let the graph pool hand
    the same buffer to every call, keeping the writes L2-resident across the
    batch, which under-reads store-bound kernels (on B200 a 3 us rope kernel
    with narrow store packets read 2.4 us per call that way against 3.2 us
    for the harness's graph of distinct outputs) and not evenly across
    configs. A kernel that writes into an argument (``out=``) returns that
    same tensor from every call, so its batch still stores into one buffer;
    the under-read persists for those kernels in the ``off`` and ``replay``
    regimes (rotating per-call clones of the mutated arguments would need
    the benchmark callable to expose them).
    """
    steady_graph_dispatch()
    if stream is None:
        stream = _capture_stream()
    else:
        # (as ``_capture_stream``: behind what is queued on the current one)
        stream.wait_stream(torch.cuda.current_stream())
    if fn is not None:
        try:
            with torch.cuda.stream(stream):
                fn()
        finally:
            # Also when the call raises behind work that it queued.
            torch.cuda.current_stream().wait_stream(stream)
    torch.cuda.synchronize()
    outputs: list[object] = []
    with _graph_capture(stream, pool) as graph:
        for _ in range(calls):
            clear_cache()
            if fn is not None:
                output = fn()
                if keep_outputs:
                    outputs.append(output)
    torch.cuda.synchronize()

    def replay() -> None:
        graph.replay()

    # the outputs live exactly as long as the replay does
    replay.outputs = outputs  # type: ignore[attr-defined]
    return replay


def _batched_flushed_replays(
    fns: list[Callable[[], object]],
    clear_cache: Callable[[], None],
    calls: int,
    *,
    keep_outputs: bool = False,
    process_group_name: str | None = None,
) -> tuple[list[Callable[[], None]], Callable[[], None] | None] | None:
    """Batched graphs for ``fns`` plus the flush-only graph (None when the
    batch does not flush: there is nothing to subtract and an empty graph is
    not worth capturing), or None when a capture fails (the caller decides
    what to fall back to).

    The ranks of ``process_group_name`` agree after each capture, before the
    next one warms its function up: a capture that failed on one rank fails
    the batch on every rank there and then. A peer that went on would run
    the next function's warm-up call, and a collective in it would wait for
    the failed rank, which waits in the agreement."""
    captures = [
        functools.partial(
            _make_batched_cudagraph_replay,
            fn,
            clear_cache,
            calls,
            keep_outputs=keep_outputs,
        )
        for fn in fns
    ]
    if clear_cache is not _no_cache_clear:
        captures.append(
            functools.partial(_make_batched_cudagraph_replay, None, clear_cache, calls)
        )
    replays: list[Callable[[], None]] = []
    for capture in captures:
        replay: Callable[[], None] | None = None
        try:
            replay = capture()
        except Exception as error:
            _log.warning(
                "Batched CUDA graph capture of %d calls failed: %s: %s",
                calls,
                type(error).__name__,
                error,
            )
            _log.debug("Batched CUDA graph capture failed", exc_info=True)
        if not all_ranks_agree(replay is not None, process_group_name):
            return None
        assert replay is not None
        replays.append(replay)
    if clear_cache is _no_cache_clear:
        return replays, None
    return replays[:-1], replays[-1]


def _positive_median(samples: list[float]) -> float:
    """Median of the samples; a non-positive median (possible only when the
    flush subtraction is swamped by interference) falls back to the positive
    samples, and to ``inf`` when there are none, so a poisoned candidate is
    never ranked best."""
    median = statistics.median(samples)
    if median > 0:
        return median
    positive = [sample for sample in samples if sample > 0]
    return statistics.median(positive) if positive else math.inf


def _positive_mean(samples: list[float]) -> float:
    """Mean of the positive samples (a non-positive flush-corrected sample is
    interference, not kernel time); ``inf`` when there are none."""
    positive = [sample for sample in samples if sample > 0]
    return statistics.mean(positive) if positive else math.inf


# A replay that reads more than this fraction of its window's median above
# that median stalled (``central_mean``).
_STALLED_REPLAY_MARGIN = 0.25


def central_mean(samples: Sequence[float]) -> float:
    """Mean of the ``samples`` that did not stall, without their lowest and
    their highest tenth.

    The statistic of timings that sit on a coarse grid, such as the event
    times of a captured graph, which read in steps of the device timer. A
    window's samples then take two or three neighbouring values and its
    median is one of them: candidates that differ by less than a step tie,
    or swap places from one window to the next. The mean reads the share of
    samples on each value, which tracks the time between the steps.

    A stalled replay is told by its size, whatever the window's length: a
    sample more than a quarter of the window's median above that median
    (``_STALLED_REPLAY_MARGIN``) is left out first. Dropping by rank alone
    takes a fixed share from each end, so a window with more stalls than
    that share (two of ten) would average the others in.

    The samples that are left lose their lowest and their highest tenth,
    rounded down, so fewer than ten are averaged whole: dropping by rank
    would cost a short window the resolution it is read for. Between two
    steps the median of five replays takes two values and their mean without
    the lowest and the highest takes four, where the mean of all five takes six.
    Such a window is not always one of a long cycle, against which a step is
    small. A window takes as many replays as its length holds
    (``do_bench_cuda_graph`` sizes the count from the first replay), so a
    re-timing of a long cycle has few; so has any cycle in a window of a
    millisecond, which a final selection can be given, and a re-timing
    under ``HELION_CAP_REBENCHMARK_REPEAT``.

    Where one timer step exceeds the margin (a reading of less than four
    steps), the samples a step above the median count as stalled too. The
    reading is then the mean of the samples at or below the median: it
    reads low, at most the median, and resolves nothing above it.
    """
    ordered = sorted(samples)
    median = statistics.median(ordered)
    limit = median + _STALLED_REPLAY_MARGIN * abs(median)
    kept = [sample for sample in ordered if sample <= limit]
    trim = len(kept) // 10
    if trim:
        kept = kept[trim:-trim]
    return statistics.fmean(kept)


def positive_central_mean(samples: Sequence[float]) -> float:
    """``central_mean`` of the positive ``samples``, the reading of a
    window of event-timed calls (``do_bench`` with ``return_mode="all"``):
    a non-positive sample is a flush subtraction swamped by interference
    (``_positive_median``), and a window without a positive one reads
    ``inf``, so it cannot win."""
    positive = [sample for sample in samples if sample > 0]
    return central_mean(positive) if positive else math.inf


def host_staging_copies(fn: Callable[..., object]) -> int:
    """How many operands one call of ``fn`` (a generated host function, a
    partial of one, or a search's wrapper of one) copies before it launches
    its kernel: the operands the CuTe backend re-lays out on the host for a
    TensorMap (``stage_aligned_operands``: with PyTorch, or with a copy
    kernel of the module). The generated module says so on the kernel object
    the host function launches (``_helion_cute_host_staging_copies``), a
    search's wrapper on itself (``PopulationBasedSearch``); 0 for every other
    callable."""
    target: object = fn
    while isinstance(target, functools.partial):
        target = target.func
    copies = getattr(target, "_helion_cute_host_staging_copies", None)
    if copies is None:
        name = getattr(target, "__name__", None)
        fn_globals = getattr(target, "__globals__", None)
        if isinstance(name, str) and isinstance(fn_globals, dict):
            copies = getattr(
                fn_globals.get(f"_helion_{name}"),
                "_helion_cute_host_staging_copies",
                None,
            )
    return copies if type(copies) is int and copies > 0 else 0


def launch_count(fn: Callable[..., object]) -> int:
    """How many kernels one call of ``fn`` (a generated host function, or a
    partial of one) launches: one, or what the host function of a multi-stage
    module says in ``_helion_cute_launches`` (the split-K workspace schedule,
    materialized fission). The kernels it declares in
    ``_helion_cute_kernels`` are not the count: a bounded cache declares two
    and launches one of them. A copy kernel that the host function launches
    ahead of the kernel is among them; the operands a call copies, with that
    kernel or with PyTorch, are counted apart (``host_staging_copies``)."""
    target: object = fn
    while isinstance(target, functools.partial):
        target = target.func
    launches = getattr(target, "_helion_cute_launches", 1)
    return launches if type(launches) is int and launches > 1 else 1


def _launches_several_kernels(fn: Callable[[], object]) -> bool:
    """Whether one call of ``fn`` launches more than one kernel
    (``launch_count``), as one that copies an operand on the host ahead of
    its kernel does too (``host_staging_copies``: a launch or more for each
    copy). Timed eagerly, such a call's span counts the host's gap between
    its launches whenever the host falls behind the per-call flush; a CUDA
    graph replay, the form a deployed sequence runs, keeps only the
    device-side gaps."""
    return launch_count(fn) > 1 or host_staging_copies(fn) > 0


def _replays_for_launches(fn: Callable[[], object], *, default_cudagraph: bool) -> bool:
    """Whether a replay of ``fn`` is one that only its several kernels ask for
    (``_launches_several_kernels``), neither HELION_BENCHMARK_CUDAGRAPH=1 nor
    the caller asking for every call's replay. ``do_bench`` makes such a replay
    only for the windows that read it on the scale of its rivals' eager calls:
    the per-call kernel durations and a search's trace of per-call flushed
    calls."""
    return (
        not default_cudagraph
        and not _env_get_bool(_BENCHMARK_CUDAGRAPH_ENV, default=False)
        and _launches_several_kernels(fn)
    )


def _maybe_cudagraph_replay(
    fn: Callable[[], T],
    *,
    default_enabled: bool = False,
    replay_launches: bool = False,
    process_group_name: str | None = None,
    required: bool = False,
) -> Callable[[], T]:
    """``fn`` as a replay of one CUDA graph capturing a call of it when
    ``HELION_BENCHMARK_CUDAGRAPH`` says so; unset, when ``default_enabled``
    does or, with ``replay_launches``, the call launches several kernels
    (``_launches_several_kernels``), else ``fn`` itself.

    The ranks of ``process_group_name`` agree on the capture: a capture that
    fails on one rank leaves every rank's ``fn`` itself. The timers size
    their batches and repetitions from whether a call is a replay
    (``_build_batched_replays`` agrees the sizes, only on ranks that all
    replay), and a kernel that holds a collective hangs when ranks launch it
    different numbers of times.

    With ``required`` the result is a replay or an error: where the switch
    is off, graphs are unavailable or the capture fails, this raises
    instead of handing back the eager call. For a caller that compares
    calls which must all run from graphs."""
    if not _env_get_bool(
        _BENCHMARK_CUDAGRAPH_ENV,
        default=required
        or default_enabled
        or (replay_launches and _launches_several_kernels(fn)),
    ):
        if required:
            raise RuntimeError(
                f"{_BENCHMARK_CUDAGRAPH_ENV} turns CUDA graph benchmarking off"
            )
        return fn

    reason = _cudagraph_unavailable_reason()
    if reason is not None:
        if required:
            raise RuntimeError(f"CUDA graph benchmarking is unavailable: {reason}")
        _log.debug("Skipping CUDA graph benchmarking: %s", reason)
        return fn

    replay: Callable[[], T] = fn
    try:
        replay = _make_cudagraph_replay(fn)
    except Exception:
        if required:
            raise
        _log.debug("CUDA graph benchmark capture failed; falling back", exc_info=True)
    if not all_ranks_agree(replay is not fn, process_group_name):
        return fn
    return replay


def graph_replay_reads(fn: Callable[[], object]) -> bool:
    """Whether the timers can read ``fn`` from CUDA graph replays here: graphs
    are available (``_cudagraph_unavailable_reason``) and a capture of one
    call works. A call that synchronizes with the host, say, cannot be
    captured, and ``do_bench`` would time it with CUDA events however it was
    asked (``_maybe_cudagraph_replay``)."""
    return _maybe_cudagraph_replay(fn, default_enabled=True) is not fn


def clear_jit_fast_path_caches(
    fn: Callable[..., object],
    log: logging.Logger | AutotuningLogger | None = None,
) -> None:
    """Clear Triton JIT fast-path caches for a generated Helion wrapper."""
    try:
        fn_name = getattr(fn, "__name__", None)
        fn_globals = getattr(fn, "__globals__", None)
        if fn_name is None or fn_globals is None:
            return
        kernels = getattr(fn, "_helion_cute_kernels", None)
        if not isinstance(kernels, tuple):
            kernels = (fn_globals.get(f"_helion_{fn_name}"),)
        for kernel in kernels:
            clear = getattr(kernel, "clear_fast_path_caches", None)
            if clear is not None:
                clear()
    except Exception:
        if log is not None:
            log.debug("Failed to clear Triton JIT fast-path cache.", exc_info=True)


def synchronize_device() -> None:
    """Wait for device computation to complete."""
    if not is_pallas_interpret() and torch.accelerator.is_available():
        torch.accelerator.synchronize()


def _execution_failed(output: object) -> bool:
    """Return whether any TorchTPU tensor in output failed on the device."""
    tensors = [
        leaf
        for leaf in tree_flatten(output)[0]
        if isinstance(leaf, torch.Tensor) and leaf.device.type == "tpu"
    ]
    if not tensors:
        return False
    # torch.accelerator.synchronize() can miss async output buffer errors;
    # _internal.sync.synchronize awaits the PjRtBuffers without a D2H copy.
    from torch_tpu._internal.sync import synchronize  # pyrefly: ignore[missing-import]

    try:
        synchronize(tensors, wait=True)
    except Exception as error:
        _log.warning("Benchmarked kernel failed on the device: %s", error)
        return True
    return False


def compute_repeat(
    fn: Callable[[], object],
    *,
    target_ms: float = 100.0,
    min_repeat: int = 10,
    max_repeat: int = 1000,
    estimate_runs: int = 5,
    default_cudagraph: bool = False,
) -> int:
    """
    Estimate how many repetitions are needed to collect a stable benchmark for a
    single function call, mirroring Triton's ``do_bench`` heuristic while
    clamping the result between ``min_repeat`` and ``max_repeat``.
    """
    from triton import runtime

    di = runtime.driver.active.get_device_interface()  # type: ignore[attr-defined]
    cache = runtime.driver.active.get_empty_cache_for_benchmark()  # type: ignore[attr-defined]

    # Warm the pipeline once before collecting timing samples.
    fn()
    di.synchronize()
    benchmark_function = _maybe_cudagraph_replay(fn, default_enabled=default_cudagraph)

    start_event = di.Event(enable_timing=True)
    end_event = di.Event(enable_timing=True)
    start_event.record()
    for _ in range(estimate_runs):
        runtime.driver.active.clear_cache(cache)  # type: ignore[attr-defined]
        benchmark_function()
    end_event.record()
    di.synchronize()

    estimate_ms = start_event.elapsed_time(end_event) / max(estimate_runs, 1)
    if not math.isfinite(estimate_ms) or estimate_ms <= 0:
        return max_repeat

    repeat = int(target_ms / estimate_ms)
    return max(min_repeat, min(max_repeat, max(1, repeat)))


def compute_repeat_generic(
    fn: Callable[[], object],
    *,
    target_ms: float = 100.0,
    min_repeat: int = 10,
    max_repeat: int = 1000,
    estimate_runs: int = 5,
    default_cudagraph: bool = False,  # accepted for API symmetry; wall-clock timing doesn't use CG
) -> int:
    """
    Estimate how many repetitions are needed using wall-clock timing.
    Used for backends that don't have Triton's event-based timing (e.g., Pallas/TPU).
    """
    # Warm the pipeline once before collecting timing samples.
    _output = fn()
    synchronize_device()

    clear_l2 = _make_l2_cache_clearer()
    start = time.perf_counter()
    for _ in range(estimate_runs):
        clear_l2()
        # Keep the latest asynchronous output alive through synchronization.
        _output = fn()
    synchronize_device()
    end = time.perf_counter()

    estimate_ms = (end - start) * 1000 / max(estimate_runs, 1)
    if not math.isfinite(estimate_ms) or estimate_ms <= 0:
        return max_repeat

    repeat = int(target_ms / estimate_ms)
    return max(min_repeat, min(max_repeat, max(1, repeat)))


def _interleaved_budget_sweeps(
    fns: list[Callable[[], object]],
    clear_cache: Callable[[], None],
    max_total_ms: float,
) -> float:
    """How many full sweeps of an interleaved pass (a flush and a call of
    every function) ``max_total_ms`` pays for, by the measured cost of one.

    Repeat counts are sized from candidate kernel time alone, but for
    microsecond kernels the fixed per-call cost (L2 flush, launch and wrapper
    overhead) dominates, so an unbounded repeat can take minutes of wall clock
    on slow hosts. One timed sweep captures the true per-iteration cost. The
    count is not rounded: a budget short of one sweep reads below 1. ``inf``
    where the sweep cannot be measured.
    """
    synchronize_device()
    start = time.perf_counter()
    for fn in fns:
        clear_cache()
        fn()
    synchronize_device()
    sweep_ms = (time.perf_counter() - start) * 1000
    if not math.isfinite(sweep_ms) or sweep_ms <= 0:
        return math.inf
    return max_total_ms / sweep_ms


def _budgeted_repeats(budget_sweeps: float) -> int:
    """The repeats of a pass of single calls that a budget of
    ``budget_sweeps`` (``_interleaved_budget_sweeps``) holds: at least
    three, whatever the budget."""
    if not math.isfinite(budget_sweeps):
        return sys.maxsize
    return max(3, int(budget_sweeps))


def _interleaved_repeat_cap(
    fns: list[Callable[[], object]],
    clear_cache: Callable[[], None],
    max_total_ms: float,
) -> int:
    """Bound interleaved repeats by the measured cost of one full sweep
    (``_interleaved_budget_sweeps``)."""
    return _budgeted_repeats(_interleaved_budget_sweeps(fns, clear_cache, max_total_ms))


def _budgeted_batch_samples(
    samples: int, calls: int, functions: int, budget_sweeps: float
) -> int:
    """``samples`` of an interleaved pass, lowered to its time budget where
    one sample is a batch of ``calls`` flushed calls.

    ``budget_sweeps`` is the budget as a count of sweeps
    (``_interleaved_budget_sweeps``: one sweep is a flush and a call per
    function), as measured: not the repeats of a pass of single calls,
    which never go below three (``_budgeted_repeats``) and would let a pass
    under a budget of less than three sweeps run past it. One iteration of
    the batched pass replays a batch per function and the flush-only graph,
    ``functions + 1`` batches of ``calls`` flushes each, so that many of
    them fit. At least one sample is timed.
    """
    if not math.isfinite(budget_sweeps):
        return samples
    fits = int(budget_sweeps * (functions / (calls * (functions + 1))))
    return min(samples, max(1, fits))


def interleaved_bench(
    fns: list[Callable[[], object]],
    *,
    repeat: int,
    desc: str | None = None,
    default_cudagraph: bool = False,
    max_total_ms: float | None = None,
    process_group_name: str | None = None,
    l2_flush_mode: str | None = None,
    replay_batch_us: float | None = None,
    require_cudagraph: bool = False,
) -> list[float]:
    """
    Benchmark multiple functions at once, interleaving their executions to reduce
    the impact of external factors (e.g., load, temperature) on the
    measurements.

    The functions of a pass usually share their arguments, and the flushes
    between calls do not displace the L2 lines that a function's evict-last
    loads pinned (``_release_l2_pins``, which a search's candidate windows
    in ``do_bench`` run first). Every function of a pass therefore reads
    with the lines that any function of it pinned: a pass ranks its
    functions apart from what each one pins, and a function can read lower
    in a pass than in a window of its own. A release before each function's
    sample would instead credit each function the lines it pins itself,
    which survive the flushes of its own batch.

    Args:
        fns: List of functions to benchmark
        repeat: Number of times to repeat each benchmark
        desc: Optional description for progress bar
        default_cudagraph: Replay each function from a CUDA graph unless
            ``HELION_BENCHMARK_CUDAGRAPH`` says otherwise; a function that
            cannot be captured is timed as an eager call
        require_cudagraph: Replay every function from a CUDA graph or raise:
            no function is timed as an eager call beside the others' replays.
            Not with ``process_group_name``: a rank that raised would leave
            its peers waiting for the batch size it never sends
        max_total_ms: Optional wall-clock budget for the whole timed loop;
            ``repeat`` is lowered so one measured sweep times ``repeat`` fits
            (never below three), and so are the samples of batches that hold
            a flush per call (``_budgeted_batch_samples``; never below one)
        process_group_name: Distributed group whose ranks run this bench in
            lockstep; the sweeps that fit ``max_total_ms`` (each rank
            measures its own sweep; rank 0's count is taken), each
            function's capture (``_maybe_cudagraph_replay``) and the graph
            batch size are agreed across it so every rank launches the same
            number of kernels
        l2_flush_mode: L2 regime of the timed calls (``call``, ``off`` or
            ``replay``, see ``_l2_flush_mode``; the ``kernel`` timer is
            ``do_bench``'s); ``None`` reads ``HELION_AUTOTUNE_L2_FLUSH``
        replay_batch_us: Kernel time a batched graph replay holds
            (``do_bench``'s parameter of that name); ``None`` keeps the
            batches of the launch-floor rule. A caller that passes it
            compares the readings with others taken from such batches, so
            a function this pass cannot read from one has no reading here,
            ``inf``: one whose launch cannot be captured (the others are
            batched without it), and every function when the batch cannot
            be captured (``BatchedReplayUnavailable``). Without it a
            function that is not captured puts the whole pass on single
            calls, as before.
    """
    if not fns:
        return []
    if require_cudagraph and process_group_name is not None:
        raise ValueError(
            "interleaved_bench does not agree on a required CUDA graph capture "
            "across the ranks of a process group"
        )

    from triton import runtime

    flush_mode = _resolve_l2_flush_mode(l2_flush_mode)
    if flush_mode == "kernel":
        raise ValueError(
            "interleaved_bench times with CUDA events; the kernel timer is do_bench's"
        )
    # warmup
    for fn in fns:
        fn()
    clear_cache: Callable[[], None]
    if flush_mode != "off":
        flush_buffer = runtime.driver.active.get_empty_cache_for_benchmark()  # type: ignore[attr-defined]
        # (inside an ``l2_flush_sweep`` block every flush is followed by the
        # sweep)
        clear_cache = _with_sweep(
            functools.partial(
                runtime.driver.active.clear_cache,  # type: ignore[attr-defined]
                flush_buffer,
            ),
            flush_buffer,
        )
    else:
        clear_cache = _no_cache_clear
    clear_cache()
    di = runtime.driver.active.get_device_interface()  # type: ignore[attr-defined]
    budget_sweeps: float | None = None
    if max_total_ms is not None:
        # Every rank times its own sweep. The counts below follow from this
        # one, so the ranks agree on it before anything runs that many times
        # (a kernel that holds a collective hangs when ranks launch it
        # different numbers of times).
        budget_sweeps = sync_object(
            _interleaved_budget_sweeps(fns, clear_cache, max_total_ms),
            process_group_name=process_group_name,
        )
        repeat = min(repeat, _budgeted_repeats(budget_sweeps))
    di.synchronize()
    # (``required`` is named only where the caller asked for it, as the
    # other callers of the capture name what they ask)
    capture = (
        functools.partial(_maybe_cudagraph_replay, required=True)
        if require_cudagraph
        else _maybe_cudagraph_replay
    )
    benchmark_functions = [
        capture(
            fn,
            default_enabled=default_cudagraph,
            process_group_name=process_group_name,
        )
        for fn in fns
    ]
    # The functions this pass reads (see ``replay_batch_us``), as indices of
    # the ones it was given.
    unread = [math.inf] * len(fns)
    read = list(range(len(fns)))
    if replay_batch_us is not None:
        read = [j for j in read if benchmark_functions[j] is not fns[j]]
        if not read:
            _log.warning(
                "No reading of the %d functions of this pass: none of them "
                "is read from a CUDA graph replay",
                len(fns),
            )
            return unread
        fns = [fns[j] for j in read]
        benchmark_functions = [benchmark_functions[j] for j in read]

    calls = 1
    flush_replay: Callable[[], None] | None = None
    if fns and all(
        bf is not fn for bf, fn in zip(benchmark_functions, fns, strict=True)
    ):
        # Every function replays a CUDA graph: fold short calls into batches
        # (sizes agreed across ranks, see _build_batched_replays). Without a
        # per-call flush there is nothing to subtract: the batch is ``calls``
        # back-to-back replays whose one graph launch latency is amortized
        # (``replay`` mode flushes once before each replay).
        try:
            calls, benchmark_functions, flush_replay = _build_batched_replays(
                fns,
                benchmark_functions,
                clear_cache,
                di,
                mode=flush_mode,
                process_group_name=process_group_name,
                replay_batch_us=replay_batch_us,
            )
        except BatchedReplayUnavailable:
            _log.warning(
                "No reading of the %d functions of this pass: single replays "
                "are not comparable to batched ones",
                len(fns),
            )
            return unread
        if calls > 1:
            # Each sample now averages ``calls`` kernel executions.
            repeat = max(min(repeat, 20), math.ceil(repeat / calls))
        if budget_sweeps is not None and flush_replay is not None:
            # In the per-call regime a batch is ``calls`` flushed calls of
            # its function, which is what the budget counts: the twenty
            # batches kept above are twenty times ``calls`` of them per
            # function, whatever the budget and however long the slowest
            # function runs. A batch of one call counts as well: every
            # iteration also replays the graph of its flush, which the
            # sweep that sized the budget did not hold. The samples follow
            # from the sweeps the budget holds, not from the repeats above,
            # which keep three under any budget.
            repeat = _budgeted_batch_samples(repeat, calls, len(fns), budget_sweeps)

    # Large finalist passes can create hundreds of thousands of live timing
    # events outstanding at once. On ROCm that crashes in
    # hipEventCreateWithFlags. On XPU, each Event.record() submits a real
    # profiling-tag command to the queue, and the Level Zero backend only
    # reclaims completed events near a synchronization point, so per-event
    # cost grows superlinearly with the backlog (flat ~0.3ms/event when
    # synchronized every ~1000 events, tens of ms/event past ~100k
    # unsynchronized events), turning a single rebenchmark pass into a
    # multi-minute stall. Reuse a bounded set after collecting each batch's
    # timings, preserving the full sample count and interleaving.
    batch_size = repeat
    if torch.version.hip is not None or torch.xpu.is_available():
        batch_size = min(
            repeat, max(1, _INTERLEAVED_EVENT_PAIRS_CAP // max(1, len(fns)))
        )
    start_events = [
        [di.Event(enable_timing=True) for _ in range(batch_size)]
        for _ in range(len(fns))
    ]
    end_events = [
        [di.Event(enable_timing=True) for _ in range(batch_size)]
        for _ in range(len(fns))
    ]
    flush_events = (
        [
            (di.Event(enable_timing=True), di.Event(enable_timing=True))
            for _ in range(batch_size)
        ]
        if flush_replay is not None
        else None
    )

    # When a description is supplied we show a progress bar so the user can
    # track the repeated benchmarking loop.
    iterator = iter_with_progress(
        range(repeat),
        total=repeat,
        description=desc,
        enabled=desc is not None,
    )
    timings: list[list[float]] = [[] for _ in fns]
    for i in iterator:
        slot = i % batch_size
        for j in range(len(benchmark_functions)):
            if flush_replay is None:
                clear_cache()
            start_events[j][slot].record()
            benchmark_functions[j]()
            end_events[j][slot].record()
        if flush_events is not None:
            assert flush_replay is not None
            flush_events[slot][0].record()
            flush_replay()
            flush_events[slot][1].record()
        if slot + 1 == batch_size or i + 1 == repeat:
            di.synchronize()
            for j in range(len(fns)):
                if flush_events is None:
                    timings[j].extend(
                        start_events[j][k].elapsed_time(end_events[j][k]) / calls
                        for k in range(slot + 1)
                    )
                else:
                    timings[j].extend(
                        (
                            start_events[j][k].elapsed_time(end_events[j][k])
                            - flush_events[k][0].elapsed_time(flush_events[k][1])
                        )
                        / calls
                        for k in range(slot + 1)
                    )

    summarize = statistics.median if flush_events is None else _positive_median
    for j, samples in zip(read, timings, strict=True):
        unread[j] = summarize(samples)
    return unread


def _single_replay_estimate_us(
    replay: Callable[[], object],
    clear_cache: Callable[[], None],
    di: Any,  # noqa: ANN401
    samples: int = 3,
) -> float:
    """Best of ``samples`` flushed single replays, in microseconds."""
    best = math.inf
    for _ in range(samples):
        clear_cache()
        start = di.Event(enable_timing=True)
        end = di.Event(enable_timing=True)
        start.record()
        replay()
        end.record()
        di.synchronize()
        best = min(best, start.elapsed_time(end) * 1000.0)
    return best


def interleaved_bench_generic(
    fns: list[Callable[[], object]],
    *,
    repeat: int,
    desc: str | None = None,
    default_cudagraph: bool = False,  # accepted for API symmetry; wall-clock timing doesn't use CG
    max_total_ms: float | None = None,
    # it captures and batches nothing: the ranks run each function
    # ``repeat`` times, the caller's count or the cap of ``max_total_ms``,
    # which they agree on
    process_group_name: str | None = None,
) -> list[float]:
    """
    Benchmark multiple functions using wall-clock timing.
    Used for backends that don't have Triton's event-based timing (e.g., Pallas/TPU).

    A function whose device execution fails (see ``_execution_failed``) is not
    timed again and gets ``inf``.
    """
    # warmup
    _output: object = None
    for fn in fns:
        _output = fn()
    synchronize_device()

    clear_l2 = _make_l2_cache_clearer()
    if max_total_ms is not None:
        repeat = min(
            repeat,
            sync_object(
                _interleaved_repeat_cap(fns, clear_l2, max_total_ms),
                process_group_name=process_group_name,
            ),
        )
    all_times: list[list[float]] = [[] for _ in range(len(fns))]
    failed = [False] * len(fns)

    iterator = iter_with_progress(
        range(repeat),
        total=repeat,
        description=desc,
        enabled=desc is not None,
    )
    for _i in iterator:
        for j in range(len(fns)):
            if failed[j]:
                continue
            clear_l2()
            synchronize_device()
            start = time.perf_counter()
            # Dropping an asynchronous output before the sync can trigger device
            # buffer destruction inside the timed region.
            _output = fns[j]()
            synchronize_device()
            end = time.perf_counter()
            if _execution_failed(_output):
                failed[j] = True
                continue
            all_times[j].append((end - start) * 1000)  # convert to ms

    return [
        math.inf if failed[j] else statistics.median(times)
        for j, times in enumerate(all_times)
    ]


def mirrored_bench_generic(
    fns: list[Callable[[], object]],
    *,
    repeat: int,
    desc: str | None = None,
    after_call: Callable[[int], None] | None = None,
) -> MirroredBenchmarkTrace:
    """Benchmark functions in bounded, rotated forward/reverse sample pairs."""
    if not fns:
        return MirroredBenchmarkTrace([], [], [])

    # Every forward sweep is paired with its exact reverse so each function has
    # the same mean position within a pair. Rotate successive pairs to spread
    # any nonlinear thermal drift across the candidate set. Fast kernels batch
    # multiple individually timed calls into each retained sample so the trace is
    # bounded without reducing the requested timing work.
    sweep_count, calls_per_sample, total_calls = _mirrored_bench_call_layout(repeat)

    _output: object = None
    for index, fn in enumerate(fns):
        try:
            _output = fn()
            synchronize_device()
        finally:
            if after_call is not None:
                after_call(index)

    clear_l2 = _make_l2_cache_clearer()
    all_times: list[list[float]] = [[] for _ in fns]
    orders: list[list[int]] = []
    elapsed_ms: list[list[float]] = []
    indices = list(range(len(fns)))
    iterator = iter_with_progress(
        range(sweep_count),
        total=sweep_count,
        description=desc,
        enabled=desc is not None,
    )
    for sweep in iterator:
        offset = (sweep // 2) % len(indices)
        rotated = indices[offset:] + indices[:offset]
        order = rotated if sweep % 2 == 0 else list(reversed(rotated))
        sweep_times: list[float] = []
        for index in order:
            elapsed = 0.0
            for _ in range(calls_per_sample):
                clear_l2()
                synchronize_device()
                start = time.perf_counter()
                try:
                    output = fns[index]()
                    synchronize_device()
                    elapsed += (time.perf_counter() - start) * 1000
                    _output = output
                finally:
                    if after_call is not None:
                        after_call(index)
            sample = elapsed / calls_per_sample
            all_times[index].append(sample)
            sweep_times.append(sample)
        orders.append(order)
        elapsed_ms.append(sweep_times)

    return MirroredBenchmarkTrace(
        orders,
        elapsed_ms,
        [statistics.median(times) for times in all_times],
        sweep_count=sweep_count,
        calls_per_sample=calls_per_sample,
        total_calls=total_calls,
    )


def paired_device_micros_bench(
    fns: list[Callable[..., object]],
    reference_fn: Callable[..., object],
    *,
    device_micros_fn: Callable[[Callable[[], object]], float],
    desc: str | None = None,
) -> list[tuple[float, float]]:
    """Paired device-µs timing for the final-pick re-rank.

    Times each candidate and ``reference_fn`` via ``device_micros_fn`` and returns
    ``(candidate_micros, candidate_micros - reference_micros)`` per candidate (negative delta
    = faster on-device). Unlike single-call wall-clock µs, which on small Pallas
    matmuls is ~96-98% dispatch overhead, ``device_micros_fn`` reports on-chip µs so
    configs differing by a few µs are separable. An unusable trace yields
    ``(inf, inf)`` so the caller deranks it.
    """
    iterator = iter_with_progress(
        range(len(fns)),
        total=len(fns),
        description=desc,
        enabled=desc is not None,
    )
    results: list[tuple[float, float]] = []
    for j in iterator:
        candidate_micros = device_micros_fn(fns[j])
        reference_micros = device_micros_fn(reference_fn)
        if math.isfinite(candidate_micros) and math.isfinite(reference_micros):
            results.append((candidate_micros, candidate_micros - reference_micros))
        else:
            results.append((math.inf, math.inf))
    return results


# 100 calls/trace keeps the per-event average stable to ~0.1µs (measured), well
# below the multi-µs deltas the re-rank separates.
_PALLAS_AUTOTUNE_DEVICE_MICROS_DEFAULT_N_CALLS = 100
_PALLAS_AUTOTUNE_DEVICE_MICROS_DEFAULT_N_WARMUP = 5
# Min event count for a ``/device:TPU:0`` line to count as a kernel sample: above
# the DVFS counter lines (<=~17 events), below the kernel band (>=~40). Per-call
# us divides by the actual count, so partial-flush traces stay unbiased.
_PALLAS_AUTOTUNE_DEVICE_MICROS_MIN_TRACE_EVENTS = 20


def _autotune_rank_by_device_micros() -> bool:
    """True unless ``HELION_AUTOTUNE_PALLAS_RANK_BY`` opts out of device-µs ranking.

    Default ``device_time``; any other value (e.g. ``wall_time``) falls back to the
    legacy wall-clock paired-sample ranking. Pallas-only (the device-µs path is
    jax.profiler-based); inert on other backends.
    """
    value = (
        os.environ.get("HELION_AUTOTUNE_PALLAS_RANK_BY", "device_time").strip().lower()
    )
    return value == "device_time"


def _pallas_device_micros_for_fn(
    fn: Callable[[], object],
    *,
    n_calls: int,
    n_warmup: int,
) -> float:
    """Per-call on-device µs for ``fn`` under a single ``jax.profiler`` trace.

    Wraps ``n_calls`` invocations in one ``start_trace``/``stop_trace`` window,
    parses the ``.xplane.pb``, and returns ``total_ns / count / 1000`` for the
    dominant ``/device:TPU:0`` event (count >=
    ``_PALLAS_AUTOTUNE_DEVICE_MICROS_MIN_TRACE_EVENTS``, which excludes the DVFS
    counter line). Returns ``+inf`` when the trace is unusable (no ``jax``, no
    xplane/TPU plane, too few events). Kernel exceptions from ``fn`` propagate.
    """
    try:
        import jax  # pyrefly: ignore[missing-module-attribute]
    except ImportError:
        return math.inf

    # Warmup outside the trace window so first-call compile doesn't pollute it.
    for _ in range(n_warmup):
        fn()

    with tempfile.TemporaryDirectory(prefix="helion_autotune_device_micros_") as td:
        jax.profiler.start_trace(td)
        last_out: object = None
        try:
            for _ in range(n_calls):
                last_out = fn()
        finally:
            try:
                # Block on the last output so stop_trace sees every device event.
                if last_out is not None:
                    with contextlib.suppress(TypeError, AttributeError):
                        jax.block_until_ready(last_out)
                # Wait for queued TorchTPU kernels before stopping the trace.
                synchronize_device()
            finally:
                jax.profiler.stop_trace()

        matches = glob.glob(os.path.join(td, "**", "*.xplane.pb"), recursive=True)
        if not matches:
            return math.inf

        pd = jax.profiler.ProfileData.from_file(matches[0])
        best_total_ns = 0
        best_count = 0
        for plane in pd.planes:
            if plane.name != "/device:TPU:0":
                continue
            for line in plane.lines:
                totals: dict[str, int] = {}
                counts: dict[str, int] = {}
                for ev in line.events:
                    totals[ev.name] = totals.get(ev.name, 0) + ev.duration_ns
                    counts[ev.name] = counts.get(ev.name, 0) + 1
                for name, total in totals.items():
                    if (
                        counts[name] >= _PALLAS_AUTOTUNE_DEVICE_MICROS_MIN_TRACE_EVENTS
                        and total > best_total_ns
                    ):
                        best_total_ns, best_count = total, counts[name]
        if best_total_ns == 0:
            return math.inf
        return best_total_ns / best_count / 1000.0


def make_pallas_paired_device_micros_bench(
    *,
    n_calls: int = _PALLAS_AUTOTUNE_DEVICE_MICROS_DEFAULT_N_CALLS,
    n_warmup: int = _PALLAS_AUTOTUNE_DEVICE_MICROS_DEFAULT_N_WARMUP,
) -> Callable[..., list[tuple[float, float]]] | None:
    """Paired device-µs bench closure for the Pallas backend, or None.

    Returns None when the user opted out via ``HELION_AUTOTUNE_PALLAS_RANK_BY=wall_time``.
    Otherwise the closure has the :func:`paired_device_micros_bench` signature and
    captures ``n_calls`` / ``n_warmup``.
    """
    if not _autotune_rank_by_device_micros():
        return None

    def _bench(
        fns: list[Callable[..., object]],
        reference_fn: Callable[..., object],
        *,
        desc: str | None = None,
    ) -> list[tuple[float, float]]:
        def _device_micros_fn(fn: Callable[[], object]) -> float:
            return _pallas_device_micros_for_fn(fn, n_calls=n_calls, n_warmup=n_warmup)

        return paired_device_micros_bench(
            fns,
            reference_fn,
            device_micros_fn=_device_micros_fn,
            desc=desc,
        )

    return _bench


def _summarize_statistics_fallback(
    times: list[float],
    quantiles: list[float] | None,
    return_mode: str,
) -> float | tuple[float, ...]:
    """Triton's ``triton.testing._summarize_statistics`` for the timers that
    do not import Triton (``do_bench_generic``, Metal's): quantiles, when
    given, win over ``return_mode`` and interpolate between the sorted
    samples (one quantile alone, several as a list); ``"all"`` returns the
    samples.  A quantile that falls on a sample reads that sample, where
    Triton's ``0 * inf`` would read an infinite one (an unreadable window's
    lone ``inf``) as nan."""
    if quantiles is not None:
        ordered = sorted(times)
        last = len(ordered) - 1

        def quantile(q: float) -> float:
            if not 0 <= q <= 1:
                raise ValueError("Quantiles must be in the range [0, 1]")
            point = q * last
            lower, upper = math.floor(point), math.ceil(point)
            t = point - lower
            if t == 0:
                return ordered[lower]
            return (1 - t) * ordered[lower] + t * ordered[upper]

        readings = [quantile(q) for q in quantiles]
        if len(readings) == 1:
            return readings[0]
        return cast("tuple[float, ...]", readings)
    if return_mode == "all":
        return cast("tuple[float, ...]", times)
    if return_mode == "min":
        return min(times)
    if return_mode == "max":
        return max(times)
    if return_mode == "mean":
        return statistics.mean(times)
    return statistics.median(times)


def _estimate_runtime_and_warmup(
    run_batch: Callable[[int], float],
    *,
    warmup: int,
    rep: int,
    process_group_name: str | None,
) -> tuple[float, int, bool]:
    """Estimate one launch and identify a probe that is already a valid sample."""
    first_elapsed_ms = run_batch(1)
    first_estimate_ms = sync_object(
        first_elapsed_ms, process_group_name=process_group_name
    )
    if first_estimate_ms >= max(warmup, rep):
        # The setup call warmed the kernel, and this cache-cleared probe already
        # exceeds the complete timing window. Reuse it as the sole sample.
        return first_estimate_ms, 0, True

    remaining_elapsed_ms = run_batch(4)
    estimate_ms = sync_object(
        (first_elapsed_ms + remaining_elapsed_ms) / 5,
        process_group_name=process_group_name,
    )
    return estimate_ms, max(1, int(warmup / estimate_ms)), False


def _bytes_taken_from_device() -> int:
    """The bytes PyTorch's caching allocator has taken from the current CUDA
    device since the process started, which the blocks it gave back do not
    lower: the count rises when an allocation was served by the device (a
    new segment), and not by a block the allocator held.

    0 where there is no such count: before CUDA is initialized, on another
    device (XPU), and under another allocator, which is not asked
    (``cudaMallocAsync`` keeps no such count, and a pluggable allocator
    raises when it is asked for its statistics). With
    ``PYTORCH_NO_CUDA_MEMORY_CACHING=1`` (``PYTORCH_NO_HIP_MEMORY_CACHING``
    on ROCm) PyTorch's allocator holds no blocks and counts nothing: the
    count stays where it is."""
    if (
        not torch.cuda.is_initialized()
        or torch.cuda.get_allocator_backend() != "native"
    ):
        return 0
    stats = torch.cuda.memory_stats_as_nested_dict()
    return stats["reserved_bytes"]["all"]["allocated"]


def _settled_estimate_batch(
    run_batch: Callable[[int], float],
    count: int,
    *,
    process_group_name: str | None,
) -> float:
    """``run_batch(count)``, the time of the ``count`` flushed launches that
    size ``do_bench``'s windows, taken again when the caching allocator took
    memory from the device while they ran.

    Those launches are the first after ``do_bench`` took its L2 flush buffer,
    and the buffer can come out of the block the call's output lives in: it
    is cut from the block that the setup call's larger output just gave
    back, or it is the whole block a smaller output was cut from. The next
    call then finds no block for its output, and the allocator asks the
    device for one while the launch waits on the host, between the two
    events: a wait of up to hundreds of milliseconds that reads as the
    kernel's time. A long-kernel probe took it for its sample, and the
    five-launch estimate was a fifth of it too long per launch, which cut
    the timed repetitions. A benchmark worker's first two candidates launch
    into it (after the first, the accuracy check keeps a block of the
    output's size for its baseline), and so do a later candidate whose call
    takes a block of a size no call took before (a config with a workspace
    of its own) and the first timing of any process whose call writes more
    than the buffer holds. The batch taken again finds the blocks the first
    one left, and is taken as it reads.

    The ranks of a process group launch in lockstep, so they take the batch
    again together, when the count of any of them rose. Where no rank's
    allocator keeps a count (``_bytes_taken_from_device``) the batch is
    taken once, as it always was."""
    taken = _bytes_taken_from_device()
    elapsed = run_batch(count)
    if not all_ranks_agree(_bytes_taken_from_device() == taken, process_group_name):
        elapsed = run_batch(count)
    return elapsed


class _TraceEvent(NamedTuple):
    """A CUDA kernel activity of a ``kernel`` window: name, start and end in
    integer nanoseconds (epoch nanoseconds in float microseconds would snap to
    a 0.25 us grid)."""

    name: str
    start: int
    end: int


def _cuda_kernel_events(run: Callable[[], None]) -> list[_TraceEvent]:
    """The CUDA kernel activities ``run`` launches on the current device, in
    start order, read from the raw activity records (building the profiler's
    event tree costs more than the window). Work this process runs on another
    device meanwhile is not the window's."""
    device = torch.cuda.current_device()
    with profile(activities=[ProfilerActivity.CUDA]) as prof:
        run()
    events = [
        _TraceEvent(event.name(), event.start_ns(), event.end_ns())
        for event in prof.profiler.kineto_results.events()  # pyrefly: ignore[missing-attribute]
        if event.device_type() == torch.autograd.DeviceType.CUDA
        and event.device_index() == device
    ]
    return sorted(events, key=lambda event: event.start)


class _TraceCallUnreadable(RuntimeError):
    """A traced call behind a sequence's work that has no reading
    (``_kernel_trace_samples``): it ended inside its work's tail, which a
    call that waits for the work it reads cannot. ``_do_bench_kernel_durations``
    reads the window as unreadable with this reason, apart from a trace that
    does not split into its calls."""


def _kernel_trace_samples(
    events: Sequence[_TraceEvent],
    calls: int,
    per_flush: int,
    work_events: int = 0,
    alone_runs: int = 0,
) -> list[tuple[int, float]] | None:
    """Per call of a trace of ``calls`` x [flush, marker, call]: its first
    kernel's start (ns) and its device milliseconds; ``None`` when the trace
    is not that. The marker (``_TRACE_MARKER``, a kernel named for this timer)
    delimits the calls: a call's own fills may share the flush's name and
    size, and calls may launch different kernels.

    With ``work_events``, every call starts with that many events of a
    sequence's work (``KernelSequenceWork``: [flush, marker, work, call]),
    and ``alone_runs`` runs of [flush, marker, work] close the trace. A
    call's milliseconds run to the end of its last kernel from its work's
    last kernel's start plus that kernel's duration alone, its median
    duration in those runs: what the call adds to the sequence's span, a
    delay of the work's last kernel included; behind a work whose last
    kernel ran shorter than alone they may be zero or less. Without such
    runs they run from the end of the work's last kernel. A call that ends
    inside its work's tail raises ``_TraceCallUnreadable``."""
    starts = [
        index for index, event in enumerate(events) if event.name == _TRACE_MARKER
    ]
    if (
        calls < 1
        or len(starts) != calls + alone_runs
        or starts[0] != per_flush
        or any(
            after - before <= per_flush + 1
            for before, after in itertools.pairwise(starts)
        )
        or starts[-1] + 1 >= len(events)
    ):
        return None
    ends = [after - per_flush for after in starts[1:]] + [len(events)]
    calls_events = [
        events[begin + 1 : end] for begin, end in zip(starts, ends, strict=True)
    ]
    if work_events:
        runs = calls_events[len(calls_events) - alone_runs :]
        calls_events = calls_events[: len(calls_events) - alone_runs]
        if any(len(run) != work_events for run in runs) or any(
            len(call) <= work_events for call in calls_events
        ):
            return None
        # Where the work's last kernel alone ends: every call is read from that
        # kernel's start, which the candidate cannot move (it starts after it,
        # at the earliest as its programmatic dependent), plus the session's
        # duration of that kernel alone, so a dependent launch that slows it
        # pays for the delay (calls rank by the sequence's span).
        durations = sorted(run[-1].end - run[-1].start for run in runs)
        duration = durations[len(durations) // 2] if durations else None
        samples = []
        for call in calls_events:
            work_end = max(event.end for event in call[:work_events])
            end = max(event.end for event in call)
            # A candidate that ended inside the work's tail would add nothing;
            # one waiting for the work it reads cannot, so such a call is no
            # reading.
            if end <= work_end:
                raise _TraceCallUnreadable(
                    "traced a call that ended inside its work's tail"
                )
            last = call[work_events - 1]
            start = work_end if duration is None else last.start + duration
            # A call whose work's last kernel ran shorter than alone by more
            # than the call takes reads zero or less. Its sample stands: the
            # work's spread from call to call enters every call alike, and the
            # window's median damps it (``_do_bench_kernel_durations`` reads a
            # window whose samples' median, or whose statistic, is zero or
            # less as unreadable).
            samples.append((call[0].start, (end - start) / 1e6))
        return samples
    # A call's span, first kernel start to last kernel end: summing the
    # kernels would count a dependent launch's (PDL) overlap with its
    # primary twice and drop the gaps between kernels.
    return [
        (call[0].start, (max(event.end for event in call) - call[0].start) / 1e6)
        for call in calls_events
    ]


# The kernel that delimits calls, its launcher per CUDA device, and the
# sweep that identifies the cold timer's pin release in a short trace.
_TRACE_MARKER = "helion_kernel_timer_marker"
_trace_markers: dict[int, Callable[[], None]] = {}
_TRACE_SWEEP = "helion_l2_sweep_evict_last"


@functools.cache
def _trace_marker_kernel() -> Any:  # noqa: ANN401
    """``_TRACE_MARKER``: a one-program Triton store no benchmarked call
    launches (compiled once, launched per device)."""
    import triton
    import triton.language as tl

    @triton.jit
    def helion_kernel_timer_marker(flag) -> None:  # noqa: ANN001
        tl.store(flag, 1)

    assert helion_kernel_timer_marker.__name__ == _TRACE_MARKER
    return helion_kernel_timer_marker


def _trace_marker() -> None:
    """Launch ``_TRACE_MARKER`` on the current device."""
    device = torch.cuda.current_device()
    launch = _trace_markers.get(device)
    if launch is None:
        # uninitialized: a fill would be a kernel of its own in the trace
        flag = torch.empty(1, dtype=torch.int32, device=f"cuda:{device}")
        launch = _trace_markers[device] = functools.partial(
            _trace_marker_kernel()[(1,)], flag
        )
    launch()


def _is_graph_replay(fn: Callable[[], object]) -> bool:
    """A bound ``graph.replay`` method, as passed by the cold timer."""
    return (
        isinstance(fn, MethodType)
        and isinstance(fn.__self__, torch.cuda.CUDAGraph)
        and fn == fn.__self__.replay
    )


def _matches_repeated_trace(
    names: list[str], unit: list[str], per_flush: int, *, short: bool
) -> bool:
    """Match whole units, allowing exactly one deletion when ``short``.

    The flush and marker are ordered. Parallel kernels of a graph may
    start in either order, so compare names with their multiplicities.
    Only the names are compared this way. The timer reads the original
    events in start order.
    """
    width = len(unit)
    split = per_flush + 1
    prefix = unit[:split]
    kernels = sorted(unit[split:])

    def matches(start: int) -> bool:
        return (
            names[start : start + split] == prefix
            and sorted(names[start + split : start + width]) == kernels
        )

    # Remove complete units from both ends to isolate the short one.
    left, right = 0, len(names)
    while right - left >= width and matches(left):
        left += width
    if not short:
        return left == right
    while right - left >= width and matches(right - width):
        right -= width
    if right - left != width - 1:
        return False
    # The loss is either after an intact marker or in the ordered prefix.
    partial = names[left:right]
    if partial[:split] == prefix:
        return Counter(partial[split:]) <= Counter(kernels)
    return sorted(partial[per_flush:]) == kernels and any(
        partial[:per_flush] == prefix[:i] + prefix[i + 1 :] for i in range(split)
    )


def _retry_short_trace(
    run: Callable[[], None],
    events: list[_TraceEvent],
    *,
    repeats: int,
    per_flush: int,
    width: int,
    process_group_name: str | None = None,
) -> list[_TraceEvent] | None:
    """Collect once more only if one lost activity explains the whole trace.

    The only prelude we retry is the cold timer's pin release, recognizable
    by its sweep. A general prelude can itself issue different numbers of
    kernels on successive calls.
    """
    if repeats < 2 or len(events) + 1 != repeats * width:
        return None

    # At least one end still holds a complete unit. Match names so a
    # displaced marker or foreign work cannot be mistaken for a loss.
    names = [event.name for event in events]
    for unit in (names[:width], names[-width:]):
        if unit[per_flush] != _TRACE_MARKER or unit.count(_TRACE_MARKER) != 1:
            continue
        if unit[1:per_flush] != [_TRACE_SWEEP] * (per_flush - 1):
            continue
        if not _matches_repeated_trace(names, unit, per_flush, short=True):
            continue
        if _kernel_timer_preconditions(process_group_name):
            retry = _cuda_kernel_events(run)
            if len(retry) == repeats * width and _matches_repeated_trace(
                [event.name for event in retry], unit, per_flush, short=False
            ):
                return retry
        break
    return None


def _traced_flush_events(
    clear_cache: Callable[[], None],
    di: Any,  # noqa: ANN401
    after: Callable[[], object] | None = None,
    *,
    prelude: TimedPrelude | None = None,
) -> tuple[int, int, int]:
    """The trace events ``clear_cache`` issues before a marker and those
    ``after`` issues behind it, from a trace of [``clear_cache``, marker,
    ``after``] twice, and the events of that trace; zeros when the trace is
    not that (the caller says what follows), as when events follow a marker
    without an ``after`` (foreign work on the device). When ``clear_cache``
    includes a prelude, only a pin release can be retried."""

    def footprint() -> None:
        for _ in range(2):
            clear_cache()
            _trace_marker()
            if after is not None:
                after()
        di.synchronize()

    _trace_marker()  # compiled outside the trace
    events = _cuda_kernel_events(footprint)
    if after is None and len(events) % 2:
        per_flush = 1 + int(l2_flush_sweep_enabled()) + int(prelude is not None)
        events = (
            _retry_short_trace(
                footprint, events, repeats=2, per_flush=per_flush, width=per_flush + 1
            )
            or events
        )
    markers = [
        index for index, event in enumerate(events) if event.name == _TRACE_MARKER
    ]
    per_flush = markers[0] if markers else 0
    behind = (len(events) - 2 * (per_flush + 1)) // 2
    if (
        per_flush > 0
        and behind >= 0
        and (after is not None or behind == 0)
        and markers == [per_flush, 2 * per_flush + 1 + behind]
        and len(events) == 2 * (per_flush + 1 + behind)
    ):
        return per_flush, behind, len(events)
    return 0, 0, len(events)


def _learn_flush_trace(
    clear_cache: Callable[[], None],
    di: Any,  # noqa: ANN401
) -> int:
    """The trace events one flush issues, learned once per process (the first
    profiling session takes ~1 s to start); zero disables the timer for the
    process: no events (another tool holds the activity API) or a trace that
    is not [flush, marker] twice (foreign work on the device). Inside an
    ``l2_flush_sweep`` block that sweeps, ``clear_cache`` is the flush and the
    sweep, whose events are learned and kept apart from the flush's."""
    global _flush_trace, _flush_sweep_trace
    learned = _learned_flush_trace()
    if learned is None:
        learned, _, traced = _traced_flush_events(clear_cache, di)
        if _L2_FLUSH_SWEEP.get():
            _flush_sweep_trace = learned
        else:
            _flush_trace = learned
        if learned == 0:
            _log.warning(
                "the CUDA activity trace shows %d events for two flushed "
                "markers (another tool holds it, or other work ran on the "
                "device); timing per-call flushed with CUDA events",
                traced,
            )
    return learned


def _learned_flush_trace() -> int | None:
    """The flush's trace events learned in this process for the enclosing
    ``l2_flush_sweep`` block (``_learn_flush_trace``), None before."""
    return _flush_sweep_trace if _L2_FLUSH_SWEEP.get() else _flush_trace


# The trace events of one flush followed by a prelude's work, per prelude
# (``_learn_prelude_flush_trace``), and of one flush followed by the sweep
# and the work (``l2_flush_sweep``).
_prelude_flush_traces: weakref.WeakKeyDictionary[object, int] = (
    weakref.WeakKeyDictionary()
)
_prelude_flush_sweep_traces: weakref.WeakKeyDictionary[object, int] = (
    weakref.WeakKeyDictionary()
)


def _prelude_traces() -> weakref.WeakKeyDictionary[object, int]:
    """The per-prelude footprints of the enclosing ``l2_flush_sweep`` block."""
    return (
        _prelude_flush_sweep_traces if _L2_FLUSH_SWEEP.get() else _prelude_flush_traces
    )


def _learn_prelude_flush_trace(
    clear_cache: Callable[[], None],
    di: Any,  # noqa: ANN401
    prelude: TimedPrelude,
) -> int:
    """``_learn_flush_trace`` for a window behind ``prelude``, whose
    ``clear_cache`` is the flush and then the prelude's work
    (``_flush_then_prelude``): the events both issue before the marker,
    learned once per prelude (its work is the same for every candidate); zero
    when the trace is not [flush, work, marker] twice. The flush alone keeps
    the footprint ``_learn_flush_trace`` learned. (Inside an
    ``l2_flush_sweep`` block that sweeps, the sweep runs between the two and
    the footprint is kept apart.)"""
    traces = _prelude_traces()
    events = traces.get(prelude)
    if events is None:
        events, _, traced = _traced_flush_events(clear_cache, di, prelude=prelude)
        traces[prelude] = events
        if events == 0:
            _log.warning(
                "the CUDA activity trace shows %d events for two runs of a "
                "flush, a prelude's work and a marker, not the same events "
                "twice (the work differs from run to run, or other work ran "
                "on the device): windows behind this prelude have no trace "
                "reading",
                traced,
            )
    return events


# The trace events of a sequence's work after the marker, per prelude
# (``_learn_sequence_work_trace``; -1 where two runs differ), behind a
# flush and behind a flush and the sweep (``l2_flush_sweep``).
_sequence_work_traces: weakref.WeakKeyDictionary[object, int] = (
    weakref.WeakKeyDictionary()
)
_sequence_work_sweep_traces: weakref.WeakKeyDictionary[object, int] = (
    weakref.WeakKeyDictionary()
)


# Why the work of a sequence that runs from a CUDA graph does not replay
# from one here, per prelude (``_sequence_replay_refusal``).
_sequence_replay_refusals: weakref.WeakKeyDictionary[object, str] = (
    weakref.WeakKeyDictionary()
)

# The longest work, in microseconds a flushed replay, behind which a search
# settles on windows of replays (``_sequence_work_too_long``).  A call of a
# few microseconds needs 62 calls a batch (``_sequence_batch_min_calls``),
# each batch replayed three times and beside one of the work alone: behind
# 25 ms of work that is ten seconds a window, a third of the benchmark
# worker's default timeout.  Behind longer work the search keeps CUDA
# events for all its candidates.  That is the search's decision, made once
# when it settles on its timer: decided by candidate (the short calls
# refused, the long ones read) it would lose a search its fastest members
# and keep the slower ones, and decided again by every window, a worker
# that replaces another in the middle of a search could read the work a
# little longer and refuse what the search has settled on.
_SEQUENCE_WORK_MAX_US = 25_000.0
# The benchmark worker's timeout, in seconds, that this bound is sized for
# (the default of ``autotune_benchmark_timeout``).
_SEQUENCE_WORK_TIMEOUT_S = 30.0
# The flushed replays of the work that the decision reads the shortest of.
_SEQUENCE_WORK_SAMPLES = 3


def _sequence_work_max_us(timeout_s: float | None) -> float:
    """``_SEQUENCE_WORK_MAX_US`` for a worker that gives a job ``timeout_s``
    seconds (``autotune_benchmark_timeout``): in proportion, so that a
    window of the finest batch stays a third of the timeout; the default's
    bound where the timeout is not known."""
    if timeout_s is None:
        return _SEQUENCE_WORK_MAX_US
    return _SEQUENCE_WORK_MAX_US * timeout_s / _SEQUENCE_WORK_TIMEOUT_S


def _sequence_work_too_long(
    prelude: KernelSequenceWork, timeout_s: float | None = None
) -> str | None:
    """Why a search behind ``prelude`` (the work of a sequence that runs
    from a CUDA graph, which this process has captured once already:
    ``_learn_sequence_work_trace``) should not settle on windows of
    replays: one flushed replay of the work takes more than
    ``_sequence_work_max_us(timeout_s)``, by the shortest of
    ``_SEQUENCE_WORK_SAMPLES``; ``None`` where it does not, and for work
    that is no call.  Asked once a search, of the worker's probe
    (``prelude_trace_unready_reason`` with ``settling``): no window asks
    it."""
    if prelude.empty:
        return None
    # (inside an ``l2_flush_sweep`` block the clearer sweeps too)
    clear_cache = _make_l2_cache_clearer()
    replay = _replayed_once(prelude.run, torch.cuda)
    work_us = _single_replay_estimate_us(
        replay, clear_cache, torch.cuda, samples=_SEQUENCE_WORK_SAMPLES
    )
    longest_us = _sequence_work_max_us(timeout_s)
    if work_us > longest_us:
        return (
            f"one replay of it takes {work_us / 1000.0:.1f} ms, and a search "
            "reads its candidates from replays behind work of at most "
            f"{longest_us / 1000.0:.0f} ms"
        )
    return None


def _device_fault(error: BaseException) -> bool:
    """Whether ``error`` is the device's and not the capture's: an
    allocation that failed (PyTorch's or the driver's) or an error that
    leaves the CUDA context unusable. Such an error says nothing about
    whether a call can be captured, and whoever caught it as a capture
    failure would time the next call on a broken context."""
    return (
        isinstance(error, torch.OutOfMemoryError)
        or match_device_out_of_memory(error)
        or match_unrecoverable_runtime_error(error)
    )


def _replayed_once(
    fn: Callable[[], object],
    di: Any,  # noqa: ANN401
) -> Callable[[], object]:
    """The replay of one CUDA graph of a call of ``fn``
    (``_make_cudagraph_replay``), replayed once: the tensors the capture
    allocated hold what the call makes, and the first replay's one-time
    costs are behind it."""
    replay = _make_cudagraph_replay(fn)
    replay()
    di.synchronize()
    return replay


def _sequence_replay_refusal(prelude: KernelSequenceWork) -> str | None:
    """Why the work of a sequence that runs from a CUDA graph
    (``KernelSequenceWork.replayed``) is not replayed from one in this
    process, ``None`` where it is (or where no capture has failed yet):
    ``HELION_BENCHMARK_CUDAGRAPH=0`` turns the timers' graphs off, CUDA
    graphs are unavailable (``_cudagraph_unavailable_reason``), or a capture
    of the work failed (``_learn_sequence_work_trace``: a step that
    synchronizes with the host). Behind such work no window has a reading
    of the timer that replays the sequence
    (``prelude_trace_unready_reason``): launched from the host, the work
    and the candidate would read on another scale than the sequence runs
    on, and than the windows of a process that does replay them."""
    if not _env_get_bool(_BENCHMARK_CUDAGRAPH_ENV, default=True):
        return f"{_BENCHMARK_CUDAGRAPH_ENV} turns CUDA graph benchmarking off"
    reason = _cudagraph_unavailable_reason()
    if reason is not None:
        return f"CUDA graphs are unavailable ({reason})"
    return _sequence_replay_refusals.get(prelude)


def _learn_sequence_work_trace(
    clear_cache: Callable[[], None],
    di: Any,  # noqa: ANN401
    prelude: KernelSequenceWork,
) -> int | None:
    """The trace events a sequence's work issues (``KernelSequenceWork``),
    from a trace of [``clear_cache`` (the flush, and the sweep inside an
    ``l2_flush_sweep`` block that sweeps), marker, work] twice, learned once
    per prelude (its work is the same for every candidate); ``None`` when
    the flush has no footprint or the trace is not that (the work differs
    from run to run, or other work ran on the device). The work runs as the
    windows run it: for a sequence that runs from a CUDA graph
    (``KernelSequenceWork.replayed``) as the replay of a graph of it,
    captured for this trace alone, and ``None`` where that work is not
    replayed (``_sequence_replay_refusal``: a capture that fails here, other
    than by a fault of the device, which propagates, is remembered for the
    prelude). The windows behind such work read between CUDA events and
    need no trace (``_sequence_batches``); they are a search's where its
    worker answers for this one, so that a worker that cannot replay the
    work and one that can do not rank on two scales."""
    per_flush = _learn_flush_trace(clear_cache, di)
    if per_flush == 0:
        return None
    if prelude.replayed and _sequence_replay_refusal(prelude) is not None:
        return None
    traces = (
        _sequence_work_sweep_traces if _L2_FLUSH_SWEEP.get() else _sequence_work_traces
    )
    learned = traces.get(prelude)
    if learned is None and prelude.replayed and prelude.empty:
        # (no call to capture or to trace: a capture of nothing is a graph
        # without a node, which PyTorch warns of)
        learned = traces[prelude] = 0
    if learned is None:
        run_work: Callable[[], object] = prelude.run
        if prelude.replayed:
            try:
                run_work = _replayed_once(prelude.run, di)
            except Exception as error:
                if _device_fault(error):
                    raise
                _sequence_replay_refusals[prelude] = (
                    f"a capture of the work failed: {type(error).__name__}: {error}"
                )
                return None
        flush, work, traced = _traced_flush_events(clear_cache, di, run_work)
        learned = work if flush == per_flush else -1
        traces[prelude] = learned
        if learned < 0:
            _log.warning(
                "the CUDA activity trace shows %d events for two runs of a "
                "flush, a marker and a sequence's work, not the same events "
                "twice (the work differs from run to run, or other work ran "
                "on the device): windows behind this work have no trace "
                "reading",
                traced,
            )
    return None if learned < 0 else learned


def prelude_trace_unready_reason(
    prelude: TimedPrelude,
    *,
    settling: bool = False,
    timeout_s: float | None = None,
) -> str | None:
    """Why a process that can trace (``kernel_timer_unready_reason`` is None)
    cannot time windows behind ``prelude`` from the trace, ``None`` when it
    can: the footprint of the flush and the prelude's work is learned here
    (``_learn_prelude_flush_trace``, or ``_learn_sequence_work_trace`` for a
    sequence's work), and there is none when two runs of the work do not
    show the same events. ``do_bench`` would then time the window with CUDA
    events, as it does where the flush has no footprint; the benchmark
    worker asks first (``BenchmarkJob``) and gives no reading.

    ``settling`` is the question of a search that chooses its timer (the
    worker's probe, once a search): behind the work of a sequence that
    runs from a CUDA graph it also has a reason where the work is too long
    for windows of replays (``_sequence_work_too_long``, by the seconds
    the worker gives a job, ``timeout_s``). A window does
    not ask that: the search has settled, and the worker that times it,
    which may have replaced the one that was asked, replays whatever the
    work takes there."""
    if isinstance(prelude, KernelSequenceWork):
        # (inside an ``l2_flush_sweep`` block the clearer sweeps too)
        if (
            _learn_sequence_work_trace(_make_l2_cache_clearer(), torch.cuda, prelude)
            is None
        ):
            refusal = _sequence_replay_refusal(prelude) if prelude.replayed else None
            if refusal is not None:
                return (
                    "the work of a sequence that runs from a CUDA graph does "
                    f"not replay from one here: {refusal}"
                )
            return (
                "the CUDA activity trace of the sequence's work is not the "
                "same from one run to the next"
            )
        if settling and prelude.replayed:
            too_long = _sequence_work_too_long(prelude, timeout_s)
            if too_long is not None:
                return (
                    "the work of a sequence that runs from a CUDA graph is "
                    f"too long for windows of replays: {too_long}"
                )
        return None
    traces = _prelude_traces()
    if prelude not in traces:
        # (inside an ``l2_flush_sweep`` block the clearer sweeps too)
        clear_cache = functools.partial(
            _flush_then_prelude, _make_l2_cache_clearer(), prelude
        )
        _learn_prelude_flush_trace(clear_cache, torch.cuda, prelude)
    if traces[prelude] == 0:
        return (
            "the CUDA activity trace of the prelude's work is not the same "
            "from one run to the next"
        )
    return None


def kernel_timer_available(process_group_name: str | None = None) -> bool:
    """Whether the build and the process group admit ``kernel`` windows: an
    NVIDIA build that collects CUDA activity, and no process group (whether a
    rank can trace is its own; ranks that time in lockstep must take one
    path). Checked without a profiling session, which would leave the
    activity API attached to this process and slow its every later launch;
    the process that times the windows also checks its own profiler state
    (``kernel_timer_unready_reason``)."""
    return (
        torch.cuda.is_available()
        and torch.version.hip is None
        and ProfilerActivity.CUDA in supported_activities()
        and not (process_group_name is not None and dist.is_initialized())
    )


def _kernel_timer_preconditions(process_group_name: str | None) -> bool:
    """``kernel_timer_available`` and no profiler running in any thread of
    this process: a second session would cancel its trace."""
    return (
        kernel_timer_available(process_group_name)
        # a session of any thread (the flag), or of this one
        and not autograd_profiler._is_profiler_enabled
        and not torch.autograd._profiler_enabled()
    )


def kernel_timer_unready_reason() -> str | None:
    """Why this process cannot time ``kernel`` windows from the trace on the
    current device, ``None`` when it can: the preconditions, and the flush's
    trace footprint learned (a profiling session, once per process; the
    benchmark worker answers before the final selection labels its column
    ``kernel``)."""
    if not kernel_timer_available():
        return "no NVIDIA device whose CUDA activity this build collects"
    if not _kernel_timer_preconditions(None):
        return "a profiler is running in the timing process"
    if _learned_flush_trace() is None:
        # (inside an ``l2_flush_sweep`` block the clearer sweeps too)
        _learn_flush_trace(_make_l2_cache_clearer(), torch.cuda)
    if _learned_flush_trace() == 0:
        return "the CUDA activity trace is held by another tool or shows other work"
    return None


# A window behind the work of a sequence that runs from a CUDA graph times
# two graphs of batches (``_sequence_batches``) in pairs of replays. A batch
# holds as many calls as let ``_SEQUENCE_WINDOW_PAIRS`` pairs fit the
# window, at most ``_SEQUENCE_BATCH_MAX_CALLS`` and at least what its
# call's reading needs (``_sequence_batch_min_calls``), and a batch of
# ``_SEQUENCE_PROBE_CALLS`` calls sizes it. A sample is the difference of
# two event readings over a
# batch's calls, so it reads in steps of the event clock's step over those
# calls (0.03 us for 64 calls), and the device's spread from call to call
# enters it over as many calls: few pairs of long batches read a short
# kernel behind long work more closely than many pairs of short ones.
_SEQUENCE_WINDOW_PAIRS = 3
_SEQUENCE_BATCH_MAX_CALLS = 64
_SEQUENCE_PROBE_CALLS = 2


# What a sample's step may be at most where a batch is too short for the
# trace clock's: this share of what the call adds to its sequence. A
# search's tie rule never takes less than ``pattern_search._TIE_FLOOR`` for
# a tie, over ``_TIE_TICKS`` steps of its timer: this many steps are under
# that floor.
_SEQUENCE_STEP_SHARE = 0.0015


def _sequence_batch_min_calls(added_us: float | None = None) -> int:
    """The calls a sized batch of a replayed sequence's window holds at
    least, for a call that adds ``added_us`` to its sequence's time (None:
    not known): as many as bring a sample's step (the event clock's, over
    the batch's calls) to the step of the trace's clock
    (``KERNEL_TRACE_TICK_US``; 62 calls of the 1.95 us of a CUDA event) or,
    where fewer do, to ``_SEQUENCE_STEP_SHARE`` of what the call adds.

    A search that settled on the kernel timer takes its readings to move in
    steps of the trace's clock (``PopulationBasedSearch.candidate_timer_tick``),
    behind a sequence that is launched call by call and behind one that is
    replayed alike, and counts a step of its timer as a tie
    (``pattern_search.trace_tie_tolerance``). Three pairs of 62 calls fit
    the window of a sequence that takes up to 134 us a call. Behind a
    longer one a short call still gets its 62 calls, in fewer pairs (a
    window that outlasts ``rep`` where one pair does): its reading would
    otherwise move in steps of several percent that the search takes for
    finer ones. A long call does not need them: a step under
    ``_SEQUENCE_STEP_SHARE`` of its reading is under the floor of the tie
    rule whatever the search takes its timer's step for, so a call of 5 ms
    is timed once a batch, as before. (The work's own length is bounded
    where a search settles on these windows: ``_sequence_work_max_us``.)"""
    finest = math.ceil(event_tick_us() / KERNEL_TRACE_TICK_US)
    if added_us is None or not math.isfinite(added_us) or added_us <= 0.0:
        return finest
    share = math.ceil(event_tick_us() / (_SEQUENCE_STEP_SHARE * added_us))
    return max(1, min(finest, share))


def _sequence_batches(
    benchmark_function: Callable[[], object],
    clear_cache: Callable[[], None],
    di: Any,  # noqa: ANN401
    work: KernelSequenceWork,
    rep: float,
    fixed_repetitions: int | None = None,
    *,
    warmup: float = 0.0,
    probe_long_kernel: bool = False,
) -> tuple[int, float, Callable[[], None], Callable[[], None], float | None]:
    """The two batches of a window of ``rep`` milliseconds behind the work
    of a sequence that runs from a CUDA graph
    (``KernelSequenceWork.replayed``): ``(calls, call_us, with_call,
    alone, probed)``, the replay of a graph of ``calls`` x [flush, work,
    call], the replay of one of ``calls`` x [flush, work], and what one
    [flush, work, call] takes in a first batch of ``_SEQUENCE_PROBE_CALLS``
    calls, which sizes the two: as many calls as let
    ``_SEQUENCE_WINDOW_PAIRS`` pairs fit the window, at most
    ``_SEQUENCE_BATCH_MAX_CALLS``. Each has been replayed once: the first
    replay's one-time costs are behind it.

    Where that is fewer calls than bring a sample's step to the trace
    clock's (a sequence of more than 134 us a call), a batch of the work
    alone of the first batch's calls says what the call adds, and the
    batches hold the calls that such a call's reading needs
    (``_sequence_batch_min_calls``). Under ``probe_long_kernel`` a call
    whose [flush, work, call] outlasts both windows and that the two
    first batches read as finely as it needs (one that adds 651 us or
    more) is read from them (``probed``, in milliseconds, with the first
    batches in the place of the sized ones; ``do_bench``'s long-kernel
    probe): nothing more is captured or replayed for it. ``probed`` is
    None otherwise. A search settles on these windows only behind work
    of ``_sequence_work_max_us`` a replay at most
    (``_sequence_work_too_long``: 25 ms for a worker that gives a job the
    default 30 seconds, in proportion for another timeout), so the 62
    calls a batch of a short call take a window about ten seconds at worst
    by default, a third of the timeout.

    A window of ``fixed_repetitions`` calls (the retry of a config whose
    window timed out) has no first batch and no estimate (``call_us`` is
    not a number): its batches hold the largest count of calls, up to
    ``_SEQUENCE_BATCH_MAX_CALLS``, that divides the count asked for, so
    that whole pairs time exactly that many. Such a reading moves in
    coarser steps than a sized window's (the event clock's over fewer
    calls); it is of a config that outlasted a whole window.

    The graphs capture into one memory pool, on one stream: each run of
    the work then takes the blocks an earlier run gave back, so the work
    writes the same addresses in both graphs, and what a kernel takes
    depends on where its operands lie. With a pool for each graph, the
    fourth kernel of better-benchmark's var_mean_841c9dfd6146 (1.9 us
    behind 94 us of work) read 1.70 to 2.11 us in eight windows on a
    GB300: the two graphs' work differed by up to 0.3 us from one capture
    to the next. With one pool it read 1.89 to 1.98 us. The graphs are
    the window's and are replayed in it alone, in turn: the candidate's
    module is unloaded behind the window, which can take a library that a
    step of the work shares with it
    (``precompile_future._unload_compiled_fn``).

    Inside an ``l2_flush_sweep`` block that sweeps, ``clear_cache`` is the
    flush and the sweep, and a graph holds neither: a batch of flushed
    calls with the sweep inside read hinted calls low (``l2_flush_sweep``).
    A batch is then ``calls`` x [flush and sweep, launched from the host;
    the replay of a graph of one call], which the device runs one behind
    the other for as long as a flush and a sweep outlast the host's two
    launches (they take the device tens of microseconds).

    Behind work that is no call (``KernelSequenceWork.empty``, a
    sequence's first or only kernel) the batches are ``calls`` x [flush, call] and
    ``calls`` x [flush]; where the flush is launched from the host, the
    second is the flushes alone, with no graph of nothing."""

    def work_then_call() -> object:
        work.run()
        return benchmark_function()

    work_alone: Callable[[], object] = work.run
    sweeps = _L2_FLUSH_SWEEP.get()
    pool, stream = torch.cuda.graph_pool_handle(), _capture_stream()

    def batch(fn: Callable[[], object], calls: int) -> Callable[[], None]:
        if not sweeps:
            return _make_batched_cudagraph_replay(
                fn, clear_cache, calls, pool=pool, stream=stream
            )
        one: Callable[[], None] = _no_cache_clear
        if not (work.empty and fn is work_alone):
            one = _make_batched_cudagraph_replay(
                fn, _no_cache_clear, 1, pool=pool, stream=stream
            )

        def flushed_replays() -> None:
            for _ in range(calls):
                clear_cache()
                one()

        return flushed_replays

    if fixed_repetitions is not None:
        calls = max(
            count
            for count in range(1, min(fixed_repetitions, _SEQUENCE_BATCH_MAX_CALLS) + 1)
            if fixed_repetitions % count == 0
        )
        call_us = math.nan
        with_call = batch(work_then_call, calls)
        with_call()
    else:

        def probed_us(replay: Callable[[], None]) -> float:
            estimate = _single_replay_estimate_us(
                replay, _no_cache_clear, di, samples=2
            )
            return estimate / _SEQUENCE_PROBE_CALLS

        with_call = batch(work_then_call, _SEQUENCE_PROBE_CALLS)
        call_us = probed_us(with_call)
        finest = _sequence_batch_min_calls()
        calls = max(_SEQUENCE_BATCH_MAX_CALLS, finest)
        if math.isfinite(call_us) and call_us > 0:
            fit = rep * 1000.0 / (2.0 * _SEQUENCE_WINDOW_PAIRS * call_us)
            calls = max(1, min(calls, int(fit)))
        if calls < finest:
            # Too long a sequence for three pairs at the trace clock's
            # step: what the call adds says how many calls its reading
            # needs (``_sequence_batch_min_calls``).
            alone = batch(work_alone, _SEQUENCE_PROBE_CALLS)
            added_us = call_us - probed_us(alone)
            needed = _sequence_batch_min_calls(added_us)
            if (
                probe_long_kernel
                and call_us / 1000.0 >= max(warmup, rep)
                and needed <= _SEQUENCE_PROBE_CALLS
            ):
                # One [flush, work, call] outlasts both windows, and the
                # first batches read the call as finely as it needs.
                di.synchronize()
                return (
                    _SEQUENCE_PROBE_CALLS,
                    call_us,
                    with_call,
                    alone,
                    added_us / 1000.0,
                )
            calls = max(calls, needed)
        if calls != _SEQUENCE_PROBE_CALLS:
            with_call = batch(work_then_call, calls)
            with_call()
    alone = batch(work_alone, calls)
    alone()
    di.synchronize()
    return calls, call_us, with_call, alone, None


def _sequence_batch_samples(
    batches: tuple[int, float, Callable[[], None], Callable[[], None], float | None],
    di: Any,  # noqa: ANN401
    *,
    warmup: float,
    rep: float,
    fixed_repetitions: int | None,
) -> list[float]:
    """What a call adds to the time of its sequence's replay, in
    milliseconds per call: one sample per pair of replays of ``batches``
    (``_sequence_batches``), the batch with the call and then the batch of
    the work alone, each between two CUDA events; a sample is the
    difference over the batch's calls. The two replays of a pair run one
    behind the other, so a drift of the device's clock enters both.

    The pairs are counted as ``do_bench`` counts calls: those that fit
    ``rep`` milliseconds (one at least) behind those that fit ``warmup``,
    which are replayed and not read; ``fixed_repetitions`` calls are that
    many calls in whole pairs of batches sized for them
    (``_sequence_batches``), with no warm-up. A call that its first
    batches already read (``probed``: one that outlasts both windows, under
    the long-kernel probe) is that one sample."""
    calls, call_us, with_call, alone, probed = batches
    if probed is not None:
        return [probed]
    pair_ms = 2.0 * calls * call_us / 1000.0
    if fixed_repetitions is not None:
        n_warmup, n_repeat = 0, max(1, fixed_repetitions // calls)
    elif math.isfinite(pair_ms) and pair_ms > 0:
        n_warmup, n_repeat = math.ceil(warmup / pair_ms), max(1, int(rep / pair_ms))
    else:
        n_warmup, n_repeat = 1, 1
    pairs = []
    for _ in range(n_warmup + n_repeat):
        events = [di.Event(enable_timing=True) for _ in range(4)]
        events[0].record()
        with_call()
        events[1].record()
        events[2].record()
        alone()
        events[3].record()
        pairs.append(events)
    di.synchronize()
    return [
        (began.elapsed_time(ended) - alone_began.elapsed_time(alone_ended)) / calls
        for began, ended, alone_began, alone_ended in pairs[n_warmup:]
    ]


def _do_bench_kernel_durations(
    benchmark_function: Callable[[], object],
    clear_cache: Callable[[], None],
    di: Any,  # noqa: ANN401
    *,
    warmup: int,
    rep: int,
    quantiles: list[float] | None,
    return_mode: str,
    fixed_repetitions: int | None,
    process_group_name: str | None = None,
    probe_long_kernel: bool = False,
    grad_to_none: torch.Tensor | None = None,
    unreadable_reads_infinite: bool = True,
    prelude: TimedPrelude | None = None,
) -> float | tuple[float, ...] | None:
    """``kernel`` mode: every call follows an L2 flush, and a sample is the
    device time of the kernels that call launched, read from the CUDA
    activity trace.

    Behind a ``prelude``, ``clear_cache`` is the flush and then the
    prelude's work (``do_bench``): its kernels run before the marker, so a
    sample is still the candidate's kernels alone, and the events before a
    marker are learned for the prelude (``_learn_prelude_flush_trace``).
    Behind a sequence's work (``KernelSequenceWork``) ``clear_cache`` is the
    flush alone, the work runs after the marker (``_learn_sequence_work_trace``
    learns how many events it issues), each traced session closes with runs
    of the work alone, and a sample runs from where the work's last kernel
    alone ends to the end of the candidate's last kernel. Where the
    sequence runs from a CUDA graph (``KernelSequenceWork.replayed``), the
    window is not traced: it reads, between CUDA events, what the call adds
    to the time of a graph of flushed replays of the work
    (``_sequence_batches``, ``_sequence_batch_samples``;
    ``KernelSequenceWork`` says why); a call that cannot be captured behind
    work that replays reads as a trace that cannot be read (below), and a
    fault of the device during a capture (an allocation that failed, an
    error that leaves the context unusable) propagates as itself.

    The per-call flush regime timed by CUDA events reads the flush plus the
    call minus the flush alone. Once the flush's dirty lines and the call's
    streamed operands saturate DRAM, that difference is the bandwidth's, not
    the kernel's: on B200, a 2x1-cluster GEMM that runs 2.5% shorter than a
    2x2-cluster one (16.05 vs 16.47 us, 8192x1024x1024 bf16) reads 23.52 us
    against 23.52 us that way, and one flushed call between two events reads
    20.45 us against 20.45 us (event times are quantized to 1.953 us). The
    trace's kernel durations keep the kernel's own time.

    The warmup runs inside the profiling session, so no idle gap separates
    it from the timed calls: the calls that start within ``warmup`` ms of the
    first call's first kernel are traced but not timed (dropped by their
    timestamps), and the window times the next ``n_repeat``.

    ``None`` asks the caller to time per-call flushed with CUDA events
    instead: the build collects no CUDA activity, a profiler is running (a
    second session would cancel its trace), the ranks of a process group time
    in lockstep, or the flush's trace footprint could not be learned (another
    tool holds the activity API; then for every later window of the process
    alike). A trace that does not split into the flushed calls, holds no
    settled call, holds a call that ended inside its work's tail
    (``_TraceCallUnreadable``), or reads zero or less behind a sequence's work
    (its settled samples' median, or the statistic it is read by, is zero or
    less), reads infinite (the candidate's window cannot win); without
    ``unreadable_reads_infinite`` it raises
    ``KernelTraceUnreadable`` (a window of a search that reads its candidates
    from the trace: no reading, rather than one on another scale or one that
    drops a member re-timed)."""
    from triton.testing import _summarize_statistics

    if not _kernel_timer_preconditions(process_group_name):
        return None
    work = prelude if isinstance(prelude, KernelSequenceWork) else None
    per_flush = (
        _learn_flush_trace(clear_cache, di)
        if prelude is None or work is not None
        else _learn_prelude_flush_trace(clear_cache, di, prelude)
    )
    if per_flush == 0:
        return None
    work_events = 0
    if work is not None:
        learned = _learn_sequence_work_trace(clear_cache, di, work)
        if learned is None:
            return None
        work_events = learned

    def summarized(samples: list[float]) -> float | tuple[float, ...]:
        return cast(
            "float | tuple[float, ...]",
            _summarize_statistics(samples, quantiles, return_mode),
        )

    def unreadable(reason: str) -> float | tuple[float, ...]:
        # CUDA events would put this window on another scale than its rivals'.
        if not unreadable_reads_infinite:
            raise KernelTraceUnreadable(f"kernel timer {reason}")
        # A finalist's window reads infinite, so it cannot win.
        _log.warning("kernel timer %s; the window reads inf", reason)
        reading = summarized([math.inf])
        if quantiles is None:
            return reading
        # Triton's interpolated quantile of the lone inf sample is
        # (1 - 0) * inf + 0 * inf, nan: each quantile reads inf, in the shape
        # (and after the range check) of ``_summarize_statistics``.
        if isinstance(reading, (list, tuple)):
            return cast("float | tuple[float, ...]", [math.inf] * len(reading))
        return math.inf

    def unsplit(events: list[_TraceEvent], calls: int) -> float | tuple[float, ...]:
        return unreadable(
            f"could not split {len(events)} trace events into {calls} flushed calls"
        )

    def reading(readings: list[float]) -> float | tuple[float, ...]:
        # Behind a sequence's work a call may read zero or less
        # (``_kernel_trace_samples``; between events, where the work alone
        # read longer than the work and the call). A window whose samples'
        # median is zero or less adds nothing beyond the work's spread that
        # the timer can tell, and neither does one read by a statistic that
        # comes out zero or less (a mean, a minimum or a low quantile over a
        # lopsided spread): such a reading would rank as the fastest. A
        # window read as all its samples keeps them, signs included.
        summary = summarized(readings)
        if work is None:
            return summary
        if quantiles is None and return_mode == "all":
            statistic: Sequence[float] = ()
        elif isinstance(summary, (list, tuple)):
            statistic = summary
        else:
            statistic = (summary,)
        if statistics.median(readings) <= 0 or any(value <= 0 for value in statistic):
            below = sum(1 for ms in readings if ms <= 0)
            return unreadable(
                f"read zero or less behind its work ({below} of {len(readings)} calls)"
            )
        return summary

    if work is not None and work.replayed:
        # The window of a sequence that runs from a CUDA graph: replays of
        # the work and the call between events, no trace
        # (``KernelSequenceWork``).
        try:
            batches = _sequence_batches(
                benchmark_function,
                clear_cache,
                di,
                work,
                rep,
                fixed_repetitions,
                warmup=warmup,
                probe_long_kernel=probe_long_kernel,
            )
        except Exception as error:
            # A fault of the device is no verdict on the capture.
            if _device_fault(error):
                raise
            # Its rivals replay from graphs: launched from the host, this
            # call would read on another scale than theirs.
            return unreadable(
                "could not capture the call behind its sequence's work in "
                f"a CUDA graph ({type(error).__name__}: {error})"
            )
        return reading(
            _sequence_batch_samples(
                batches,
                di,
                warmup=warmup,
                rep=rep,
                fixed_repetitions=fixed_repetitions,
            )
        )

    # Behind a sequence's work, each traced session closes with runs of the
    # work alone, which give its last kernel's duration alone in the regime
    # of the session's settled calls.
    alone_runs = _SEQUENCE_WORK_ALONE_RUNS if work is not None and work_events else 0
    _trace_marker()  # built for this device outside any trace

    def work_alone() -> None:
        for _ in range(alone_runs):
            clear_cache()
            _trace_marker()
            work.run()  # pyrefly: ignore [missing-attribute]

    def flushed_call() -> None:
        if grad_to_none is not None:
            # a backward benchmark measures every call from the same state
            for tensor in grad_to_none:
                tensor.grad = None
        clear_cache()
        _trace_marker()
        if work is not None:
            work.run()
        benchmark_function()

    if fixed_repetitions is None:
        # Flushed calls size the windows with the flush, which every warmup
        # and timed iteration runs too; a first call longer than both
        # windows is its own sample (``do_bench``'s long-kernel probe), so
        # it is traced where the probe applies.
        start, end = di.Event(enable_timing=True), di.Event(enable_timing=True)

        def calls(count: int) -> None:
            start.record()
            for _ in range(count):
                flushed_call()
            end.record()
            di.synchronize()

        def probe() -> None:
            calls(1)
            work_alone()

        first_events = _cuda_kernel_events(probe) if probe_long_kernel else None
        if first_events is not None and start.elapsed_time(end) >= max(warmup, rep):
            try:
                first_samples = _kernel_trace_samples(
                    first_events, 1, per_flush, work_events, alone_runs
                )
            except _TraceCallUnreadable as error:
                return unreadable(str(error))
            if first_samples is None:
                return unsplit(first_events, 1)
            return reading([ms for _start, ms in first_samples])
        # one call after a profiling session reads up to 3x long
        calls(_KERNEL_TIMER_ESTIMATE_CALLS)
        estimate_ms = float(start.elapsed_time(end)) / _KERNEL_TIMER_ESTIMATE_CALLS
        settle_ms = float(warmup)
        n_warmup = math.ceil(settle_ms / estimate_ms)
        n_repeat = min(_KERNEL_TIMER_MAX_CALLS, max(1, int(rep / estimate_ms)))
    else:
        settle_ms, n_warmup, n_repeat = 0.0, 0, fixed_repetitions

    # An estimate that ran long leaves too few settled calls: a second
    # session is sized by the traced call period.  A stall inside the first
    # session can stretch that period until the second session ends inside
    # the warmup too; only where neither session settled a call, a third one
    # is sized by the second's period, so a window that reads today keeps
    # its calls and its reading.
    samples: list[float] = []
    first_settled: list[float] = []
    retried = False
    retryable_flush = (
        work is None
        and grad_to_none is None
        and per_flush == 1 + int(l2_flush_sweep_enabled()) + int(prelude is not None)
    )
    for session in range(3):
        if session == 2 and (samples or first_settled):
            break
        traced_calls = n_warmup + n_repeat

        def timed(count: int = traced_calls) -> None:
            for _ in range(count):
                flushed_call()
            work_alone()
            di.synchronize()

        events = _cuda_kernel_events(timed)
        # A cold graph has a fixed set of launches. With one loss, at
        # least one of the pin releases still precedes its marker.
        cold_graph = (
            retryable_flush
            and prelude is not None
            and traced_calls >= 2
            and _is_graph_replay(benchmark_function)
            and any(
                before.name == _TRACE_SWEEP and after.name == _TRACE_MARKER
                for before, after in itertools.pairwise(events)
            )
        )
        if cold_graph and len(events) % traced_calls == 0:
            # Even a truncated replay can still split at every marker.
            width = len(events) // traced_calls
            names = [event.name for event in events]
            if width < per_flush + 2 or not _matches_repeated_trace(
                names, names[:width], per_flush, short=False
            ):
                return unsplit(events, traced_calls)
        elif cold_graph or (
            # Ordinary calls may differ. Only retry an adaptive window
            # one event below the minimum of one kernel per call.
            retryable_flush
            and fixed_repetitions is None
            and len(events) + 1 == traced_calls * (per_flush + 2)
        ):
            width = (len(events) + 1) // traced_calls
            if retried or width < per_flush + 2:
                return unsplit(events, traced_calls)
            retried = True
            retry = _retry_short_trace(
                timed,
                events,
                repeats=traced_calls,
                per_flush=per_flush,
                width=width,
                process_group_name=process_group_name,
            )
            if retry is None:
                return unsplit(events, traced_calls)
            events = retry
        try:
            traced = _kernel_trace_samples(
                events, traced_calls, per_flush, work_events, alone_runs
            )
        except _TraceCallUnreadable as error:
            return unreadable(str(error))
        if traced is None:
            return unsplit(events, traced_calls)
        # integer nanoseconds: a float sum would round the epoch clock
        settled = traced[0][0] + round(settle_ms * 1e6)
        samples = [ms for began, ms in traced if began >= settled][:n_repeat]
        if len(samples) * 2 >= n_repeat:
            return reading(samples)
        if session == 0:
            first_settled = samples
        period_ms = max(
            (traced[-1][0] - traced[0][0]) / 1e6 / max(1, traced_calls - 1), 1e-6
        )
        # a quarter over the traced period: the next session's calls may run
        # a little faster than this one's
        n_warmup = math.ceil(1.25 * settle_ms / period_ms) + 1
        n_repeat = min(_KERNEL_TIMER_MAX_CALLS, max(1, int(rep / period_ms)))
    # The last session's settled calls; where the second settled none after
    # a stall stretched its period, the first session's settled calls are
    # still readings of the same window.
    readings = samples or first_settled
    if readings:
        return reading(readings)
    return unreadable("traced no settled call")


class KernelTraceUnreadable(RuntimeError):
    """A window that a search asked to be timed from the CUDA activity trace
    gave no reading: its trace did not split into the window's calls, held
    no settled call, held a call that ended inside its work's tail
    (``_TraceCallUnreadable``) or read zero or less behind a sequence's work,
    or the benchmark worker cannot trace any more
    (``BenchmarkJob``). The window is not timed with CUDA events instead, whose
    readings sit 4-5 us above the trace's on a B200: the search that asked
    compares the reading with trace readings. The benchmark worker's job
    fails with this error: a new candidate has no reading, as one whose job
    failed in the worker (``LocalBenchmarkProvider._benchmark_function_subprocess``),
    and a member that was re-timed keeps the reading it had
    (``LocalBenchmarkProvider.benchmark_isolated``)."""


# The step of the kernel timestamps in the CUDA activity trace, in
# microseconds: the kernel spans ``_do_bench_kernel_durations`` reads are
# multiples of 32 ns on the B200s measured (give or take the nanosecond the
# conversion rounds), so a window's median sits on that grid or half-way
# between two steps. A search that reads its candidates from the trace
# counts steps of about a tick as ties
# (``pattern_search.trace_tie_tolerance``).
KERNEL_TRACE_TICK_US = 0.032

# The programs of the L2 sweep read this many int32 elements each
# (``_release_l2_pins``), and their sums land in a per-device sink.
_L2_SWEEP_WIDTH = 4096
_l2_sweep_sinks: dict[tuple[int, int], torch.Tensor] = {}


@functools.cache
def _l2_sweep_kernel() -> Any:  # noqa: ANN401
    """A Triton kernel that reads a buffer with ``evict_last`` loads
    (compiled once, launched per sweep)."""
    import triton
    import triton.language as tl

    @triton.jit
    def helion_l2_sweep_evict_last(buffer, sink, WIDTH: tl.constexpr) -> None:  # noqa: ANN001
        program = tl.program_id(0)
        values = tl.load(
            buffer + program * WIDTH + tl.arange(0, WIDTH),
            eviction_policy="evict_last",
        )
        tl.store(sink + program, tl.sum(values, axis=0))

    assert helion_l2_sweep_evict_last.__name__ == _TRACE_SWEEP
    return helion_l2_sweep_evict_last


def release_l2_pins() -> None:
    """``_release_l2_pins`` on the current device's flush buffer: a timer
    without a flush per call starts its window with it
    (``benchmark_prelude.time_sequence_cycles``)."""
    from triton import runtime

    _release_l2_pins(
        runtime.driver.active.get_empty_cache_for_benchmark()  # type: ignore[attr-defined]
    )


def _release_l2_pins(cache: torch.Tensor) -> None:
    """Displace the L2 lines that earlier work on ``cache``'s device loaded
    with an evict-last hint.

    Such lines stay in L2 through the 256 MB flushes (the flush's lines are
    ordinary ones) for as long as something keeps reading them. The
    benchmark worker times every search candidate on one cached copy of the
    kernel's arguments, so once a candidate with an evict-last load policy
    has run, the candidates after it read those arguments warm, whatever
    they would read on cold ones -- the regime the final selection times
    them in. On a B200, three configs of a
    13 us LayerNorm that read 11.9, 13.3 and 13.7 us on untouched arguments
    read 10.4, 10.9 and 11.1 us in every window after one such candidate
    ran on them, and 11.9, 13.3 and 13.8 us again after this release.

    Reading a buffer of the flush's size (twice the L2) with evict-last
    loads displaces every such line with the buffer's own. (A second sweep
    with evict-first loads, meant to unpin the buffer's lines, changed no
    reading of a pinning or a plain config, on shared or on private
    arguments; an evict-first sweep alone displaces nothing.) A candidate's
    own evict-last loads still take effect inside its window, as they do in
    the final selection's. The buffer's own lines stay in L2 for as long as
    something touches them: ahead of a window the sweep therefore reads a
    buffer that the window's flushes do not write
    (``_release_window_l2_pins``).

    Behind a prelude (``do_bench``) every window of the search runs on the
    prelude's tensors, the final selection's too: its finalists get no
    private copies, so each of their windows starts with this release, on
    either timer. So does every window of a final selection that flushes
    before every timed call (``do_bench``'s ``release_l2_pins``): its
    finalists share one argument set, because a kernel's time depends on
    where its operands sit
    (``PopulationBasedSearch._final_selection_shares_arguments``).
    """
    assert cache.dtype == torch.int32 and cache.dim() == 1
    programs = cache.numel() // _L2_SWEEP_WIDTH
    key = (cache.device.index, programs)
    sink = _l2_sweep_sinks.get(key)
    if sink is None:
        sink = _l2_sweep_sinks[key] = torch.empty(
            programs, dtype=torch.int32, device=cache.device
        )
    _l2_sweep_kernel()[(programs,)](cache, sink, WIDTH=_L2_SWEEP_WIDTH)


# The buffers ``_release_window_l2_pins`` reads, by the ``id`` of the flush
# buffer each one stands beside, for as long as that flush buffer lives.
_window_release_buffers: dict[int, torch.Tensor] = {}


def _window_release_buffer(flush_buffer: torch.Tensor) -> torch.Tensor:
    """A buffer of ``flush_buffer``'s size on its device that the window's
    flushes do not write (``_release_window_l2_pins``).

    The sweep reads the buffer's lines and keeps no value of them, so the
    buffer is not filled. It lives as long as the flush buffer it stands
    beside, the one window of a ``do_bench`` call: through the window
    nothing else is put where its swept lines are, and behind the window it
    goes back to the allocator with the flush's buffer, so a process holds
    neither once its search is over. Where the device has no room for it
    beside the flush's buffer the sweep reads that one, as it did before it
    had a buffer of its own: the window then runs in an L2 that is partly
    taken, and runs."""
    key = id(flush_buffer)
    buffer = _window_release_buffers.get(key)
    if buffer is None:
        try:
            buffer = torch.empty_like(flush_buffer)
        except torch.OutOfMemoryError:
            return flush_buffer
        _window_release_buffers[key] = buffer
        weakref.finalize(flush_buffer, _window_release_buffers.pop, key, None)
    return buffer


def _release_window_l2_pins(flush_buffer: torch.Tensor) -> None:
    """``_release_l2_pins`` ahead of a window whose flushes write
    ``flush_buffer``: the sweep reads a buffer of its own
    (``_window_release_buffer``), not the flush's.

    The sweep leaves its buffer's lines in L2 with the evict-last hint. Where
    that buffer is the one the window's flushes write, every flush touches
    those lines again and they stay: the window's calls run in an L2 that is
    partly taken. On a GB300, in one process, per call flushed from the
    trace: cuBLAS's GEMM with a bias and ReLU epilogue on bf16 1024 x 1024 x
    1024, and two configs of the same Helion kernel, one that loads its
    operands plainly and one that loads them with evict-first hints (us):

        ============================================  ======  =====  ===========
        before the round of windows                   cuBLAS  plain  evict-first
        ============================================  ======  =====  ===========
        nothing, in a process that never swept        5.22    5.15   5.18
        one sweep of the buffer the flushes write     5.50    5.34   5.25
        nothing more: two rounds of windows later     5.41    5.28   5.18
        one sweep of another buffer                   5.25    5.15   5.22
        ============================================  ======  =====  ===========

    The first sixteen calls behind either sweep read as the windows after
    it, and a plain or an evict-first read of the flushes' buffer changed
    nothing. That state is not a caller's, whose process never sweeps, and
    it reorders configs: a search whose every candidate window began with
    a sweep of the flushes' buffer ranked the evict-first config of the
    table ahead of the plain one. Lines of a buffer that nothing touches
    again go with the first flushes of the window, and the sweep displaces
    a candidate's pinned operand lines as before (every call reads them,
    which is what keeps them)."""
    _release_l2_pins(_window_release_buffer(flush_buffer))


def _traced_candidate_window(
    fn: Callable[[], object],
    clear_cache: Callable[[], None],
    di: Any,  # noqa: ANN401
    *,
    flush_buffer: torch.Tensor,
    warmup: int,
    rep: int,
    quantiles: list[float] | None,
    return_mode: str,
    fixed_repetitions: int | None,
    process_group_name: str | None,
    probe_long_kernel: bool = False,
    prelude: TimedPrelude | None = None,
) -> float | tuple[float, ...] | None:
    """A search candidate's per-call flushed time from the CUDA activity
    trace (``do_bench``'s ``trace_kernel_durations``), ``None`` when
    ``do_bench`` should time the window with CUDA events as it does without.
    The window's one estimate is the trace timer's: with
    ``probe_long_kernel`` a first launch longer than the windows is its own
    sample, read from the trace as every other. With ``fixed_repetitions``
    (the retry of a seed that ran into the benchmark timeout) exactly that
    many calls are traced, without an estimate or a warmup. For the cold
    timer's graph replays behind a pin release, a session one activity
    short may be discarded and collected once more.

    An event pair around one flushed launch reads the kernel's device time
    plus the launch latency (about 4.6 us on B200) in the event clock's
    steps (about 2 us there: a window's median sits on a step, or half-way
    between two): configs of a 13 us LayerNorm whose trace durations spread
    over 12.8-14.0 us all read 16.4 us, so a search that ranks by it cannot
    see a difference under about 14% of such a kernel.
    The window is traced instead (``_do_bench_kernel_durations``, the regime
    and the timer of a ``kernel`` final selection), on arguments no earlier
    candidate left resident in L2 (``_release_window_l2_pins``, as the
    windows of a per-call flushed final selection start;
    a selection in a warm regime gives each finalist private copies for
    that). A process that cannot trace keeps the event timer on the
    arguments as they are, for this and every later window alike. A window
    whose trace cannot be read (it does not split into its calls, or holds
    no settled call) raises ``KernelTraceUnreadable``: an event reading of it
    would land among the search's trace readings.
    """
    if not _kernel_timer_preconditions(process_group_name):
        return None
    if isinstance(prelude, KernelSequenceWork):
        # (``clear_cache`` is the flush alone: the work runs after the marker)
        if _learn_sequence_work_trace(clear_cache, di, prelude) is None:
            return None
    elif (
        _learn_flush_trace(clear_cache, di)
        if prelude is None
        else _learn_prelude_flush_trace(clear_cache, di, prelude)
    ) == 0:
        return None
    if prelude is None:
        # (behind a prelude ``do_bench`` has released them, for every timer)
        _release_window_l2_pins(flush_buffer)
    return _do_bench_kernel_durations(
        fn,
        clear_cache,
        di,
        warmup=warmup,
        rep=rep,
        quantiles=quantiles,
        return_mode=return_mode,
        fixed_repetitions=fixed_repetitions,
        process_group_name=process_group_name,
        probe_long_kernel=probe_long_kernel,
        unreadable_reads_infinite=False,
        prelude=prelude,
    )


# This function is copied from triton._testing.do_bench with modification
# to make sure different ranks run the benchmark for the same number
# of times.
def do_bench(
    fn: Callable[[], Any],
    warmup: int = 25,
    rep: int = 100,
    grad_to_none: torch.Tensor | None = None,
    quantiles: list[float] | None = None,
    return_mode: str = "mean",
    process_group_name: str | None = None,
    *,
    default_cudagraph: bool = False,
    fixed_repetitions: int | None = None,
    probe_long_kernel: bool = False,
    pre_warmed: bool = False,
    l2_flush_mode: str | None = None,
    trace_kernel_durations: bool = False,
    prelude: TimedPrelude | None = None,
    replay_batch_us: float | None = None,
    replay_batch_only: bool = False,
    release_l2_pins: bool = False,
) -> float | tuple[float, ...]:
    """
    Benchmark the runtime of the provided function. By default, return the median runtime of :code:`fn` along with
    the 20-th and 80-th performance percentile.

    :param fn: Function to benchmark
    :type fn: Callable
    :param warmup: Warmup time (in ms)
    :type warmup: int
    :param rep: Repetition time (in ms)
    :type rep: int
    :param grad_to_none: Reset the gradient of the provided tensor to None
    :type grad_to_none: torch.tensor, optional
    :param quantiles: Performance percentile to return in addition to the median.
    :type quantiles: list[float], optional
    :param return_mode: The statistical measure to return. Options are "min", "max", "mean", "median", or "all". Default is "mean".
    :type return_mode: str
    :param fixed_repetitions: Skip adaptive estimation and time exactly this many
        calls after the initial setup call. For the cold timer's explicit CUDA
        graph replays behind a pin release, a trace missing one activity can
        require a second batch of replays to collect these samples. (Behind the
        work of a sequence that runs from a CUDA graph,
        ``KernelSequenceWork.replayed``, the setup is the capture of the
        window's two batches and one replay of each: ``_sequence_batches``.)
    :param probe_long_kernel: Estimate from a single call first and reuse that
        probe as the timing sample when it already exceeds both timing windows;
        CuTe flash enables it for multi-second attention candidates. (Behind
        the work of a sequence that runs from a CUDA graph the probe is the
        window's two first batches: ``_sequence_batches``.) Between
        events, a probe during which the caching allocator of any rank took
        memory from the device is launched again first, and that launch is
        the probe (``_settled_estimate_batch``); the ``kernel`` and trace
        windows read their probe's kernels from the trace and keep it.
    :param pre_warmed: Skip the setup launch when the caller has already run
        and synchronized this exact benchmark callable.
    :param l2_flush_mode: L2 regime of the timed calls (``call``, ``off``,
        ``replay`` or ``kernel``, see ``_l2_flush_mode`` and
        ``_do_bench_kernel_durations``); ``None`` reads
        ``HELION_AUTOTUNE_L2_FLUSH``. Inside an ``l2_flush_sweep`` block that
        sweeps, every flush is followed by the sweep.
    :param trace_kernel_durations: Time the window of the per-call flushed
        regime from the CUDA activity trace, after releasing the L2 lines
        earlier work pinned (see ``_traced_candidate_window``; a search that
        settled on the trace timer asks for it for every candidate, with or
        without ``fixed_repetitions``). Other regimes, backward benchmarks,
        graph replays (but the replay of a call that launches several
        kernels, which this window and the ``kernel`` timer read on its
        rivals' scale, ``_replays_for_launches``) and processes that cannot
        trace are timed as without it; a traced window whose trace cannot be
        read raises ``KernelTraceUnreadable``.
    :param prelude: Work that precedes every timed call (``TimedPrelude``,
        from ``benchmark_prelude``: the kernels that run before ``fn`` in a
        sequence); ``fn`` reads the arguments the work leaves it, and the
        caller has run both once. The work joins the flush: wherever a
        timer flushes L2 before a call, it flushes and then runs the work,
        so the reading leaves the work out exactly as it leaves the flush
        out. A traced window holds [flush, work, marker, call] per call
        and reads the kernels after the marker; behind a sequence's work
        (``KernelSequenceWork``) it holds [flush, marker, work, call] and
        reads what the call adds to the sequence's span, the launch gap
        after the work and any delay of the work included
        (``KernelSequenceWork`` says from where). A sample between two events
        starts after both, or when the host records the start event if the
        device has finished the work by then: the flush covers about 50 us
        of host time on a B200, and work that takes the host longer to
        queue than the device to run leaves the device idle at the event,
        so the sample also holds the host's time to launch the call (a
        16 MB add read 8.2 us behind work the device was still running and
        15.6 us behind sixteen small launches; the trace, reading the call's
        own kernels, read 4.4 us behind both). The trace reading behind a
        sequence's work, which runs past the work's end, holds that host
        time too. Not so the window of a sequence that runs from a CUDA
        graph (``KernelSequenceWork.replayed``), which the ``kernel``
        regime and a search's traced windows read from replays of graphs
        of the work and the call, between events: the gap is the device's
        (``_sequence_batches``). The
        offset is the launch's: no config moves it, and it differs from
        call to call. A spin on the device after the work removes it but lets the
        memory system settle, which a kernel that streams cold operands
        then reads (98 us by events against 110 us in the trace for one
        over 370 MB): the timer does not spin, and a search behind a prelude
        reads its candidates from the trace where its backend's searches
        can (``PopulationBasedSearch._settle_candidate_timer``). A first
        launch longer than the windows
        (``probe_long_kernel``) is a sample from the trace; between events it
        holds the work, so it only sizes the window to one flushed call,
        timed like every other. Before the window the L2 lines that earlier
        windows pinned are displaced (``_release_l2_pins``): the windows of
        a search behind a prelude share the prelude's tensors. Only the
        regimes that flush before every call (``call``, ``kernel``) have a
        place for a prelude; the others raise, and so do a backward
        benchmark and a CUDA graph replay (``HELION_BENCHMARK_CUDAGRAPH``),
        which would run ``fn`` on the arguments of its capture; a call that
        launches several kernels (``_launches_several_kernels``), which the
        trace and ``kernel`` windows read as a replay when it is timed alone,
        runs eagerly behind a prelude (but behind the work of a sequence
        that runs from a CUDA graph, ``KernelSequenceWork.replayed``, where
        those windows capture every call together with the work). None
        (the default) is a call timed alone: nothing here runs.
    :param replay_batch_us: Kernel time that one timed replay of a batched
        CUDA graph holds at least, where the call is timed through graph
        replays. ``None`` batches only a call near the graph launch floor
        (``_BATCHED_REPLAY_BELOW_US``), into as few calls as lift it above
        that floor: two calls of a 35 us kernel, read in steps of 6%. A
        search that ranks configs of one short kernel by graph replays in
        this process (``PopulationBasedSearch._settle_candidate_timer``)
        asks for ``SEARCH_REPLAY_BATCH_US``, whose samples read in steps
        under half a percent of a kernel of 16 us or more
        (``replay_batch_tick``); a shorter kernel fills the 64 launches of
        a batch without reaching that kernel time, and a 3 us one reads in
        steps of 2%.
    :param replay_batch_only: With ``replay_batch_us``, read the call from
        such a batch or not at all: ``inf`` where its launch is not
        captured as a graph (``_maybe_cudagraph_replay``) or the batch
        cannot be captured (``BatchedReplayUnavailable``). For a caller
        that compares the reading with others taken from such batches (a
        search's re-timings and final-selection windows, as
        ``interleaved_bench`` does with ``replay_batch_us``). Without it
        the call is then read with CUDA events, with its launch's time on
        the host, or from single flushed replays, each with its graph
        launch: both above what a batch reads, never below. So is the one
        flushed replay of a first launch longer than the windows
        (``probe_long_kernel``), which is the reading without this argument
        and only sizes the window with it: it holds its flush and its graph
        launch (on a GB300, whose flush takes about 0.04 ms, under a
        thousandth of such a launch). In the resident regime a captured
        probe that exceeds the timing window and the batch target is its
        own sample.
    :param release_l2_pins: Displace, before the window, the L2 lines that
        earlier windows loaded or stored with an evict-last hint
        (``_release_window_l2_pins``): the window runs on arguments it
        shares with the windows of other candidates, as the finalists of a
        final selection that flushes before every timed call do
        (``PopulationBasedSearch._final_selection_shares_arguments``).
        Only in the regimes that flush before every call
        (``PER_CALL_FLUSHED_REGIMES``); behind a prelude, and in a search's
        traced candidate window, the lines are released whatever this says.
    """
    from triton import runtime
    from triton.testing import _summarize_statistics

    assert return_mode in ["min", "max", "mean", "median", "all"]

    di = runtime.driver.active.get_device_interface()  # pyrefly: ignore

    if not pre_warmed:
        fn()
    di.synchronize()
    if fixed_repetitions is not None and fixed_repetitions < 1:
        raise ValueError("fixed_repetitions must be at least 1")
    flush_mode = _resolve_l2_flush_mode(l2_flush_mode)
    # Backward benchmarks mutate grad fields between iterations, so keep their
    # existing launch path. A call that launches several kernels is replayed
    # from one CUDA graph only for the windows that read the replay on the
    # scale of its rivals' eager calls: the per-call kernel durations and a
    # search's trace of per-call flushed calls. The event timers below read a
    # replay on another scale (a short one batched, its launch latency
    # subtracted; the ``replay`` regime's burst unflushed), and behind a
    # prelude a replay would run the call on the arguments of its capture, not
    # on the ones the prelude's work has just made: there it runs eagerly.
    benchmark_function = (
        fn
        if grad_to_none is not None
        else _maybe_cudagraph_replay(
            fn,
            default_enabled=default_cudagraph,
            replay_launches=prelude is None
            and (
                flush_mode == "kernel"
                or (trace_kernel_durations and flush_mode == "call")
            ),
            process_group_name=process_group_name,
        )
    )
    launch_replay = benchmark_function is not fn and _replays_for_launches(
        fn, default_cudagraph=default_cudagraph
    )

    clear_cache: Callable[[], None] = _no_cache_clear
    flush_buffer: torch.Tensor | None = None
    if flush_mode != "off":
        flush_buffer = runtime.driver.active.get_empty_cache_for_benchmark()  # pyrefly: ignore
        # (inside an ``l2_flush_sweep`` block every flush is followed by the
        # sweep, before the prelude's work)
        clear_cache = _with_sweep(
            functools.partial(
                runtime.driver.active.clear_cache,  # pyrefly: ignore
                flush_buffer,
            ),
            flush_buffer,
        )
    # The trace timers take a sequence's work apart from the flush: it runs
    # after their marker (``KernelSequenceWork``).
    trace_clear_cache = clear_cache
    # Whether the caller's ``release_l2_pins`` has displaced the pinned lines
    # ahead of this window: a window of batched replays then does not
    # displace them a second time.
    window_released = False
    if prelude is not None:
        check_prelude_regime(flush_mode)
        if grad_to_none is not None:
            raise ValueError(
                "a prelude precedes the timed call of a forward benchmark, not "
                "of a backward one (grad_to_none)"
            )
        if benchmark_function is not fn:
            raise ValueError(
                "a prelude cannot be timed through CUDA graph replays "
                f"({_BENCHMARK_CUDAGRAPH_ENV}): a replay runs the call on the "
                "arguments of its capture, not on the ones the prelude's work "
                "has just made"
            )
        assert flush_buffer is not None
        # The windows of a search behind a prelude all run on the prelude's
        # tensors (no private copies, ``_release_l2_pins``).
        _release_window_l2_pins(flush_buffer)
        clear_cache = functools.partial(_flush_then_prelude, clear_cache, prelude)
        if not isinstance(prelude, KernelSequenceWork):
            trace_clear_cache = clear_cache
    elif release_l2_pins and flush_mode in PER_CALL_FLUSHED_REGIMES:
        # The window's arguments are other candidates' too: what their
        # windows pinned must not read warm here.
        assert flush_buffer is not None
        _release_window_l2_pins(flush_buffer)
        window_released = True
    calls = 1
    flush_replay: Callable[[], None] | None = None
    if benchmark_function is not fn:
        # The first L2 flush and the first replay of a fresh graph pay their
        # one-time costs; keep those out of the estimate that sizes the
        # repetitions and the batch.
        clear_cache()
        benchmark_function()
        di.synchronize()
    if flush_mode == "kernel":
        kernel_timing = _do_bench_kernel_durations(
            benchmark_function,
            trace_clear_cache,
            di,
            warmup=warmup,
            rep=rep,
            quantiles=quantiles,
            return_mode=return_mode,
            fixed_repetitions=fixed_repetitions,
            process_group_name=process_group_name,
            probe_long_kernel=probe_long_kernel,
            grad_to_none=grad_to_none,
            prelude=prelude,
        )
        if kernel_timing is not None:
            return kernel_timing
        flush_mode = "call"

    # A search that reads its candidates from the trace (see
    # ``_traced_candidate_window``): the window is sized and timed there,
    # the long-kernel probe included where the caller asked for it, so a
    # launch longer than the windows is a trace reading too and no event
    # estimate runs first. Fixed repetitions are traced as well (the retry
    # of a timed-out seed is compared with the search's other readings). A
    # backward benchmark and a graph replay (batched below when short) keep
    # their timers, except the replay of a call that launches several
    # kernels, which a search's trace reads like its one-kernel rivals.
    if (
        trace_kernel_durations
        and flush_mode == "call"
        and grad_to_none is None
        and (benchmark_function is fn or launch_replay)
    ):
        assert flush_buffer is not None
        traced = _traced_candidate_window(
            benchmark_function,
            trace_clear_cache,
            di,
            flush_buffer=flush_buffer,
            warmup=warmup,
            rep=rep,
            quantiles=quantiles,
            return_mode=return_mode,
            fixed_repetitions=fixed_repetitions,
            process_group_name=process_group_name,
            probe_long_kernel=probe_long_kernel,
            prelude=prelude,
        )
        if traced is not None:
            return traced
    if launch_replay:
        # Neither window read it: the event timers time the call eagerly, as
        # they time its rivals.
        benchmark_function = fn
    if replay_batch_only and replay_batch_us is not None and benchmark_function is fn:
        # No graph replay of this call: CUDA events would read it with its
        # launch's time on the host, on another scale than the batches.
        return math.inf
    if (
        replay_batch_us is not None
        and benchmark_function is not fn
        and flush_buffer is not None
        and not l2_flush_sweep_enabled()
        and not window_released
    ):
        # A search's window of batched replays runs on the arguments its
        # earlier windows ran on, as a traced one does: the L2 lines those
        # windows pinned are displaced before its estimate and its timed
        # replays (``_release_window_l2_pins``, with a buffer that the
        # batch's flushes do not write; inside a sweeping block every
        # flush has displaced them, and a caller's ``release_l2_pins`` has
        # ahead of the window). Other replay windows
        # (``HELION_BENCHMARK_CUDAGRAPH=1``, a call of several launches)
        # keep L2 as they find it, as before, and so does a pass of
        # ``interleaved_bench``, between its members: there every member
        # reads the lines that any member of the pass pinned.
        _release_window_l2_pins(flush_buffer)

    def flushed_launches_ms(count: int) -> float:
        batch_start = di.Event(enable_timing=True)
        batch_end = di.Event(enable_timing=True)
        batch_start.record()
        for _ in range(count):
            clear_cache()
            benchmark_function()
        batch_end.record()
        di.synchronize()
        return float(batch_start.elapsed_time(batch_end))

    # The launches that size the windows, without the device allocation the
    # first of them can wait for (``_settled_estimate_batch``).
    run_estimate_batch = functools.partial(
        _settled_estimate_batch,
        flushed_launches_ms,
        process_group_name=process_group_name,
    )
    if fixed_repetitions is None and probe_long_kernel:
        estimate_ms, n_warmup, probe_is_sample = _estimate_runtime_and_warmup(
            run_estimate_batch,
            warmup=warmup,
            rep=rep,
            process_group_name=process_group_name,
        )
        # A probe behind a prelude includes its work and only sizes the
        # window. A required per-call-flushed batch still needs its flush
        # subtracted. A long resident probe is already one unflushed replay.
        if (
            probe_is_sample
            and prelude is None
            and (
                not replay_batch_only
                or replay_batch_us is None
                or (flush_mode == "off" and estimate_ms * 1000 >= replay_batch_us)
            )
        ):
            return cast(
                "float | tuple[float, ...]",
                _summarize_statistics([estimate_ms], quantiles, return_mode),
            )
        n_repeat = max(1, int(rep / estimate_ms))
    elif fixed_repetitions is None:
        # Estimate the runtime of the function
        estimate_ms = sync_object(
            run_estimate_batch(5) / 5,
            process_group_name=process_group_name,
        )

        # compute number of warmup and repeat
        n_warmup = max(1, int(warmup / estimate_ms))
        n_repeat = max(1, int(rep / estimate_ms))
    else:
        n_warmup = 0
        n_repeat = fixed_repetitions
        estimate_ms = math.inf
        if benchmark_function is not fn:
            # One flushed replay decides whether the fixed repetitions are
            # batched (the final verification pins the sample count).
            estimate_ms = (
                _single_replay_estimate_us(
                    benchmark_function,
                    clear_cache,
                    di,
                    samples=1,
                )
                / 1000.0
            )

    # A short graph-replayed kernel is timed as a batched graph (see
    # _BATCHED_REPLAY_BELOW_US; sizes agreed across ranks in
    # _build_batched_replays). In the per-call flush regime the flush-only
    # graph is timed every few samples so the subtraction never spans a clock
    # or thermal drift; without a per-call flush there is nothing to subtract.
    if benchmark_function is not fn:
        try:
            calls, (benchmark_function,), flush_replay = _build_batched_replays(
                [fn],
                [benchmark_function],
                clear_cache,
                di,
                mode=flush_mode,
                process_group_name=process_group_name,
                replay_batch_us=replay_batch_us,
                replay_batch_only=replay_batch_only,
            )
        except torch.OutOfMemoryError:
            if replay_batch_only and replay_batch_us is not None:
                return math.inf
            raise
        except BatchedReplayUnavailable:
            if replay_batch_only:
                return math.inf
            # The call is read from single flushed replays, each with its
            # graph launch: above what the batch would read, never below.
            _log.warning(
                "Timing single flushed replays instead (graph launch latency "
                "included: the reading is above those of batched replays)"
            )
        if calls > 1 and fixed_repetitions is None:
            # One sample is one replay of the batch: size the windows from
            # its own time (a flush before it where the regime flushes), not
            # from ``calls`` single flushed replays.
            batch_ms = sync_object(
                _single_replay_estimate_us(
                    benchmark_function,
                    clear_cache if flush_replay is None else _no_cache_clear,
                    di,
                    samples=2,
                )
                / 1000.0,
                process_group_name=process_group_name,
            )
            n_warmup, n_repeat = _batched_repetitions(warmup, rep, batch_ms)
    start_event = [di.Event(enable_timing=True) for i in range(n_repeat)]
    end_event = [di.Event(enable_timing=True) for i in range(n_repeat)]
    flush_events: list[tuple[Any, Any]] = []
    drain_every = _HIP_MAX_QUEUED_CALLS if torch.version.hip else 0
    # Warm-up
    for i in range(n_warmup):
        benchmark_function()
        if drain_every and (i + 1) % drain_every == 0:
            di.synchronize()
    # Benchmark
    for i in range(n_repeat):
        # we don't want `fn` to accumulate gradient values
        # if it contains a backward pass. So we clear the
        # provided gradients
        if grad_to_none is not None:
            for x in grad_to_none:
                x.grad = None
        if flush_replay is None:
            # we clear the L2 cache before each run (a no-op when the
            # L2-resident regime is selected)
            clear_cache()
        elif i % _BATCHED_FLUSH_EVERY == 0:
            # the batched graph flushes before every call it holds; time the
            # matching flush-only graph next to the samples it corrects
            flush_start = di.Event(enable_timing=True)
            flush_end = di.Event(enable_timing=True)
            flush_start.record()
            flush_replay()
            flush_end.record()
            flush_events.append((flush_start, flush_end))
        # record time of `fn`
        start_event[i].record()
        benchmark_function()
        end_event[i].record()
        if drain_every and (i + 1) % drain_every == 0:
            di.synchronize()
    # Record clocks
    di.synchronize()
    times = [s.elapsed_time(e) for s, e in zip(start_event, end_event, strict=True)]
    if flush_replay is None and calls > 1:
        times = [t / calls for t in times]
    if flush_replay is not None:
        flushes = [start.elapsed_time(end) for start, end in flush_events]
        times = [
            (t - flushes[i // _BATCHED_FLUSH_EVERY]) / calls
            for i, t in enumerate(times)
        ]
        if return_mode == "median" and statistics.median(times) <= 0:
            return _positive_median(times)
        if return_mode == "mean":
            return _positive_mean(times)
    return _summarize_statistics(times, quantiles, return_mode)  # pyrefly: ignore


def do_bench_cuda_graph(
    fn: Callable[[], Any],
    warmup: int = 25,
    rep: int = 100,
    grad_to_none: torch.Tensor | None = None,
    quantiles: list[float] | None = None,
    return_mode: str = "mean",
    process_group_name: str | None = None,
    *,
    fixed_repetitions: int | None = None,
    pre_warmed: bool = False,
    reset: Callable[[], None] | None = None,
    phase: Callable[[str], None] | None = None,
    l2_flush_mode: str = "replay",
    pre_timing: Callable[[], object] | None = None,
) -> float | tuple[float, ...]:
    """Time GPU execution with external event nodes inside one CUDA graph.

    Input reset and L2 clearing precede the start event. Python dispatch and
    graph submission are excluded. ``reset`` must contain capturable device
    operations; it runs before every invocation, including capture and warmup.
    ``l2_flush_mode`` is explicitly ``replay`` (the historical default, which
    does not consult the environment) or ``off``. ``pre_timing`` optionally
    runs after clearing and before the start event on every replay; its outputs
    stay alive alongside the timed outputs. A reset also separates these calls.
    Setup warms both callbacks unless ``pre_warmed`` says the caller already did.
    An explicit primer also works with ``replay``: that mode clears before the
    primer, not between the primer and timed call. Callers choose this order
    explicitly; rotating input banks use a primer only with ``off``.

    Warmup/repetition windows bound sampling wall time; reported samples are
    device milliseconds. Capture errors propagate without a timing fallback.
    """
    from triton.testing import _summarize_statistics

    from ..runtime import cute_cuda_graph

    reason = _cudagraph_unavailable_reason()
    if reason is None and torch.version.hip is not None:
        # The flush of its ``replay`` regime does nothing on HIP
        # (``_make_l2_cache_clearer``), and its event nodes inside the graph
        # are external ones only from ROCm 7.0 on (PyTorch's
        # ``cudaEventRecordExternal``): its callers (rotating input banks, the
        # handoff evaluation) keep the refusal they always had there.
        reason = "the GPU-only graph timer is NVIDIA-only"
    if reason is not None:
        raise RuntimeError(f"GPU-only CUDA graph timing is unavailable: {reason}")
    # The handoff evaluation times every candidate through this function in
    # one process; without this its first ~ten candidates would be captured
    # in the fast dispatch state and the rest in the steady one.
    steady_graph_dispatch()
    if grad_to_none is not None:
        raise ValueError("CUDA graph timing requires an explicit device reset callback")
    if fixed_repetitions is not None and fixed_repetitions < 1:
        raise ValueError("fixed_repetitions must be at least 1")
    if warmup < 0 or rep <= 0:
        raise ValueError("warmup must be nonnegative and rep must be positive")
    if return_mode not in ("min", "max", "mean", "median", "all"):
        raise ValueError(f"Invalid return_mode: {return_mode}")
    if l2_flush_mode not in ("replay", "off"):
        raise ValueError("CUDA graph l2_flush_mode must be replay or off")

    clear_l2 = (
        _make_l2_cache_clearer() if l2_flush_mode == "replay" else _no_cache_clear
    )
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    start = torch.cuda.Event(enable_timing=True, external=True)
    end = torch.cuda.Event(enable_timing=True, external=True)
    try:
        with torch.cuda.stream(stream):
            if reset is not None:
                reset()
            if not pre_warmed:
                if pre_timing is not None:
                    pre_timing()
                    if reset is not None:
                        reset()
                fn()
            # Materialize event handles before capture.
            start.record()
            end.record()
    finally:
        # Also when a callback raises behind work that it queued on the side
        # stream: the caller's next work must not start before that ends.
        stream.synchronize()
    if phase is not None:
        phase("capture")
    graph = None
    _priming_output = None
    _output = None
    try:
        # A capture that raises leaves this thread's stream as it was
        # (``cute_cuda_graph``): a benchmark worker runs its later jobs on
        # its own stream, not on this job's.
        with cute_cuda_graph(stream=stream) as graph:
            if reset is not None:
                reset()
            clear_l2()
            _priming_output = pre_timing() if pre_timing is not None else None
            if pre_timing is not None and reset is not None:
                reset()
            start.record()
            # Keep the captured output alive until all replays finish.
            _output = fn()
            end.record()

        def sample() -> float:
            with torch.cuda.stream(stream):
                graph.replay()
            stream.synchronize()
            elapsed = float(start.elapsed_time(end))
            if not math.isfinite(elapsed) or elapsed <= 0:
                raise ValueError(f"Invalid GPU-only timing: {elapsed}")
            return elapsed

        if phase is not None:
            phase("warmup")
        if fixed_repetitions is None:
            began = time.perf_counter()
            sample()
            # Count complete replays, including cache clearing and synchronization,
            # to avoid excessive sampling work for microsecond kernels.
            iteration_ms = sync_object(
                max((time.perf_counter() - began) * 1000, 1e-6), process_group_name
            )
            n_warmup = max(0, int(warmup / iteration_ms))
            n_repeat = max(1, int(rep / iteration_ms))
        else:
            n_warmup = 0
            n_repeat = fixed_repetitions
        for _ in range(n_warmup):
            sample()
        if phase is not None:
            phase("measure")
        samples = [sample() for _ in range(n_repeat)]
        return cast(
            "float | tuple[float, ...]",
            _summarize_statistics(samples, quantiles, return_mode),
        )
    finally:
        if graph is not None:
            # Native graph resources must be released before retained outputs
            # die, including when capture, a callback, or sampling raises.
            try:
                stream.synchronize()
            finally:
                graph.reset()


def do_bench_generic(
    fn: Callable[[], Any],
    warmup: int = 25,
    rep: int = 100,
    grad_to_none: torch.Tensor | None = None,
    quantiles: list[float] | None = None,
    return_mode: str = "mean",
    process_group_name: str | None = None,
    *,
    default_cudagraph: bool = False,  # accepted for API symmetry; wall-clock timing doesn't use CG
    fixed_repetitions: int | None = None,
    probe_long_kernel: bool = False,
    pre_warmed: bool = False,
    l2_flush_mode: str | None = None,  # accepted for API symmetry; always flushes
) -> float | tuple[float, ...]:
    """
    Benchmark using wall-clock timing for backends without Triton event timing.

    ``fixed_repetitions`` skips adaptive estimation and times exactly that many
    calls after the initial setup call. ``probe_long_kernel`` reuses the first
    probe as the timing sample when it already exceeds both timing windows;
    CuTe flash enables it for multi-second attention candidates.
    ``pre_warmed`` skips that setup call when the caller already ran and
    synchronized the same callable. A timed call whose device execution fails
    (see ``_execution_failed``) makes the result ``inf``.
    """
    assert return_mode in ["min", "max", "mean", "median", "all"]

    _output = None if pre_warmed else fn()
    synchronize_device()

    clear_l2 = _make_l2_cache_clearer()

    if fixed_repetitions is None and probe_long_kernel:

        def run_estimate_batch(count: int) -> float:
            nonlocal _output
            synchronize_device()
            start = time.perf_counter()
            for _ in range(count):
                clear_l2()
                # Keep the latest asynchronous output alive through synchronization.
                _output = fn()
            synchronize_device()
            end = time.perf_counter()
            return (end - start) * 1000

        estimate_ms, n_warmup, probe_is_sample = _estimate_runtime_and_warmup(
            run_estimate_batch,
            warmup=warmup,
            rep=rep,
            process_group_name=process_group_name,
        )
        if probe_is_sample:
            if _execution_failed(_output):
                estimate_ms = math.inf
            return _summarize_statistics_fallback([estimate_ms], quantiles, return_mode)
        n_repeat = max(1, int(rep / estimate_ms))
    elif fixed_repetitions is None:
        synchronize_device()
        start = time.perf_counter()
        for _ in range(5):
            clear_l2()
            _output = fn()
        synchronize_device()
        end = time.perf_counter()
        estimate_ms = sync_object(
            (end - start) * 1000 / 5,
            process_group_name=process_group_name,
        )
        n_warmup = max(1, int(warmup / estimate_ms))
        n_repeat = max(1, int(rep / estimate_ms))
    else:
        if fixed_repetitions < 1:
            raise ValueError("fixed_repetitions must be at least 1")
        n_warmup = 0
        n_repeat = fixed_repetitions
    # Warm-up
    for _ in range(n_warmup):
        fn()
    # Benchmark
    times: list[float] = []
    for _i in range(n_repeat):
        if grad_to_none is not None:
            for x in grad_to_none:
                x.grad = None
        clear_l2()
        synchronize_device()
        t0 = time.perf_counter()
        _output = fn()
        synchronize_device()
        t1 = time.perf_counter()
        if _execution_failed(_output):
            return _summarize_statistics_fallback([math.inf], quantiles, return_mode)
        times.append((t1 - t0) * 1000)  # convert to ms
    return _summarize_statistics_fallback(times, quantiles, return_mode)
