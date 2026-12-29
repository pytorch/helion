"""Launch-time caches of the CuTe launcher and their CUDA-graph ownership.

The launcher keeps three kinds of per-kernel state between launches: the
marshalled launch arguments (:class:`LaunchArgCacheEntry`, keyed by the
argument signature), the grouped-GEMM scheduler metadata copied from the
layout tensors, and launcher-owned exchange workspaces
(``exchange_workspace``).  A CUDA graph captured
through :func:`cute_cuda_graph` embeds the raw pointers of those entries, so
:class:`CudaGraphResources` ties them to the graph's lifetime; raw
``torch.cuda.graph`` captures are retained conservatively.
:func:`cuda_stream_capture_context` is the ``(stream, capture id)`` pair that
isolates mutable or capture-owned launch tensors per stream (per thread as
well on CUDA's per-thread stream: the launcher's ``stream_queue``).
:func:`drop_relaunch_state` forgets what a kernel keeps of its last launch.
:func:`capture_may_be_active` tells code that runs at arbitrary points (a
finalizer) whether a driver call could land in a capture, and
:func:`outside_captures` keeps a capture from beginning between that
question and the driver calls that follow it.  Leaf module: the launcher
imports it, never the reverse.
"""

from __future__ import annotations

from collections import OrderedDict
from contextlib import contextmanager
from contextlib import suppress
import contextvars
from dataclasses import dataclass
import gc
import importlib
import threading
from typing import TYPE_CHECKING
from typing import Any
from typing import cast
import weakref

import torch

from ... import exc
from ..triton.launcher import stream_queue

if TYPE_CHECKING:
    from collections.abc import Callable
    from collections.abc import Generator

    from torch.cuda import _POOL_HANDLE

    from .exchange_workspace import ExchangeWorkspaceArg


# Keep the per-kernel launch-argument cache small: production kernels normally
# relaunch one or two stable tensor signatures, while autotune may probe many.
LAUNCH_ARG_CACHE_LIMIT = 8
# The fast relaunch states a kernel keeps, one per launch metadata
# (``fast_relaunch.FastRelaunchTable``): one binding serves every batch size
# of a specialization bucket (32 sizes for 33..64 sequences), and a Kernel
# keeps 64 prepared calls, so a shape that dispatches without a bind can
# relaunch without marshalling too.  A state of the paged kernel holds up to
# about 48 KiB of host memory with its key (37 KiB of Python objects, up to
# 8 KiB more that the C allocator holds, and a key of about 3 KB), about
# 3 MiB at the bound, reached only by 64 recurring metadata of one kernel
# object.  A state of a kernel with launcher-owned exchange workspaces (the
# MMA dataflow fixup split, split-K) also keeps those alive, which is device
# memory: one workspace of its geometry for each stream it launched on,
# shared with the kernel's other states of that geometry
# (``fast_relaunch.ExchangeWorkspaces``).
FAST_RELAUNCH_STATE_LIMIT = 64
GROUPED_STATIC_METADATA_CACHE_LIMIT = 8
DYNAMIC_TENSORMAP_WORKSPACE_CACHE_LIMIT = 8

GroupedLaunchContext = tuple[str, int | None, object, int | None]

# The attributes of a kernel object in which the launcher keeps the state of
# its fast relaunch: the last launch's marshalled arguments with the compiled
# function they were made for, the fast relaunch state that served last (an
# executor with its packed C arguments), and the table of every such state,
# one per launch metadata. All refer to compiled functions, so to their CUDA
# libraries. The launcher sets and reads the state under these names and no
# spelling of its own, so what ``drop_relaunch_state`` forgets is what the
# launcher keeps. The table goes before the current state: a first launch
# builds a table only when the kernel has no current state.
LAST_LAUNCH_CACHE_ATTRIBUTE = "_helion_cute_last_launch_cache"
FASTPATH_ATTRIBUTE = "_helion_cute_fastpath"
FASTPATHS_ATTRIBUTE = "_helion_cute_fastpaths"
RELAUNCH_STATE_ATTRIBUTES = (
    LAST_LAUNCH_CACHE_ATTRIBUTE,
    FASTPATHS_ATTRIBUTE,
    FASTPATH_ATTRIBUTE,
)


def drop_relaunch_state(cute_kernel: object) -> None:
    """Forget the fast relaunch state of ``cute_kernel``: its next launch
    marshals its arguments again and builds the state anew. For an owner
    that unloads the kernel's compiled functions
    (``CompiledCuteLauncher.release_kernel``): a relaunch from that state
    would run code that is no longer loaded.

    The owner calls it where no launch of the kernel runs, as the
    autotuner's benchmark worker does at the end of a job: ``release_kernel``
    unloads the libraries first, and a launch running meanwhile could
    relaunch unloaded code whatever this function does. Short of that, the
    order of the names and the launcher's check that the table is still the
    kernel's before it makes one of its states current leave a racing launch
    only the moment between that check and the store to put a dropped state
    back."""
    for name in RELAUNCH_STATE_ATTRIBUTES:
        with suppress(AttributeError):
            delattr(cute_kernel, name)


@dataclass
class CudaGraphResources:
    cache_entries: dict[tuple[int, str, object], tuple[object, str, object, object]]
    tensors: dict[int, torch.Tensor]
    devices: set[torch.device]
    streams: set[torch.cuda.Stream]

    def retain(
        self,
        owner: object,
        attribute: str,
        key: object,
        value: object,
        tensors: tuple[torch.Tensor, ...],
    ) -> None:
        self.cache_entries[(id(owner), attribute, key)] = (
            owner,
            attribute,
            key,
            value,
        )
        for tensor in tensors:
            self.tensors[id(tensor)] = tensor
            self.devices.add(tensor.device)
            stream = torch.cuda.current_stream(tensor.device)
            tensor.record_stream(stream)
            self.streams.add(stream)

    def record_replay_streams(self) -> None:
        for device in self.devices:
            stream = torch.cuda.current_stream(device)
            if stream not in self.streams:
                for tensor in self.tensors.values():
                    if tensor.device == device:
                        tensor.record_stream(stream)
                self.streams.add(stream)

    def release(self) -> None:
        for owner, attribute, key, value in self.cache_entries.values():
            cache = getattr(owner, attribute, None)
            if isinstance(cache, dict) and cache.get(key) is value:
                # (the cache's owner may drop the entry meanwhile, on another
                # thread than this finalizer's: ``CaptureGuard.record``)
                cache.pop(key, None)
        self.cache_entries.clear()
        self.tensors.clear()
        self.devices.clear()
        self.streams.clear()


class CuteCUDAGraph(torch.cuda.CUDAGraph):
    def __init__(self) -> None:
        super().__init__()
        self._helion_resources = CudaGraphResources({}, {}, set(), set())
        self._helion_resource_finalizer = weakref.finalize(
            self, self._helion_resources.release
        )

    def replay(self) -> None:
        self._helion_resources.record_replay_streams()
        super().replay()

    def reset(self) -> None:
        # Descriptor storage must outlive every graph node that holds its raw
        # address, so destroy the graph before dropping retained ownership.
        super().reset()
        self._helion_resources.release()


ACTIVE_CUDA_GRAPH: contextvars.ContextVar[CuteCUDAGraph | None] = (
    contextvars.ContextVar("helion_cute_active_cuda_graph", default=None)
)
# The graphs that ``cute_cuda_graph`` captures at the moment, by their ids, each with the
# stream that its capture began on.
_GRAPHS_UNDERWAY: dict[int, tuple[CuteCUDAGraph, torch.cuda.Stream]] = {}
# What runs ahead of every :func:`cute_cuda_graph` capture
# (:func:`before_capture`).
_BEFORE_CAPTURE: list[Callable[[], None]] = []


def before_capture(callback: Callable[[], None]) -> None:
    """Have ``callback`` run at the start of every :func:`cute_cuda_graph`
    capture, on the capturing thread, ahead of the capture's count and its
    begin: the last point at which that thread may make the driver calls a
    capture cannot record (an allocation, the wait for a fill).
    ``exchange_workspace`` makes its spares there."""
    _BEFORE_CAPTURE.append(callback)


# Counted captures underway in the process, on any thread, stream or device
# (``capture_underway``: those of ``cute_cuda_graph`` and the cooperative grid
# check's): counted from ahead of the entry that begins the capture until its
# end has run (``capture_may_be_active``).
_CAPTURES_UNDERWAY = 0
# The count's own lock, held for one addition or subtraction and nothing
# else. The end of a capture lowers the count under this lock alone: it also
# runs where the collector finalizes a capture that was entered and then
# abandoned, on any thread at any allocation, and on the thread that holds
# the gate it would wait for itself there. Re-entrant, because that
# finalization can interrupt a thread inside this lock's own region too.
_CAPTURE_COUNT_LOCK = threading.RLock()
# The capture gate: held while the count is raised and while code that asked
# ``capture_may_be_active`` makes the driver calls its answer allowed
# (``outside_captures``), so that no capture begins between such a question
# and those calls. A capture's startup waits for it; a finalizer, which the
# collector runs on any thread at any allocation, also on the thread that
# holds the gate, only tries it; a capture's end does not take it. A count
# lowered beside a holder cannot make its answer wrong: a block that saw a
# count has declined, and one that saw none holds the gate against every
# raise. Never held across torch's entry or exit, a launch of a kernel the
# caller asked for or the body of a capture: the one launch under it is a
# spare workspace's fill, on a stream no other code holds.
#
# Lock order: the gate comes first. The partition workspaces take their own
# locks under it (``paged_partition._restore_spare``), and nothing waits for
# the gate while it holds one of those: the one acquisition that can happen
# there is a finalizer's, which does not wait.
_CAPTURE_GATE = threading.Lock()


@contextmanager
def capture_underway() -> Generator[None, None, None]:
    """Count a capture as underway from here to the end of the block
    (``capture_may_be_active``). For code that captures through the driver
    itself, on a stream that is not PyTorch's current one, where nothing
    else would show the capture: enter this ahead of the capture's begin and
    leave it behind its end. :func:`cute_cuda_graph` counts its own."""
    global _CAPTURES_UNDERWAY
    # Waits for a holder's driver calls to return (``outside_captures``): the
    # capture begins behind them.
    with _CAPTURE_GATE, _CAPTURE_COUNT_LOCK:
        _CAPTURES_UNDERWAY += 1
    try:
        yield
    finally:
        # Without the gate: this also runs in a finalizer, on a thread that
        # may hold it (``_CAPTURE_COUNT_LOCK``).
        with _CAPTURE_COUNT_LOCK:
            _CAPTURES_UNDERWAY -= 1


def capture_may_be_active() -> bool:
    """Whether a driver call issued now could land in a CUDA graph capture.

    CUDA refuses a call a capture cannot record, such as
    ``cudaLibraryUnload``, while a capture is underway
    (``CUDA_ERROR_STREAM_CAPTURE_UNSUPPORTED``): in the default capture mode
    (``"global"``, which ``torch.cuda.graph`` and :func:`cute_cuda_graph`
    use unless told otherwise) from every thread of the process, in
    ``"thread_local"`` mode from the capturing thread only.  Refused, on
    the capturing thread or (measured for a stream and for a device
    synchronization) on another thread in the global mode, the call also
    invalidates the capture: every later call on its stream, the capture's
    end included, then fails.  Code that runs wherever the collector
    happens to run asks here before it calls the driver.  True from ahead
    of the begin to the
    end of a counted capture anywhere in the process
    (:func:`capture_underway`: a :func:`cute_cuda_graph` capture, the
    cooperative grid check's),
    whatever its mode (for a ``"thread_local"`` or ``"relaxed"`` one this is
    more than CUDA asks of the other threads), or while this thread's
    current stream on the current device is capturing (a raw
    ``torch.cuda.graph``); a query that fails counts as capturing.  A raw
    capture on another thread or device is not seen.

    The answer holds for the caller's next driver call only inside
    :func:`outside_captures`: elsewhere another thread's capture can begin
    behind it.
    """
    if _CAPTURES_UNDERWAY:
        return True
    if not torch.cuda.is_initialized():
        return False
    try:
        return torch.cuda.is_current_stream_capturing()
    except Exception:
        return True


@contextmanager
def outside_captures(*, wait: bool) -> Generator[bool, None, None]:
    """Whether the block may make driver calls a capture cannot record: no
    capture is underway (``capture_may_be_active``) and, while the block
    runs, no counted capture begins (:func:`capture_underway`). Such a capture's
    startup waits for the block's end, as does every block that waits, so
    the block holds the gate for those calls alone and begins no capture.
    What runs under it: the wait of an unload for the devices its launcher
    launched on and the unloads behind it
    (``CompiledCuteLauncher.unload_libraries``), a finalizer's unload, and
    the making of a spare partition workspace, which is its allocation, the
    fill it launches on a stream of the workspaces' own and the wait for
    that fill (``paged_partition._restore_spare``).

    ``False`` leaves the block without those calls: a capture may be
    underway, or, without ``wait``, another thread is in such a block or
    raising the count for its capture. With ``wait`` the block waits for
    that thread. A finalizer never waits: the collector may have
    interrupted the thread that holds the gate, which then waits for nobody
    but the finalizer. A module that the collector finalizes while another
    thread is in such a block, in the wait of an unload or for a spare's
    fill for instance, therefore keeps its library loaded for the life of
    the process, as one finalized inside a capture does, and is counted and
    warned about with those although no capture ran
    (``compile_cache.skipped_capture_unloads``).
    """
    if not _CAPTURE_GATE.acquire(blocking=wait):
        yield False
        return
    try:
        yield not capture_may_be_active()
    finally:
        _CAPTURE_GATE.release()


def captured_graph() -> CuteCUDAGraph | None:
    """The graph that this thread captures with ``cute_cuda_graph``. (A copy of its
    context names the graph behind the capture's end too.)"""
    graph = ACTIVE_CUDA_GRAPH.get()
    return graph if id(graph) in _GRAPHS_UNDERWAY else None


def track_cuda_graph_cache_entry(
    owner: object,
    attribute: str,
    key: object,
    value: object,
    tensors: tuple[torch.Tensor, ...],
    capture_id: int,
) -> None:
    """Have the graph of the capture ``capture_id``, into which this thread launches, own
    the entry ``key`` of the cache ``attribute`` of ``owner``."""
    graph = captured_graph() or _graph_of_another_thread(capture_id)
    if graph is None:
        # Raw torch.cuda.graph callers are conservatively retained because the
        # CUDA capture ID does not expose the owning Python CUDAGraph lifetime.
        return
    graph._helion_resources.retain(
        owner,
        attribute,
        key,
        value,
        tensors,
    )


def _graph_of_another_thread(capture_id: int) -> CuteCUDAGraph | None:
    for graph, stream in [*_GRAPHS_UNDERWAY.values()]:
        # (An invalidated capture is not this one.)
        with suppress(exc.BackendUnsupported), torch.cuda.stream(stream):
            if cuda_stream_capture_context(stream.device)[1] == capture_id:
                return graph
    return None


@contextmanager
def cute_cuda_graph(
    *,
    pool: _POOL_HANDLE | None = None,
    stream: torch.cuda.Stream | None = None,
    capture_error_mode: str = "global",
) -> Generator[CuteCUDAGraph, None, None]:
    """Capture CuTe launches while tying raw-pointer owners to ``graph``.

    Raw ``torch.cuda.graph`` captures cannot expose their Python graph owner to
    the launcher, so their resources are conservatively retained without bound.

    Captured native paired-attention launches may use a dependency proof to
    overlap reads of independent inputs. Such graphs must retain their captured
    node topology and parameter addresses. Updating tensor contents before
    replay is supported; replacing pointer arguments or rewiring nodes through
    raw CUDA graph handles requires a new capture. ``replay()`` accepts no new
    arguments, and ``reset()`` releases the old capture proof.

    A capture that raises leaves the caller's stream current.
    ``torch.cuda.graph`` enters the capture stream ahead of the capture's
    begin and skips its stream exit when the begin or the end raises (an
    invalidated capture), which would leave the capture stream current for
    everything the thread runs afterwards.
    """
    if torch.compiler.config.force_cudagraph_gc:
        # torch's entry collects before it begins the capture
        # (``TORCH_CUDAGRAPH_GC``), by then with the capture counted: a dead
        # module finalized there would keep its library loaded, as one
        # finalized inside the capture does. Collected here, ahead of the
        # count, it is unloaded as outside any capture.
        gc.collect()
    for callback in _BEFORE_CAPTURE:
        callback()
    # Read ahead of the context variable: a raise from here (an interrupt, a
    # broken device) leaves no graph marked as the one being captured.
    prior_stream = torch.cuda.current_stream()
    graph = CuteCUDAGraph()
    token = ACTIVE_CUDA_GRAPH.set(graph)
    try:
        # Counted (``capture_may_be_active``) from ahead of torch's entry,
        # which begins the capture, until torch's exit has ended it: the
        # count is the outer context, so an entry that raises lowers it
        # again. Counting takes the capture gate, which waits for the
        # driver calls of a thread that found no capture underway
        # (``outside_captures``): those calls return before this capture
        # begins, and every later question finds it counted. The ``with``
        # statement pairs torch's entry with its exit: a capture that began
        # is ended whatever is raised afterwards.
        with (
            capture_underway(),
            torch.cuda.graph(
                graph,
                pool=pool,
                stream=stream,
                capture_error_mode=capture_error_mode,
            ),
        ):
            _GRAPHS_UNDERWAY[id(graph)] = graph, torch.cuda.current_stream()
            try:
                yield graph
            finally:
                # Ahead of the capture's end, behind which another one can begin on the
                # stream.
                del _GRAPHS_UNDERWAY[id(graph)]
    except BaseException:
        torch.cuda.set_stream(prior_stream)
        raise
    finally:
        ACTIVE_CUDA_GRAPH.reset(token)


@dataclass(frozen=True)
class GroupedStaticMetadataResult:
    problem_sizes: torch.Tensor | None
    starts: torch.Tensor | None
    total_clusters: int
    real_groups: torch.Tensor | None = None
    runtime_tile_records: torch.Tensor | None = None
    direct_pointers: torch.Tensor | None = None
    direct_strides: torch.Tensor | None = None
    # The largest index, among the weights' groups, of its groups that have
    # rows: the group that the device multiplies by the weights' group stride.
    source_last_group: int = 0
    # The rows and columns of the destination that the schedule reaches (the
    # largest ``start + size`` of its groups and its widest group), and the
    # first row of the last of its groups that has rows.
    destination_rows: int = 0
    destination_columns: int = 0
    destination_last_start: int = 0
    # The largest K of its groups that have rows: with the widest group
    # (``destination_columns``, a group's N), what the schedule reaches of
    # each row of A and of each group's weights.
    source_k: int = 0

    def tensors(self) -> tuple[torch.Tensor, ...]:
        return (
            *((self.problem_sizes,) if self.problem_sizes is not None else ()),
            *((self.starts,) if self.starts is not None else ()),
            *((self.real_groups,) if self.real_groups is not None else ()),
            *(
                (self.runtime_tile_records,)
                if self.runtime_tile_records is not None
                else ()
            ),
            *((self.direct_pointers,) if self.direct_pointers is not None else ()),
            *((self.direct_strides,) if self.direct_strides is not None else ()),
        )


@dataclass(frozen=True)
class GroupedStaticMetadataCacheEntry:
    layout_ref: weakref.ReferenceType[torch.Tensor]
    n_sizes_ref: weakref.ReferenceType[torch.Tensor] | None
    k_sizes_ref: weakref.ReferenceType[torch.Tensor] | None
    has_m_tail: bool
    has_n_tail: bool
    result: GroupedStaticMetadataResult

    def matches(
        self,
        layout: torch.Tensor,
        n_sizes: torch.Tensor | None,
        k_sizes: torch.Tensor | None,
    ) -> bool:
        if self.layout_ref() is not layout:
            return False
        if self.n_sizes_ref is None:
            if n_sizes is not None:
                return False
        elif self.n_sizes_ref() is not n_sizes:
            return False
        if self.k_sizes_ref is None:
            return k_sizes is None
        return self.k_sizes_ref() is k_sizes


@dataclass(frozen=True)
class LaunchArgCacheEntry:
    schema: tuple[tuple[object, ...], ...]
    launch_args: tuple[object, ...]
    grouped_static_metadata: tuple[GroupedStaticMetadataCacheEntry, ...]
    owned_tensors: tuple[torch.Tensor, ...]
    # The entries of ``owned_tensors`` that are exchange workspaces: the fast
    # relaunch can re-resolve these per stream, and nothing else it owns.
    exchange_workspaces: tuple[ExchangeWorkspaceArg, ...] = ()


def cuda_stream_capture_context(device: torch.device) -> tuple[object, int | None]:
    """Return the current stream and its active capture ID, if any.

    The stream is a key for state kept per stream (``stream_queue``): its
    raw handle, with the calling thread on CUDA's per-thread stream.
    """
    cuda_runtime = importlib.import_module("cuda.bindings.runtime")
    with torch.cuda.device(device):
        stream_handle = int(torch.cuda.current_stream().cuda_stream)
        capture_info = cuda_runtime.cudaStreamGetCaptureInfo(
            cuda_runtime.cudaStream_t(stream_handle)
        )
    error = capture_info[0]
    status = capture_info[1]
    if error != cuda_runtime.cudaError_t.cudaSuccess:
        raise exc.BackendUnsupported(
            "cute",
            f"failed to query the CUDA stream capture context: {error}",
        )
    if status == cuda_runtime.cudaStreamCaptureStatus.cudaStreamCaptureStatusNone:
        return stream_queue(stream_handle), None
    if status == cuda_runtime.cudaStreamCaptureStatus.cudaStreamCaptureStatusActive:
        return stream_queue(stream_handle), int(capture_info[2])
    raise exc.BackendUnsupported(
        "cute", "the current CUDA stream capture has been invalidated"
    )


def kernel_cache(
    cute_kernel: object, attribute: str
) -> OrderedDict[tuple[object, ...], Any]:
    """The launch cache ``attribute`` of a kernel, made at its first use. The threads
    that launch the kernel share that one: another in its place would free a
    workspace whose address a CUDA graph of the first one's thread replays with."""
    try:
        return getattr(cute_kernel, attribute)
    except AttributeError:
        return cast("Any", cute_kernel).__dict__.setdefault(attribute, OrderedDict())


def mark_newest(
    cache: OrderedDict[tuple[object, ...], Any], key: tuple[object, ...]
) -> None:
    """Make the entry of ``key`` the last one to be dropped. Another thread may have
    dropped it already (``drop_oldest``). Until then it stays in the cache: a thread
    that captures a CUDA graph cannot build the grouped metadata that it misses."""
    with suppress(KeyError):
        cache.move_to_end(key)


def drop_oldest(
    cache: dict[tuple[object, ...], Any], limit: int, *, eager: bool = False
) -> None:
    """Drop the oldest entries of a kernel's launch cache past ``limit``; with
    ``eager``, count and drop only those that no CUDA graph owns, whose keys end
    in None (the capture id).

    The threads that launch a kernel share its caches, which no lock guards, and a
    dropped graph takes its entries out at any point
    (``CudaGraphResources.release``). So the keys are read in one step, ``list``,
    and an entry may be gone by the time it is dropped."""
    keys = [key for key in list(cache) if not eager or key[-1] is None]
    for key in keys[: max(len(keys) - limit, 0)]:
        cache.pop(key, None)


def kept_for_launch(
    cute_kernel: object,
    attribute: str,
    cache_key: tuple[object, ...],
    make: Callable[[], torch.Tensor],
    limit: int,
) -> torch.Tensor:
    """The tensor that a kernel's launch cache ``attribute`` keeps for ``cache_key``,
    which ends in the capture id. ``make`` makes one for the first launch.

    Of two threads that make one, both get the one that the cache keeps: the graph of
    the first may replay with its address. The graph of a ``cute_cuda_graph`` capture owns
    its entry, whichever thread launches. That of a raw capture stays, and the others are
    bounded by ``limit``."""
    cache = kernel_cache(cute_kernel, attribute)
    tensor = cache.get(cache_key)
    capture_id = cast("int | None", cache_key[-1])
    if tensor is not None and capture_id is None:
        return tensor
    if tensor is None:
        tensor = cache.setdefault(cache_key, make())
    if capture_id is not None:
        track_cuda_graph_cache_entry(
            cute_kernel, attribute, cache_key, tensor, (tensor,), capture_id
        )
    else:
        drop_oldest(cache, limit, eager=True)
    return tensor


MMA_DAG_FIXUP_WORKSPACE_CACHE_LIMIT = 8
SPLIT_K_WORKSPACE_CACHE_LIMIT = 8
