"""The launcher's exchange workspaces and the spares their captures adopt.

A kernel whose CTAs meet in a global workspace (the ``cute_mma_dag`` fixup
split, tcgen05 split-K, the sync counters of merged barrier phases, the
cached row statistics of a tcgen05 side K-reduction) takes
the address of a launcher-owned buffer: partial slabs and counters.
Split-K's slabs are written before they are read; the fixup split's hold
tagged records, which a launch tells from another launch's and from a
zeroed word.  The counters (arrivals, tickets) only ever grow, or the
launch that counted puts them back to zero itself (a persistent split-K's
reducer, the last consumer tile of a merged sync, the last N tile of a
side K-reduction's row slot).  So the buffer is zeroed
once, where it is allocated, and kept per (stream, capture) on the kernel
(``cached_exchange_workspace``).

An eager workspace is dropped when its kernel has more of them than the
cache's limit, possibly with a launch of its stream still in flight. On
CUDA's per-thread default stream the launch itself holds it until an event
behind the launch has passed (``hold_through_launch``); on every other
stream Torch's allocator keeps the dropped block for that stream.

An eager launch enqueues that fill on its stream once. A CUDA graph gets a
buffer of its own, and a fill on the capturing stream is recorded as a node
of the graph, which every replay then repeats ahead of the kernel: 1.2 us
for the 132 KiB of a matmul + layernorm fixup grid on GB300, where the
kernel takes 26 us (measured when a partial was one fp32 word; a tagged
record is two). A capture cannot zero the buffer elsewhere either: CUDA
bars the capturing thread from the calls a capture cannot record. So, as
for the partition workspaces (``paged_partition``, whose procedure and
reasons these spares share), a capture adopts a spare that was zeroed
before it began, and records no fill.

The spares are made at the start of a ``cute_cuda_graph`` capture, ahead of
its count and its begin (``launch_caches.before_capture``), one per device
and size for the sizes in use: those of the eager workspaces that
marshalled launches allocated last and of the captures that found no spare
(``USED_SIZES`` of them, the newest first as far as the bound holds them).
There the thread is about to capture, so it is not inside a capture it
began, and the launch paths, eager or relaunched, make no call and hold no
memory for a capture that may never come. The launcher does not see a raw
``torch.cuda.graph`` begin: such a capture adopts a spare only where a
``cute_cuda_graph`` capture left one.

A capture that finds no spare zeroes its buffer inside its graph, as before:
a raw capture, the first launch of a kernel under capture, a second kernel
of one size in one capture, a capture beside another thread's, a buffer
above ``SPARE_BYTES``, a process that asks PyTorch to flag synchronizing
calls (a spare's fill is waited for). A spare is zeroed whole, so one size
serves every layout of that size. The spares of a process hold
``SPARE_BYTES`` at most: a capture's start wants the newest sizes in use
that fit the bound together and makes the missing ones, one thread at a
time, and the spares of other sizes, the oldest first, go ahead of the
allocation that needs their room. They are given back before an eager
workspace's allocation on their device fails for memory, and nothing fails
for want of one. Like every launcher-owned tensor, a raw
capture's workspace stays on its kernel
(``launch_caches.track_cuda_graph_cache_entry``).
"""

from __future__ import annotations

from collections import OrderedDict
from dataclasses import dataclass
import threading
from typing import TYPE_CHECKING
from typing import cast

import torch

from ..triton.launcher import PER_THREAD_STREAM
from .launch_caches import before_capture
from .launch_caches import capture_may_be_active
from .launch_caches import drop_oldest
from .launch_caches import kernel_cache
from .launch_caches import outside_captures
from .launch_caches import track_cuda_graph_cache_entry
from .paged_partition import _RELAXED
from .paged_partition import _capturing_on_any_device
from .paged_partition import _other_threads_captures_ignored
from .paged_partition import _restore_spare
from .paged_partition import _Workspaces
from .stream_capture import stream_capturing

if TYPE_CHECKING:
    from collections.abc import Collection

# What the spares of a process hold at most, over all devices and sizes; a
# workspace above it gets none.
SPARE_BYTES = 64 << 20
# The workspace sizes the next capture gets spares for: those that
# marshalled launches allocated last, eagerly or in a capture without a
# spare.
USED_SIZES = 32

# Of the partition workspaces' state, the spares and the fill streams
# (``paged_partition._restore_spare`` makes a spare into it), keyed by
# device and ``(bytes, 1)``, in the order they were made.
_SPARES = _Workspaces()
# ``(device index, bytes)`` of those workspaces, the newest last; under the
# spares' lock.
_USED: OrderedDict[tuple[int, int], None] = OrderedDict()
# Held by the thread that makes a spare, from the room it makes to the
# spare's place among the others.
_MAKING = threading.Lock()


# The launcher-owned tensors of the launches on CUDA's per-thread default
# stream that may still be in flight, each with the event recorded behind
# its launch (``hold_through_launch``); under the lock.
_HELD: list[tuple[torch.cuda.Event, tuple[torch.Tensor, ...]]] = []
_HELD_LOCK = threading.Lock()


def hold_through_launch(owned: tuple[torch.Tensor, ...]) -> None:
    """Keep ``owned``, the launcher-owned tensors of a launch that was just
    enqueued, alive until that launch has passed, where it went to CUDA's
    per-thread default stream (``PER_THREAD_STREAM``).

    The caches that keep such tensors have limits and drop an eager entry
    while its stream may still hold a launch that reads and writes it (the
    eager workspaces of ``cached_exchange_workspace``, the launch-argument
    caches).  On an ordinary stream that is sound: Torch's allocator keeps a
    free block for allocations on the same raw handle, whose work runs
    behind that launch.  The per-thread default stream is one handle and a
    queue of its own in every host thread (``stream_capture``), so there the
    block could go to another thread's queue and be zeroed or written under
    the launch.  An event recorded behind the launch says when its queue is
    past it; the tensors are held here until then, whichever cache drops
    them meanwhile.  The holds whose events have passed go at the next
    marshalled launch with launcher-owned tensors, on any stream, and
    ahead of the next workspace's allocation, outside captures
    (``release_passed_holds``).
    Nothing is held for a capturing stream: the graph owns the tensors of
    its launches.
    """
    if not owned:
        return
    release_passed_holds()
    device = owned[0].device
    index = device.index
    if index is None or torch._C._cuda_getCurrentRawStream(index) != PER_THREAD_STREAM:
        return
    if stream_capturing(index, PER_THREAD_STREAM):
        return
    event = torch.cuda.Event()
    event.record(torch.cuda.ExternalStream(PER_THREAD_STREAM, device=device))
    with _HELD_LOCK:
        _HELD.append((event, owned))


def release_passed_holds() -> bool:
    """Let go of the tensors that ``hold_through_launch`` holds for launches
    that have passed; whether any went.  Asked wherever the launcher is
    about to hold or to allocate, on every stream: a program that stops
    launching on the per-thread default stream must not keep what its last
    launches there held.

    Asking an event whether it has passed is a call a capture cannot
    record, so nothing is asked, and nothing let go, where a capture could
    be affected: the questions are one step under the capture gate and not
    while this thread captures on any device.  What stays held then goes
    at a later call.

    One capture is not seen there, the one the making of a spare does not
    see either (``paged_partition._restore_spare``): a raw
    ``torch.cuda.graph`` of this thread on a stream that is no longer
    current on its device.  Asked in the ``THREAD_LOCAL`` mode, in which a
    spare is made, the question is refused beside such a capture in the
    default mode, and the refusal invalidates the capture (measured on a
    GB300).  The questions are therefore asked in CUDA's ``RELAXED`` mode,
    in which a thread is barred from no call that is only potentially
    unsafe beside a capture.  The events were recorded outside every
    capture, so the question conflicts with none, and the captures of
    other threads do not bar it either.  Measured on a GB300: asked on
    another current stream inside a default-mode raw capture of the
    calling thread, the holds went and the capture replayed right."""
    if not _HELD:
        return False
    passed = []
    with outside_captures(wait=False) as safe:
        if not safe or _capturing_on_any_device():
            return False
        # (with ``_RELAXED`` the helper does more than its name says: a
        # capture of this thread does not bar the block either)
        with _other_threads_captures_ignored(_RELAXED) as exchanged:
            if not exchanged:
                return False
            with _HELD_LOCK:
                kept = []
                for held in _HELD:
                    (passed if held[0].query() else kept).append(held)
                _HELD[:] = kept
    # Freed on return, behind the lock and the gate.
    return bool(passed)


def _release_spares(index: int | None) -> bool:
    """Give the spares of device ``index`` back to the allocator; whether
    there were any."""
    with _SPARES.lock:
        keys = [key for key in _SPARES.spares if key[0] == index]
        spares = [_SPARES.spares.pop(key) for key in keys]
    # Freed on return, behind the lock.
    return bool(spares)


def new_exchange_workspace(
    device: torch.device, nbytes: int, zero_from: int
) -> torch.Tensor:
    """An exchange workspace of ``nbytes`` with the bytes from ``zero_from``
    on zeroed, on the current stream of ``device``. What is held for
    launches that have passed goes first (``release_passed_holds``), and
    the device's spares go before an eager one fails for memory: the
    allocator then returns what it caches to the device and asks again
    (inside a capture it keeps what it caches, and the second failure is
    the caller's)."""
    release_passed_holds()
    try:
        workspace = torch.empty(nbytes, dtype=torch.uint8, device=device)
    except torch.OutOfMemoryError:
        # (both, whatever the first gave back)
        released = release_passed_holds()
        if not (_release_spares(device.index) or released):
            raise
        workspace = torch.empty(nbytes, dtype=torch.uint8, device=device)
    workspace[zero_from:].zero_()
    return workspace


@dataclass(frozen=True)
class ExchangeWorkspaceArg:
    """A launcher-owned exchange workspace whose address a launch passes as a
    host scalar: its ``position`` in the launch arguments, the ``tensor`` this
    launch got and the byte its one-time zeroing starts at
    (:func:`cached_exchange_workspace`)."""

    position: int
    tensor: torch.Tensor
    zero_from: int


def keep_spare(
    device: torch.device,
    nbytes: int,
    wanted: Collection[tuple[int, tuple[int, int]]] = (),
) -> None:
    """See that a zeroed spare of ``nbytes`` waits for the next capture on
    ``device``; the spares whose keys are ``wanted`` are the last to make
    room for it. None is made while a capture may be underway
    (``paged_partition._restore_spare`` asks again under the capture gate),
    while the process flags synchronizing calls
    (``torch.cuda.set_sync_debug_mode``: the fill is waited for), while
    another thread makes one, or without memory for it: a spare saves a
    capture a fill, and nothing fails for want of one."""
    index = device.index
    assert index is not None
    geometry = (nbytes, 1)
    if (
        nbytes > SPARE_BYTES
        or torch.cuda.get_sync_debug_mode()
        or capture_may_be_active()
        or not _MAKING.acquire(blocking=False)
    ):
        return
    try:
        evicted = []
        with _SPARES.lock:
            if (index, geometry) in _SPARES.spares:
                return
            # Room first: the spares that are not wanted go, the oldest of
            # them first, then the oldest wanted ones (a pass of
            # ``make_spares`` never gets that far). With the new one they
            # never hold more than the bound.
            held = sum(spare.numel() for spare in _SPARES.spares.values())
            keys = list(_SPARES.spares)
            for key in sorted(keys, key=lambda key: key in wanted):
                if held + nbytes <= SPARE_BYTES:
                    break
                evicted.append(_SPARES.spares.pop(key))
                held -= evicted[-1].numel()
        # The evicted spares are freed here, behind the lock.
        evicted.clear()
        try:
            _restore_spare(_SPARES, index, geometry, device)
        except torch.OutOfMemoryError:
            return
    finally:
        _MAKING.release()


def make_spares() -> None:
    """A spare for the workspace sizes in use, the newest first as far as
    the bound holds them, at the start of a ``cute_cuda_graph`` capture
    (``launch_caches.before_capture``). Only the missing ones are made, and
    only spares of other sizes make room for them: a capture that begins
    while every one of them waits fills nothing."""
    with _SPARES.lock:
        used = list(reversed(_USED))
    wanted: dict[tuple[int, tuple[int, int]], None] = {}
    room = SPARE_BYTES
    for index, nbytes in used:
        if nbytes <= room:
            wanted[(index, (nbytes, 1))] = None
            room -= nbytes
    for index, (nbytes, _one) in wanted:
        keep_spare(torch.device("cuda", index), nbytes, wanted)


before_capture(make_spares)


def _use(device: torch.device, nbytes: int) -> None:
    """Count ``nbytes`` on ``device`` among the sizes the next capture gets
    spares for, as the newest."""
    index = device.index
    if index is None or nbytes > SPARE_BYTES:
        # (A device without an index is no CUDA device: the stand-in of a
        # test's mocked launch, which no capture adopts a spare on.)
        return
    with _SPARES.lock:
        _USED[(index, nbytes)] = None
        _USED.move_to_end((index, nbytes))
        while len(_USED) > USED_SIZES:
            _USED.popitem(last=False)


def adopt_spare(device: torch.device, nbytes: int) -> torch.Tensor | None:
    """The zeroed spare of ``nbytes`` on ``device`` for a capture to own, or
    ``None``; its fill has completed."""
    with _SPARES.lock:
        return _SPARES.spares.pop((device.index, (nbytes, 1)), None)


def cached_exchange_workspace(
    cute_kernel: object,
    attribute: str,
    cache_key: tuple[object, ...],
    *,
    device: torch.device,
    nbytes: int,
    zero_from: int,
    limit: int,
) -> torch.Tensor:
    """A launcher-owned exchange workspace cached on ``cute_kernel`` under
    ``attribute`` per ``cache_key`` (which ends in the capture id): bytes
    from ``zero_from`` on are zeroed once at allocation; a captured graph's
    entry is tracked with the graph, eager entries are bounded by ``limit``.
    An eager entry is zeroed on its stream; a capture's entry is a spare,
    and zeroed inside the graph only where there is none. The size of an
    entry that was zeroed is one the next ``cute_cuda_graph`` capture gets a
    spare for.

    The threads that launch a kernel share the cache
    (``launch_caches.kept_for_launch`` says what that asks): of two that
    make an entry both get the one the cache keeps, and the graph of a
    capture owns its entry whichever thread launches.
    """
    cache = kernel_cache(cute_kernel, attribute)
    workspace = cache.get(cache_key)
    capture_id = cast("int | None", cache_key[-1])
    if workspace is not None and capture_id is None:
        return workspace
    if capture_id is None:
        workspace = cache.setdefault(
            cache_key, new_exchange_workspace(device, nbytes, zero_from)
        )
        drop_oldest(cache, limit, eager=True)
        _use(device, nbytes)
        return workspace
    if workspace is None:
        made = adopt_spare(device, nbytes)
        if made is None:
            made = new_exchange_workspace(device, nbytes, zero_from)
            _use(device, nbytes)
        workspace = cache.setdefault(cache_key, made)
    track_cuda_graph_cache_entry(
        cute_kernel, attribute, cache_key, workspace, (workspace,), capture_id
    )
    return workspace
