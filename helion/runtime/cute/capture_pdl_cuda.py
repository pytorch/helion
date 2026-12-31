"""Capture-only CUDA adapter for the audited PDL wait-mode kernel ABI.

CUDA bindings releases predating the v3 capture API omit dependency edge data,
so this adapter uses the versioned driver entry points directly. Importing it
does not load the driver or initialize CUDA. Unsupported queries leave the
captured kernel's default EARLY mode untouched.

The before/after whole-graph snapshots establish which node this launch added,
including concurrent submissions on other streams (a detached launch,
``cute_pdl_detach``, takes the snapshot before it alone: its node is the one
its side stream depends on, ``finish_detached_launch``). Their aggregate capture-time
cost is quadratic in graph size, bounded by MAX_GRAPH_NODES: a graph that holds
more nodes is not snapshotted, and a launch captured into it keeps EARLY. The
cost is paid by every capturing launch of a kernel with the capture contract,
which a proved paired attention kernel has by default and not only by opting
in, and never during graph replay or eager execution; avoiding it requires
another equally strong node-identity proof.

The driver class is also the loader of a lease on the captured graph
(``graph_lease``): it carries the user-object entry points, and the lease
reads the stream's capture through the snapshot's query
(``capture_identity``).

Two rules of the driver shape the reads and edits here. The arrays that a
stream's capture query lends are valid only until the next call on that
stream, which another thread can make: the capturing stream is therefore
asked for its capture's identity alone (``capture_identity``), and its
dependencies are read through streams of the adapter's own
(``CudaCaptureDriver.frontier``). And a graph object is not synchronized by
the driver: every query and edit of a graph that this module makes holds
``_GRAPH_LOCK``, so the adapters of two threads that capture into one
graph take turns.
"""

from __future__ import annotations

import ctypes
from dataclasses import dataclass
import functools
import threading
from typing import TYPE_CHECKING
from typing import Protocol
from typing import TypeVar
from typing import cast

from .capture_pdl import CaptureGuard
from .capture_pdl import CaptureKey
from .capture_pdl import Dependency
from .capture_pdl import DetachPlan
from .capture_pdl import Launch
from .capture_pdl import LaunchEffects
from .capture_pdl import WaitMode
from .capture_pdl import wait_mode_argument

# The driver's status for an argument out of range.
_CUDA_ERROR_INVALID_VALUE = 1

if TYPE_CHECKING:
    from collections.abc import Callable


@dataclass(frozen=True)
class _Side:
    """The streams and events of a detached launch, made by the adapter and
    kept for the process (``CudaCaptureDriver._side``): ``launch``, the
    stream the launch is enqueued on; ``probe``, a stream that only ever
    follows the capturing stream, to read what that depends on
    (``CudaCaptureDriver.frontier``); ``follows``, the event either of them
    joins the capture through; ``joined``, the event the capturing stream
    waits on behind the launch; and the ``pool`` the side belongs to: the
    id of its context and the priority of its launch stream."""

    pool: tuple[int, int]
    launch: int
    probe: int
    follows: int
    joined: int


# Held around every query and edit of a captured graph: CUDA leaves calls on
# one graph object to the caller to serialize, and each submitting thread
# has an adapter of its own.
_GRAPH_LOCK = threading.RLock()

# The sides of detached launches that no launch holds (``_Side``), by the id
# of their context and the priority of their launch stream; how many were
# made, and how many were dropped because they could not be used again
# (``CudaCaptureDriver._side``). The lock is held around these alone, never
# around a call of the driver.
_SIDES: dict[tuple[int, int], list[_Side]] = {}
_SIDES_MADE = [0]
_SIDES_DROPPED = [0]
_SIDES_LOCK = threading.Lock()


_Method = TypeVar("_Method", bound="Callable[..., object]")


def _graph_locked(method: _Method) -> _Method:
    """A method that queries or edits a captured graph, under
    ``_GRAPH_LOCK``."""

    @functools.wraps(method)
    def locked(*args: object, **kwargs: object) -> object:
        with _GRAPH_LOCK:
            return method(*args, **kwargs)

    return cast("_Method", locked)


@dataclass(frozen=True)
class CaptureSnapshot:
    key: CaptureKey
    nodes: frozenset[int]


class CaptureDriver(Protocol):
    def snapshot(self, stream: int) -> CaptureSnapshot | None: ...

    def kernel_dependencies(self, node: int) -> tuple[Dependency, ...] | None: ...

    def set_wait_mode(
        self, node: int, mode: int, parameter_sizes: tuple[int, ...]
    ) -> bool: ...

    def kernel_launch(self, node: int) -> tuple[int, int] | None: ...

    # What a detached launch needs (``begin_detached_launch``,
    # ``finish_detached_launch``).

    def stream_dependencies(
        self, stream: int, key: CaptureKey
    ) -> tuple[Dependency, ...] | None: ...

    def frontier(self, key: CaptureKey) -> tuple[int, ...] | None: ...

    def add_edges(
        self, graph: int, node: int, edges: tuple[Dependency, ...]
    ) -> bool: ...

    def remove_edges(
        self, graph: int, node: int, edges: tuple[Dependency, ...]
    ) -> bool: ...

    def side_begin(
        self, key: CaptureKey
    ) -> tuple[int, tuple[Dependency, ...]] | None: ...

    def side_end(self, key: CaptureKey, *, reusable: bool = True) -> None: ...

    def side_join(self, key: CaptureKey, side: int) -> bool: ...


def head_start(driver: CaptureDriver, node: int, predecessor: int, sms: int) -> int:
    """How many of ``node``'s first CTAs start beside ``predecessor``.

    ``node`` overlaps ``predecessor``, the one launch it depends on. Its
    kernel holds one SM per CTA and releases its dependents when every
    loader is nearly done, so a launch of the same kernel ahead of it still
    occupies one SM per CTA of its grid when this one starts: the SMs it
    left idle, of the launch device's ``sms``, take this launch's first CTAs
    at once, and every other CTA waits for an SM of the launch ahead. Any
    other predecessor may hold its SMs differently or release earlier, and
    gives no head start that could be told from here.
    """
    launched = driver.kernel_launch(node)
    ahead = driver.kernel_launch(predecessor)
    if launched is None or ahead is None or launched[0] != ahead[0]:
        return 0
    return max(0, sms - ahead[1])


@dataclass(frozen=True)
class DetachedLaunch:
    """A launch that is being captured on a stream of its own: the plan by
    which it leaves the launches it is independent of, and that stream."""

    plan: DetachPlan
    side: int


def begin_detached_launch(
    driver: CaptureDriver,
    guard: CaptureGuard,
    before: CaptureSnapshot,
    effects: LaunchEffects,
) -> DetachedLaunch | None:
    """Ahead of the enqueue of a launch that may leave the launches it is
    independent of (``cute_pdl_detach``): a stream of the adapter's own
    that has joined the capture behind the capturing stream, for the launch
    to be enqueued on, and the plan, made on the nodes that stream follows.
    None when there is nothing to leave or no such stream: the launch is
    then enqueued on the capturing stream as any other.

    The plan is made on the side stream's dependencies, not on a reading
    of the capturing stream's: those are the nodes the launch will be
    captured behind, and no other thread can change them.

    The capturing stream itself stays as it is until
    ``finish_detached_launch`` adds the launch to what it depends on."""
    begun = driver.side_begin(before.key)
    if begun is None:
        return None
    side, ahead = begun
    plan = guard.detach_plan(before.key, ahead, effects)
    if plan is None:
        driver.side_end(before.key)
        return None
    return DetachedLaunch(plan, side)


def finish_detached_launch(
    driver: CaptureDriver,
    before: CaptureSnapshot,
    detached: DetachedLaunch,
    *,
    leave: bool = True,
) -> int | None:
    """Behind the enqueue of a launch on ``detached.side``: its node, with
    the capturing stream depending on it, or None when the side stream
    captured nothing.

    1. The launch is the one node the side stream depends on now, a node
       the stream did not follow when it joined. Nothing but that stream
       can reach it.
    2. The capturing stream's dependencies are read once more
       (``CaptureDriver.frontier``). When they are the nodes the plan was
       made on, the launch gets the plan's edges and then loses those from
       the nodes it leaves (``DetachPlan.edges``; not with ``leave`` off,
       for an enqueue that raised). When another thread has changed them
       meanwhile (it captured a node on the stream, or made the stream
       wait on an event), the launch keeps the edges it was captured with
       and gets one from every node the stream depends on now: the order
       of a launch that is submitted to the stream at this point. Either
       edit is of a node that nothing follows yet, so it can close no
       cycle and take no order from anything.
    3. The capturing stream then depends on the launch and on everything
       it depended on before (``CaptureDriver.side_join``), the nodes the
       launch left among them: whatever it captures next follows them all.
       Its dependencies never shrink, so an event that another thread
       records on it, at any point of this, covers everything submitted to
       it until then.
    4. The capturing stream's dependencies are read a last time: they have
       to be those of step 2 and the launch (less any of step 2 that the
       launch follows itself, should the driver drop what a new
       dependency implies). Anything else means that another thread
       captured a node on the stream, or added an event wait to it,
       between the readings of steps 2 and 4 (an event it records there
       changes nothing). What it submitted ahead of the join is ordered
       with the launch in neither direction; a node it captured behind
       the join follows the launch, but an event wait there cannot be told
       from one ahead of the join, so the check takes neither.

    A capture that cannot be brought into the order of a stream (a step
    that cannot be read or fails, the check of step 4) raises: its graph
    must not be replayed, and the side does not go back into the pool. A
    step of 2 that fails before any edge changed leaves the launch behind
    more than it needs."""
    key = before.key

    def discard(what: str) -> RuntimeError:
        driver.side_end(key, reusable=False)
        return RuntimeError(what + "; the capture must be discarded")

    plan = detached.plan
    captured = driver.stream_dependencies(detached.side, key)
    nodes = None if captured is None else tuple(d.node for d in captured)
    node = None
    edges = None
    if nodes is not None and len(nodes) == 1:
        (candidate,) = nodes
        if candidate not in before.nodes and candidate not in plan.ahead:
            edges = driver.kernel_dependencies(candidate)
            if edges is not None:
                node = candidate
    frontier = driver.frontier(key)
    ordered = frontier is not None
    if node is not None and edges is not None and frontier is not None:
        if set(frontier) == set(plan.ahead):
            change = plan.edges(edges) if leave else None
            if change is not None:
                removed, added = change
                if driver.add_edges(key.graph, node, added):
                    driver.remove_edges(key.graph, node, removed)
        else:
            behind = {edge.node for edge in edges}
            ordered = driver.add_edges(
                key.graph,
                node,
                tuple(Dependency(other) for other in frontier if other not in behind),
            )
    if not driver.side_join(key, detached.side):
        raise discard(
            "a detached CUDA graph launch could not be joined to its capturing stream"
        )
    if nodes is None or frontier is None:
        raise discard("the capture of a detached CUDA graph launch could not be read")
    if node is None:
        if set(nodes) == set(plan.ahead):
            # Nothing was captured on the side stream.
            driver.side_end(key)
            return None
        raise discard(
            "a detached CUDA graph launch captured other than one kernel node"
        )
    after = driver.frontier(key)
    parents = driver.kernel_dependencies(node)
    if (
        not ordered
        or after is None
        or parents is None
        or node not in after
        or not set(after) <= {*frontier, node}
        or not set(frontier) - set(after) <= {edge.node for edge in parents}
    ):
        raise discard(
            "another thread changed the capturing stream while a detached CUDA "
            "graph launch joined it"
        )
    driver.side_end(key)
    return node


def finish_capture_launch(
    driver: CaptureDriver,
    guard: CaptureGuard,
    before: CaptureSnapshot,
    effects: LaunchEffects,
    parameter_sizes: tuple[int, ...],
    *,
    head_start_sms: int = 0,
    detached: DetachedLaunch | None = None,
    detachable: bool = False,
    anchors: bool = True,
) -> WaitMode:
    """Patch only a uniquely identified new kernel; otherwise retain EARLY.

    The caller's warmed, audited wrapper enqueues exactly one kernel, with a
    final dynamic wait-mode parameter of 4 or 8 bytes (an Int32, or the
    Int64 a launch passes a Python integer as) initialized to zero. Comparing the
    whole graph's node sets also detects concurrent submissions to other streams
    in this capture. No decision relies on a pre-enqueue stream-tail snapshot.

    ``head_start_sms`` is the launch device's SM count for a kernel that
    reads its head start from the argument (``head_start``), else zero: the
    argument is then the mode alone.

    A launch that was enqueued on a stream of its own (``detached``:
    ``begin_detached_launch``) is first brought back behind the capturing
    stream (``finish_detached_launch``); its mode is decided on the
    dependencies its node has then. ``detachable`` says that ``effects``
    hold every storage the kernel may read or write and that the kernel does
    nothing else an observer could tell the order of, so that a later launch
    may leave this one: the guard then keeps the effects with the node's
    dependencies.

    With ``anchors`` off the guard keeps no record of the launch, so the
    launch behind it waits for it at entry: a kernel that does more than
    load and store (an atomic that acquires what another stream releases)
    can order its successors by more than the storages it writes.
    """
    if detached is not None:
        found = finish_detached_launch(driver, before, detached)
        if found is None:
            return WaitMode.EARLY
        node = found
    else:
        after = driver.snapshot(before.key.stream)
        if after is None or after.key != before.key or not before.nodes <= after.nodes:
            return WaitMode.EARLY
        added = after.nodes - before.nodes
        if len(added) != 1:
            return WaitMode.EARLY
        (node,) = added
    dependencies = driver.kernel_dependencies(node)
    if dependencies is None:
        return WaitMode.EARLY
    decision = guard.decide(before.key, node, dependencies, effects)
    if decision.mode == WaitMode.BEFORE_WRITES:
        argument = wait_mode_argument(decision.mode)
        if head_start_sms > 0:
            # The proof took exactly one dependency, a tracked launch.
            (dependency,) = dependencies
            argument = wait_mode_argument(
                decision.mode,
                head_start(driver, node, dependency.node, head_start_sms),
            )
        if not driver.set_wait_mode(node, argument, parameter_sizes):
            # Never install proof state for a failed or unavailable ABI patch.
            return WaitMode.EARLY
    if anchors:
        guard.record(
            before.key,
            node,
            decision,
            Launch.of(effects, dependencies) if detachable else None,
        )
    return decision.mode


class _Edge(ctypes.Structure):
    _fields_ = [
        ("from_port", ctypes.c_ubyte),
        ("to_port", ctypes.c_ubyte),
        ("kind", ctypes.c_ubyte),
        ("reserved", ctypes.c_ubyte * 5),
    ]


class _KernelParams(ctypes.Structure):
    # CUDA_KERNEL_NODE_PARAMS_v2, including the library-kernel/context fields.
    _fields_ = [
        ("func", ctypes.c_void_p),
        ("grid_x", ctypes.c_uint),
        ("grid_y", ctypes.c_uint),
        ("grid_z", ctypes.c_uint),
        ("block_x", ctypes.c_uint),
        ("block_y", ctypes.c_uint),
        ("block_z", ctypes.c_uint),
        ("shared_bytes", ctypes.c_uint),
        ("parameters", ctypes.POINTER(ctypes.c_void_p)),
        ("extra", ctypes.POINTER(ctypes.c_void_p)),
        ("kernel", ctypes.c_void_p),
        ("context", ctypes.c_void_p),
    ]


class CudaCaptureDriver:
    """Versioned CUDA calls, constructed only on an initialized CUDA path."""

    MAX_GRAPH_NODES = 4096
    # How many sides the process makes (one serves every launch that is
    # detached while no other is, in its context and at its priority), and
    # how many it may find unusable (``_side``) before it makes no more.
    MAX_SIDES = 64
    MAX_DROPPED_SIDES = 8

    def __init__(self) -> None:
        # The sides this thread's detached launches hold, by context and
        # capturing stream (``side_begin`` to ``side_end``).
        self.sides: dict[tuple[int, int], _Side] = {}
        self.library = ctypes.CDLL("libcuda.so.1")
        signatures = {
            "cuCtxGetCurrent": [ctypes.POINTER(ctypes.c_void_p)],
            "cuStreamGetCaptureInfo_v3": [
                ctypes.c_void_p,
                ctypes.POINTER(ctypes.c_int),
                ctypes.POINTER(ctypes.c_uint64),
                ctypes.POINTER(ctypes.c_void_p),
                ctypes.POINTER(ctypes.POINTER(ctypes.c_void_p)),
                ctypes.POINTER(ctypes.POINTER(_Edge)),
                ctypes.POINTER(ctypes.c_size_t),
            ],
            "cuGraphGetNodes": [
                ctypes.c_void_p,
                ctypes.POINTER(ctypes.c_void_p),
                ctypes.POINTER(ctypes.c_size_t),
            ],
            "cuGraphNodeGetType": [ctypes.c_void_p, ctypes.POINTER(ctypes.c_int)],
            "cuGraphNodeGetDependencies_v2": [
                ctypes.c_void_p,
                ctypes.POINTER(ctypes.c_void_p),
                ctypes.POINTER(_Edge),
                ctypes.POINTER(ctypes.c_size_t),
            ],
            "cuGraphKernelNodeGetParams_v2": [
                ctypes.c_void_p,
                ctypes.POINTER(_KernelParams),
            ],
            "cuGraphKernelNodeSetParams_v2": [
                ctypes.c_void_p,
                ctypes.POINTER(_KernelParams),
            ],
            # A launch that leaves the launches it does not depend on
            # (``finish_detached_launch``): the edges of its node, the
            # dependencies of its side stream, and the events by which that
            # stream and the capturing one join each other.
            "cuGraphAddDependencies_v2": [
                ctypes.c_void_p,
                ctypes.POINTER(ctypes.c_void_p),
                ctypes.POINTER(ctypes.c_void_p),
                ctypes.POINTER(_Edge),
                ctypes.c_size_t,
            ],
            "cuGraphRemoveDependencies_v2": [
                ctypes.c_void_p,
                ctypes.POINTER(ctypes.c_void_p),
                ctypes.POINTER(ctypes.c_void_p),
                ctypes.POINTER(_Edge),
                ctypes.c_size_t,
            ],
            "cuStreamUpdateCaptureDependencies_v2": [
                ctypes.c_void_p,
                ctypes.POINTER(ctypes.c_void_p),
                ctypes.POINTER(_Edge),
                ctypes.c_size_t,
                ctypes.c_uint,
            ],
            "cuEventCreate": [ctypes.POINTER(ctypes.c_void_p), ctypes.c_uint],
            "cuEventRecord": [ctypes.c_void_p, ctypes.c_void_p],
            "cuStreamWaitEvent": [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_uint],
            # The side streams themselves (``_create_side``, ``_side``).
            "cuStreamGetCtx": [ctypes.c_void_p, ctypes.POINTER(ctypes.c_void_p)],
            "cuStreamGetPriority": [ctypes.c_void_p, ctypes.POINTER(ctypes.c_int)],
            "cuStreamCreateWithPriority": [
                ctypes.POINTER(ctypes.c_void_p),
                ctypes.c_uint,
                ctypes.c_int,
            ],
            "cuStreamDestroy_v2": [ctypes.c_void_p],
            "cuEventDestroy_v2": [ctypes.c_void_p],
            "cuCtxGetId": [ctypes.c_void_p, ctypes.POINTER(ctypes.c_ulonglong)],
            "cuKernelGetFunction": [ctypes.POINTER(ctypes.c_void_p), ctypes.c_void_p],
            "cuFuncGetParamInfo": [
                ctypes.c_void_p,
                ctypes.c_size_t,
                ctypes.POINTER(ctypes.c_size_t),
                ctypes.POINTER(ctypes.c_size_t),
            ],
            # A user object and its reference on a graph (``graph_lease``).
            "cuUserObjectCreate": [
                ctypes.POINTER(ctypes.c_void_p),
                ctypes.c_void_p,
                ctypes.c_void_p,
                ctypes.c_uint,
                ctypes.c_uint,
            ],
            "cuGraphRetainUserObject": [
                ctypes.c_void_p,
                ctypes.c_void_p,
                ctypes.c_uint,
                ctypes.c_uint,
            ],
            "cuUserObjectRelease": [ctypes.c_void_p, ctypes.c_uint],
            # A stream outside PyTorch's pool, and the calling thread's
            # capture interaction mode (``paged_partition``).
            "cuStreamCreate": [ctypes.POINTER(ctypes.c_void_p), ctypes.c_uint],
            "cuThreadExchangeStreamCaptureMode": [ctypes.POINTER(ctypes.c_int)],
        }
        for name, arguments in signatures.items():
            function = getattr(self.library, name)
            function.argtypes = arguments
            function.restype = ctypes.c_int

    def stream_capture(
        self, stream: int
    ) -> tuple[int, int, tuple[Dependency, ...]] | None:
        """The capture ``stream`` is in: its id, the graph it captures into
        and what the next node captured on the stream will depend on. None
        when the stream captures no graph.

        For a stream that only this thread submits to (a stream of the
        adapter's own: ``stream_dependencies``): the driver lends the
        arrays until the next call on the stream. The capturing stream is
        asked for ``capture_identity`` instead. The query takes the edge
        data with the dependencies, so it is not the lossy one the driver
        refuses when a dependency carries edge data.
        """
        status = ctypes.c_int()
        capture_id = ctypes.c_uint64()
        graph = ctypes.c_void_p()
        dependencies = ctypes.POINTER(ctypes.c_void_p)()
        edges = ctypes.POINTER(_Edge)()
        count = ctypes.c_size_t()
        result = self.library.cuStreamGetCaptureInfo_v3(
            stream,
            ctypes.byref(status),
            ctypes.byref(capture_id),
            ctypes.byref(graph),
            ctypes.byref(dependencies),
            ctypes.byref(edges),
            ctypes.byref(count),
        )
        if result or status.value != 1 or not graph.value:
            return None
        # CaptureInfo's borrowed arrays expire at the next stream API. Copy
        # them out immediately; actual-node edges are read anew after
        # enqueue, so these borrowed addresses are never retained.
        return (
            capture_id.value,
            graph.value,
            tuple(
                Dependency(
                    dependencies[index],
                    edges[index].from_port,
                    edges[index].to_port,
                    edges[index].kind,
                    bytes(edges[index].reserved),
                )
                for index in range(count.value)
            ),
        )

    def capture_identity(self, stream: int) -> tuple[int, int] | None:
        """``(capture id, graph)`` of the capture ``stream`` is in, None
        when it captures no graph.

        The capture query of the launch guard (``snapshot``) and of a lease
        on the graph (``graph_lease``). It asks for no dependency array:
        those the driver lends only until the next call on the stream,
        which another thread may make, and the edges of a launch are read
        from its own node once it is captured (``kernel_dependencies``)."""
        state = self._capture_state(stream)
        if state is None or state[0] != 1 or not state[2]:
            return None
        return state[1], state[2]

    def snapshot(self, stream: int) -> CaptureSnapshot | None:
        context = ctypes.c_void_p()
        if self.library.cuCtxGetCurrent(ctypes.byref(context)) or not context.value:
            return None
        capture = self.capture_identity(stream)
        if capture is None:
            return None
        capture_id, graph = capture
        count = ctypes.c_size_t()
        with _GRAPH_LOCK:
            if self.library.cuGraphGetNodes(graph, None, ctypes.byref(count)):
                return None
            if count.value > self.MAX_GRAPH_NODES:
                return None
            nodes = (ctypes.c_void_p * count.value)()
            capacity = count.value
            if capacity:
                if self.library.cuGraphGetNodes(graph, nodes, ctypes.byref(count)):
                    return None
                if count.value > capacity:
                    return None
        return CaptureSnapshot(
            CaptureKey(
                context.value,
                threading.get_ident(),
                stream,
                capture_id,
                graph,
            ),
            frozenset(node for node in nodes[: count.value] if node is not None),
        )

    @_graph_locked
    def kernel_dependencies(self, node: int) -> tuple[Dependency, ...] | None:
        kind = ctypes.c_int()
        if self.library.cuGraphNodeGetType(node, ctypes.byref(kind)) or kind.value != 0:
            return None
        count = ctypes.c_size_t()
        if self.library.cuGraphNodeGetDependencies_v2(
            node, None, None, ctypes.byref(count)
        ):
            return None
        if count.value > self.MAX_GRAPH_NODES:
            return None
        if count.value == 0:
            return ()
        dependencies = (ctypes.c_void_p * count.value)()
        edges = (_Edge * count.value)()
        capacity = count.value
        if (
            self.library.cuGraphNodeGetDependencies_v2(
                node, dependencies, edges, ctypes.byref(count)
            )
            or count.value > capacity
        ):
            return None
        return tuple(
            Dependency(
                dependencies[index],
                edges[index].from_port,
                edges[index].to_port,
                edges[index].kind,
                bytes(edges[index].reserved),
            )
            for index in range(count.value)
        )

    def stream_dependencies(
        self, stream: int, key: CaptureKey
    ) -> tuple[Dependency, ...] | None:
        """What the next node captured on ``stream`` will depend on, None
        unless the stream captures into ``key``'s graph, as part of the
        same capture. For a stream of the adapter's own (``_Side``): the
        driver keeps the arrays of this query until the next call on the
        stream, which only this thread makes."""
        capture = self.stream_capture(stream)
        if capture is None or capture[:2] != (key.capture_id, key.graph):
            return None
        return capture[2]

    @_graph_locked
    def _edit_edges(
        self, edit: str, graph: int, node: int, edges: tuple[Dependency, ...]
    ) -> bool:
        if not edges:
            return True
        count = len(edges)
        sources = (ctypes.c_void_p * count)(*(edge.node for edge in edges))
        targets = (ctypes.c_void_p * count)(*([node] * count))
        data = (_Edge * count)(
            *(_Edge(edge.from_port, edge.to_port, edge.kind) for edge in edges)
        )
        return not getattr(self.library, edit)(graph, sources, targets, data, count)

    def add_edges(self, graph: int, node: int, edges: tuple[Dependency, ...]) -> bool:
        """Give ``node`` the incoming ``edges``."""
        return self._edit_edges("cuGraphAddDependencies_v2", graph, node, edges)

    def remove_edges(
        self, graph: int, node: int, edges: tuple[Dependency, ...]
    ) -> bool:
        return self._edit_edges("cuGraphRemoveDependencies_v2", graph, node, edges)

    def _clear_dependencies(self, stream: int) -> bool:
        # CU_STREAM_SET_CAPTURE_DEPENDENCIES with no node.
        return not self.library.cuStreamUpdateCaptureDependencies_v2(
            stream, None, None, 0, 1
        )

    def _capture_state(self, stream: int) -> tuple[int, int, int] | None:
        """``(status, capture id, graph)`` of ``stream``: status 0 when it
        captures nothing, 1 when it captures into the graph."""
        status = ctypes.c_int()
        capture_id = ctypes.c_uint64()
        graph = ctypes.c_void_p()
        if self.library.cuStreamGetCaptureInfo_v3(
            stream,
            ctypes.byref(status),
            ctypes.byref(capture_id),
            ctypes.byref(graph),
            None,
            None,
            None,
        ):
            return None
        return status.value, capture_id.value, graph.value or 0

    def _stream_priority(self, key: CaptureKey) -> int | None:
        """The priority of the capturing stream ``key.stream``, None unless
        it is a stream of the current context, ``key.context``."""
        context = ctypes.c_void_p()
        priority = ctypes.c_int()
        if (
            self.library.cuStreamGetCtx(key.stream, ctypes.byref(context))
            or context.value != key.context
            or self.library.cuStreamGetPriority(key.stream, ctypes.byref(priority))
        ):
            return None
        return priority.value

    def _create_side(self, pool: tuple[int, int]) -> _Side | None:
        """Two streams and two events in the current context, for the pool
        ``(context id, priority)``. The launch stream takes that priority:
        a captured node keeps the priority of the stream it was captured
        on. What was made of a side that is not complete is destroyed at
        once."""
        launch, probe = ctypes.c_void_p(), ctypes.c_void_p()
        follows, joined = ctypes.c_void_p(), ctypes.c_void_p()
        # CU_STREAM_NON_BLOCKING; CU_EVENT_DISABLE_TIMING
        failed = (
            self.library.cuStreamCreateWithPriority(ctypes.byref(launch), 1, pool[1])
            or self.library.cuStreamCreate(ctypes.byref(probe), 1)
            or self.library.cuEventCreate(ctypes.byref(follows), 2)
            or self.library.cuEventCreate(ctypes.byref(joined), 2)
        )
        side = _Side(
            pool,
            launch.value or 0,
            probe.value or 0,
            follows.value or 0,
            joined.value or 0,
        )
        if failed or not (side.launch and side.probe and side.follows and side.joined):
            for stream in (side.launch, side.probe):
                if stream:
                    self.library.cuStreamDestroy_v2(stream)
            for event in (side.follows, side.joined):
                if event:
                    self.library.cuEventDestroy_v2(event)
            return None
        return side

    def _usable(self, side: _Side, key: CaptureKey) -> bool | None:
        """Whether both streams of ``side`` can join ``key``'s capture now:
        each captures nothing, or captures into it and was left with
        nothing to depend on. None when one of them sits in another capture
        that is active, which may be a capture of another thread that has
        not ended yet: such a side is neither usable nor lost."""
        usable: bool | None = True
        for stream in (side.launch, side.probe):
            state = self._capture_state(stream)
            if state is None or state[0] not in (0, 1):
                return False
            if state[0] == 1 and state[1:] != (key.capture_id, key.graph):
                usable = None
            elif state[0] == 1 and not self._clear_dependencies(stream):
                return False
        return usable

    def _side(self, key: CaptureKey) -> _Side | None:
        """A side for one detached launch on the capturing stream
        ``key.stream``, both of its streams ready to join ``key``'s capture
        (``_usable``); None when there is none, and the launch then stays
        on the capturing stream.

        Sides are the process's (``_SIDES``): a thread takes one out of the
        pool of the current context and the capturing stream's priority for
        the length of one launch, so no other thread enqueues on its
        streams meanwhile, and puts it back (``side_end``). A pool is named
        by the context's id, which CUDA never gives to another context, so
        a side is only ever used in the context it was made in.

        A side stays joined to the capture of its last launch until that
        capture ends. One that sits in another capture than ``key``'s is
        left in the pool for that capture's launches (or for good, if the
        capture was abandoned without being ended), and another is taken
        or made. A side that cannot come back (its capture is invalidated,
        a stream cannot be emptied or asked) is dropped, with its streams;
        after ``MAX_DROPPED_SIDES`` of those, and at ``MAX_SIDES`` made, no
        side is made any more."""
        priority = self._stream_priority(key)
        identity = ctypes.c_ulonglong()
        if priority is None or self.library.cuCtxGetId(
            key.context, ctypes.byref(identity)
        ):
            return None
        pool = (identity.value, priority)
        elsewhere: list[_Side] = []
        found = None
        try:
            while found is None:
                with _SIDES_LOCK:
                    free = _SIDES.get(pool)
                    side = free.pop() if free else None
                    make = (
                        side is None
                        and _SIDES_MADE[0] < self.MAX_SIDES
                        and _SIDES_DROPPED[0] < self.MAX_DROPPED_SIDES
                    )
                    if make:
                        # (reserved here: two threads do not both make the
                        # last)
                        _SIDES_MADE[0] += 1
                if side is None:
                    if not make:
                        break
                    try:
                        found = self._create_side(pool)
                    finally:
                        if found is None:
                            with _SIDES_LOCK:
                                _SIDES_MADE[0] -= 1
                    if found is None:
                        break
                    continue
                usable = self._usable(side, key)
                if usable:
                    found = side
                elif usable is None:
                    elsewhere.append(side)
                else:
                    with _SIDES_LOCK:
                        _SIDES_DROPPED[0] += 1
        finally:
            # (also when the search is interrupted)
            if elsewhere:
                with _SIDES_LOCK:
                    _SIDES.setdefault(pool, []).extend(elsewhere)
        return found

    def _follow(
        self, key: CaptureKey, side: _Side, stream: int
    ) -> tuple[Dependency, ...] | None:
        """Make ``stream`` (of ``side``, with nothing to depend on) follow
        what the capturing stream depends on now, and return those
        dependencies as the stream then holds them.

        An event recorded on the capturing stream holds its dependencies
        at that moment (the driver takes them in that one call), and the
        stream that waits on the event joins the capture behind them. The
        capturing stream is not changed, and what is read is the side
        stream's own."""
        if self.library.cuEventRecord(side.follows, key.stream):
            return None
        if self.library.cuStreamWaitEvent(stream, side.follows, 0):
            return None
        return self.stream_dependencies(stream, key)

    def side_begin(self, key: CaptureKey) -> tuple[int, tuple[Dependency, ...]] | None:
        """A stream that captures into ``key``'s graph behind what
        ``key.stream`` depends on now, for one launch of this thread, and
        those dependencies; None when there is none. The stream is this
        thread's until ``side_end``."""
        slot = (key.context, key.stream)
        # (a launch that was not brought back holds no side: every path of
        # ``finish_detached_launch`` ends it)
        self.side_end(key, reusable=False)
        side = self._side(key)
        if side is None:
            return None
        self.sides[slot] = side
        ahead = self._follow(key, side, side.launch)
        if ahead is None:
            # (a stream that waited on an event of a capturing stream that
            # depends on nothing yet may not have joined the capture: the
            # side goes back as it is found)
            self.side_end(key)
            return None
        return side.launch, ahead

    def side_end(self, key: CaptureKey, *, reusable: bool = True) -> None:
        """Put the side of this thread's launch on ``key.stream`` back into
        its pool, with nothing left for its streams to depend on. A side
        that cannot be left so, or that is not ``reusable`` (its launch
        could not be brought back), is dropped."""
        side = self.sides.pop((key.context, key.stream), None)
        if side is None:
            return
        # (a stream that never joined the capture, as the probe of a launch
        # with nothing to leave, has nothing to clear)
        reusable = reusable and bool(self._usable(side, key))
        with _SIDES_LOCK:
            if reusable:
                _SIDES.setdefault(side.pool, []).append(side)
            else:
                _SIDES_DROPPED[0] += 1

    def frontier(self, key: CaptureKey) -> tuple[int, ...] | None:
        """The nodes ``key.stream`` depends on now, read through the probe
        stream of this thread's side (``_follow``), which is then left with
        nothing to depend on. None when they cannot be read."""
        side = self.sides.get((key.context, key.stream))
        if side is None:
            return None
        ahead = self._follow(key, side, side.probe)
        if not self._clear_dependencies(side.probe) or ahead is None:
            return None
        return tuple(dependency.node for dependency in ahead)

    def side_join(self, key: CaptureKey, side: int) -> bool:
        """Make ``key.stream`` depend on what ``side`` captured, beside what
        it depends on already, and leave ``side`` with nothing to depend on
        (it then holds no node of the capture when that ends). False when
        the capturing stream could not be made to depend on it."""
        entry = self.sides.get((key.context, key.stream))
        if entry is None or entry.launch != side:
            return False
        if self.library.cuEventRecord(entry.joined, side):
            return False
        if self.library.cuStreamWaitEvent(key.stream, entry.joined, 0):
            return False
        self._clear_dependencies(side)
        return True

    @_graph_locked
    def retain_user_object(self, graph: int, holder: ctypes.c_void_p) -> bool:
        """Have ``graph`` keep the user object ``holder``, whose one
        reference it takes over (``graph_lease``); False when CUDA refuses."""
        # One reference, CU_GRAPH_USER_OBJECT_MOVE.
        return not self.library.cuGraphRetainUserObject(graph, holder, 1, 1)

    @_graph_locked
    def kernel_launch(self, node: int) -> tuple[int, int] | None:
        """The function a kernel node launches and its grid's CTA count."""
        kind = ctypes.c_int()
        if self.library.cuGraphNodeGetType(node, ctypes.byref(kind)) or kind.value != 0:
            return None
        params = _KernelParams()
        if self.library.cuGraphKernelNodeGetParams_v2(node, ctypes.byref(params)):
            return None
        function = params.func or params.kernel
        if not function:
            return None
        return function, params.grid_x * params.grid_y * params.grid_z

    def _kept_parameter_sizes(
        self, function: ctypes.c_void_p, declared: tuple[int, ...]
    ) -> tuple[int, ...] | None:
        """The sizes of the parameters ``function`` takes, when they are the
        ``declared`` ones less some that the kernel never reads.

        CuTe DSL 4.9.0 compiles a kernel without the arguments its body does
        not read (a tensor that only its TensorMap addresses, for one) and
        keeps the others in their order; 4.8.1 keeps them all. The last
        parameter is the wait mode when it is the 4-byte one behind a
        TensorMap: no other argument follows a map. A parameter past the
        declared ones, or one out of their order, leaves no proof.

        ``cuKernelGetParamCount`` is newer than the drivers this runs on, so
        the end of the list is the first index that the driver calls invalid.
        Any other failure, such as one of earlier work that surfaces here, ends
        nothing and proves nothing. The query reads the function's own metadata
        and submits nothing: a capture that is underway stays valid.
        """
        kept: list[int] = []
        remaining = iter(declared)
        while len(kept) <= len(declared):
            offset, size = ctypes.c_size_t(), ctypes.c_size_t()
            status = self.library.cuFuncGetParamInfo(
                function, len(kept), ctypes.byref(offset), ctypes.byref(size)
            )
            if status == _CUDA_ERROR_INVALID_VALUE:
                break
            if status or size.value not in remaining:
                return None
            kept.append(size.value)
        if len(kept) < 2 or kept[-2:] != list(declared[-2:]):
            return None
        return tuple(kept)

    @_graph_locked
    def set_wait_mode(
        self, node: int, mode: int, parameter_sizes: tuple[int, ...]
    ) -> bool:
        # The warmed wrapper schema and compiler's final argument contract
        # supply the declared ABI.
        # The mode is the last parameter: the paired kernel's Int32, or the
        # Int64 a launch passes a Python integer as (the wait mode of a
        # deferred dependency wait).
        if not parameter_sizes or parameter_sizes[-1] not in (4, 8):
            return False
        mode_type = ctypes.c_int32 if parameter_sizes[-1] == 4 else ctypes.c_int64
        params = _KernelParams()
        if self.library.cuGraphKernelNodeGetParams_v2(node, ctypes.byref(params)):
            return False
        function = ctypes.c_void_p(params.func)
        if not function.value:
            if not params.kernel or self.library.cuKernelGetFunction(
                ctypes.byref(function), params.kernel
            ):
                return False
        sizes = self._kept_parameter_sizes(function, parameter_sizes)
        # An 8-byte mode has the size of a pointer and of any other integer: where
        # the kernel lost a parameter, the sizes do not say that its last one is
        # the mode, and the node keeps the wait it has.
        if sizes is None or (parameter_sizes[-1] == 8 and sizes != parameter_sizes):
            return False
        mode_value = mode_type(mode)
        if params.parameters:
            pointers = tuple(params.parameters[: len(sizes)])
            if any(pointer is None for pointer in pointers) or params.extra:
                return False
            if mode_type.from_address(pointers[-1]).value != 0:
                return False
            # GetParams' arrays AND argument bytes belong to the node and expire
            # when SetParams modifies it. Copy both levels before that call.
            values = [
                ctypes.create_string_buffer(ctypes.string_at(pointer, size), size)
                for pointer, size in zip(pointers, sizes, strict=True)
            ]
            ctypes.memmove(
                values[-1], ctypes.byref(mode_value), ctypes.sizeof(mode_type)
            )
            copied = (ctypes.c_void_p * len(values))(
                *(ctypes.addressof(value) for value in values)
            )
            params.parameters = copied
            result = self.library.cuGraphKernelNodeSetParams_v2(
                node, ctypes.byref(params)
            )
            if result:
                # An actual mutation failure cannot be silently treated as a
                # proved EARLY node: abort the capture instead of replaying it.
                raise RuntimeError(f"CUDA graph wait-mode update failed: {result}")
            return True
        # This adapter declines packed launch buffers. The capture
        # remains correct with its original mode; add this ABI only with a
        # separate byte-layout proof if the installed CuTe uses it.
        return False
