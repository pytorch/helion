"""Proof state for capture-time programmatic dependency overlap.

This module is deliberately independent of CUDA and tensors.  The adapter must
start every captured launch with its ordinary dependency wait, inspect the
*actual* kernel node and incoming edges, and only then replace that node's
runtime wait-mode argument.  Selecting a mode before enqueue is insufficient:
another submitting thread could insert a producer after the dependency query.

The captured graph's topology and parameter addresses must remain immutable
after this proof.  Replaying it with changed tensor contents is supported;
external graph surgery or parameter-address replacement is outside the proof.

A launch may also be detached from the launches ahead of it
(``CaptureGuard.detach_plan``): the stream orders a captured kernel behind
the kernel launched before it, also where the two touch no common storage,
and the kernel then depends, in the graph, on the nearest launches it does
conflict with instead.  The adapter captures such a launch on a stream of
its own that joins the capture behind the capturing stream, moves the
launch's incoming edges while nothing else can reach its node, and then
makes the capturing stream depend on the launch as well as on what it
depended on before (``capture_pdl_cuda.finish_detached_launch``).  The
capturing stream's dependencies only ever grow, so an event another thread
records on it at any moment covers everything submitted until then, and a
launch during whose capture another thread changed that stream is ordered
behind what the stream depends on by then, or the capture raises.

Two launches are independent by the allocations of their tensors
(``StorageRange``): distinct address ranges are taken for distinct memory,
as the proof of the wait modes takes them.  A storage that is mapped at two
addresses (one physical allocation mapped twice, the unicast and multicast
views of a symmetric allocation) is outside the proof; with the detachment
that also means two writers of it may run in either order.
"""

from __future__ import annotations

from collections import OrderedDict
from dataclasses import dataclass
from enum import IntEnum


class WaitMode(IntEnum):
    EARLY = 0
    BEFORE_WRITES = 1


# The kernel's wait-mode argument holds the mode in its low byte. A kernel
# that asks for it (the boundary prefetch of a one-wave paired attention
# grid) also gets, above that byte, its head start: how many of the launch's
# first CTAs start on SMs the launch ahead left idle, while the others wait
# for its SMs. That is a scheduling hint and no part of the proof: the mode
# alone says what the kernel may read, and any nonzero argument is
# ``BEFORE_WRITES``. Device code shifts by the same constant
# (``_paged_attention_prefetch.HEAD_START_SHIFT``).
WAIT_MODE_HEAD_START_SHIFT = 8
# A paired CTA holds an SM, so a head start is below the SM count.
WAIT_MODE_HEAD_START_LIMIT = 1 << 16


def wait_mode_argument(mode: WaitMode, head_start: int = 0) -> int:
    """The Int32 a launch gets for ``mode`` and ``head_start`` CTAs.

    Only a launch that reads ahead of its predecessor has a head start, so
    an early launch's argument stays zero.
    """
    if mode != WaitMode.BEFORE_WRITES:
        return int(mode)
    head_start = max(0, min(head_start, WAIT_MODE_HEAD_START_LIMIT - 1))
    return int(mode) | head_start << WAIT_MODE_HEAD_START_SHIFT


@dataclass(frozen=True, order=True)
class StorageRange:
    """A conservative allocation-byte interval on one CUDA device/context."""

    device: int
    begin: int
    end: int

    def __post_init__(self) -> None:
        if self.device < 0 or self.begin < 0 or self.end < self.begin:
            raise ValueError("invalid storage interval")

    def overlaps(self, other: StorageRange) -> bool:
        return (
            self.device == other.device
            and self.begin < other.end
            and other.begin < self.end
            and self.begin != self.end
            and other.begin != other.end
        )


def storage_union(ranges: tuple[StorageRange, ...]) -> tuple[StorageRange, ...]:
    result: list[StorageRange] = []
    for interval in sorted(ranges):
        if interval.begin == interval.end:
            continue
        if (
            result
            and result[-1].device == interval.device
            and result[-1].end >= interval.begin
        ):
            previous = result.pop()
            interval = StorageRange(
                previous.device, previous.begin, max(previous.end, interval.end)
            )
        result.append(interval)
    return tuple(result)


@dataclass(frozen=True)
class LaunchEffects:
    """Complete effects of one audited kernel, including every hidden buffer.

    Reads are the accesses that may precede the dependency wait in late mode;
    they include scalar preludes and descriptor-backed accesses. Writes include
    all stores and atomics, even conditionally executed or zero-trip epilogues.
    A buffer the kernel also reads, but only behind that wait (the launch
    workspace of a balanced paged-attention partition), is listed with the
    writes alone: its reads cannot observe a predecessor's pending write.
    An unknown effect or a wrapper that performs another enqueue must not create
    this record. The kernel contract waits before *every* global write in late
    mode, and its all-CTA trigger follows the dependency wait in early mode.
    """

    reads: tuple[StorageRange, ...]
    writes: tuple[StorageRange, ...]


@dataclass(frozen=True)
class CaptureKey:
    """CUDA context, submitting thread, stream, capture ID and graph handle."""

    context: int
    thread: int
    stream: int
    capture_id: int
    graph: int


@dataclass(frozen=True)
class Dependency:
    node: int
    from_port: int = 0
    to_port: int = 0
    kind: int = 0
    reserved: bytes = b"\0" * 5

    def supported(self) -> bool:
        # CUDA's launch-order port is intentionally absent. It does not provide
        # the all-CTA trigger/termination aggregation required by this proof.
        return self.reserved == b"\0" * 5 and (
            (self.from_port, self.to_port, self.kind) in ((0, 0, 0), (1, 0, 1))
        )


@dataclass(frozen=True)
class Decision:
    mode: WaitMode
    pending_writes: tuple[StorageRange, ...]
    trackable: bool


@dataclass(frozen=True)
class Launch:
    """What the guard keeps of a recorded launch that a later launch may be
    detached from (``CaptureGuard.detach_plan``): every storage the kernel
    may read or write (``accessed``), those it may write (``writes``) and
    the nodes its node depends on in the captured graph (``parents``)."""

    accessed: tuple[StorageRange, ...]
    writes: tuple[StorageRange, ...]
    parents: tuple[int, ...]

    @staticmethod
    def of(effects: LaunchEffects, dependencies: tuple[Dependency, ...]) -> Launch:
        return Launch(
            storage_union((*effects.reads, *effects.writes)),
            storage_union(effects.writes),
            tuple(dependency.node for dependency in dependencies),
        )

    def independent_of(self, other: Launch) -> bool:
        """Whether the two launches may run in either order or at the same
        time: neither writes a storage the other reads or writes."""
        return not any(
            write.overlaps(access)
            for mine, theirs in ((self, other), (other, self))
            for write in mine.writes
            for access in theirs.accessed
        )


# The edge of a node's completion; a dependent launch's programmatic edge
# is what the launch itself was captured with.
_COMPLETION_EDGE = (0, 0, 0)


@dataclass(frozen=True)
class DetachPlan:
    """How a launch that is about to be captured leaves the launches it
    does not depend on (``CaptureGuard.detach_plan``).

    ``ahead`` are the nodes the capturing stream depends on, which the
    launch is captured behind; the plan holds for a launch whose node has
    exactly these dependencies. ``left`` are those of them the launch
    leaves, ``followed`` the nodes it follows instead (none when a
    dependency it keeps, or nothing at all, is ahead of the nodes it left)
    and ``recorded`` those of ``followed`` that are recorded kernel
    launches."""

    ahead: tuple[int, ...]
    left: tuple[int, ...]
    followed: tuple[int, ...]
    recorded: frozenset[int]

    def edges(
        self, captured: tuple[Dependency, ...]
    ) -> tuple[tuple[Dependency, ...], tuple[Dependency, ...]] | None:
        """``(removed, added)``: the incoming edges the launch's node loses
        and those it gets, given the edges it was ``captured`` with. None
        when those are not edges from exactly the nodes the plan was made
        on (another thread captured a node on the stream in between: the
        launch then stays behind what it was captured behind) or one of
        them is of a kind the guard does not handle.

        A recorded kernel the launch follows gets the kind of edge the
        launch had from the nodes it leaves when those all agree (a
        dependent launch's programmatic edge), any other node an edge on
        its completion."""
        if (
            len(captured) != len(self.ahead)
            or {dependency.node for dependency in captured} != set(self.ahead)
            or any(not dependency.supported() for dependency in captured)
        ):
            return None
        removed = tuple(d for d in captured if d.node in self.left)
        kinds = {(d.from_port, d.to_port, d.kind) for d in removed}
        kernel_edge = kinds.pop() if len(kinds) == 1 else _COMPLETION_EDGE
        return removed, tuple(
            Dependency(
                node, *(kernel_edge if node in self.recorded else _COMPLETION_EDGE)
            )
            for node in self.followed
        )


class CaptureGuard:
    """Bounded, CPU-only ancestry proof; one instance per submitting thread.

    ``decide`` consumes verified incoming edges of an already captured kernel.
    ``record`` is called only after its mode argument was installed successfully
    (or left at EARLY). Eviction loses opportunities, never dependency safety.
    An early anchor discards older writes only because every CTA signals *after*
    waiting. A late node retains the entire pending ancestor-write union.
    """

    def __init__(
        self,
        *,
        max_captures: int = 8,
        max_nodes: int = 1024,
        max_ranges: int = 128,
        max_detached: int = 8,
        max_walk: int = 64,
    ) -> None:
        if min(max_captures, max_nodes, max_ranges, max_detached, max_walk) <= 0:
            raise ValueError("capture guard limits must be positive")
        # A launch with more dependencies than ``max_detached`` leaves none
        # (it then follows them all, and the stream's dependencies are that
        # one node again), and a plan may visit ``max_walk`` nodes.
        self.max_detached = max_detached
        self.max_walk = max_walk
        self.max_captures = max_captures
        self.max_nodes = max_nodes
        self.max_ranges = max_ranges
        self.captures: OrderedDict[
            CaptureKey, OrderedDict[int, tuple[StorageRange, ...]]
        ] = OrderedDict()
        # The recorded launches a later launch may be detached from, by
        # capture and node (a subset of ``captures``' nodes, evicted and
        # released with them).
        self.launches: dict[CaptureKey, dict[int, Launch]] = {}

    def decide(
        self,
        key: CaptureKey | None,
        node: int,
        dependencies: tuple[Dependency, ...],
        effects: LaunchEffects | None,
    ) -> Decision:
        if key is None or node <= 0 or effects is None:
            return Decision(WaitMode.EARLY, (), False)
        writes = storage_union(effects.writes)
        if len(writes) > self.max_ranges or any(
            not dependency.supported() for dependency in dependencies
        ):
            return Decision(WaitMode.EARLY, (), False)
        # A zero/multiple/unknown predecessor set cannot prove safe early reads.
        # This audited early kernel can nevertheless anchor the next launch.
        early = Decision(WaitMode.EARLY, writes, True)
        nodes = self.captures.get(key)
        if nodes is not None and node in nodes:
            return Decision(WaitMode.EARLY, (), False)
        if nodes is None or len(dependencies) != 1:
            return early
        pending = nodes.get(dependencies[0].node)
        if pending is None or any(
            write.overlaps(read) for write in pending for read in effects.reads
        ):
            return early
        combined = storage_union((*pending, *writes))
        if len(combined) > self.max_ranges:
            return early
        return Decision(WaitMode.BEFORE_WRITES, combined, True)

    def detach_plan(
        self,
        key: CaptureKey | None,
        dependencies: tuple[Dependency, ...],
        effects: LaunchEffects | None,
    ) -> DetachPlan | None:
        """How a launch with ``effects`` that is about to be captured behind
        ``dependencies`` (what the capturing stream depends on) leaves the
        recorded launches among them that it is independent of
        (``Launch.independent_of``), None when there is none or the launch
        cannot be judged.

        The launch has to follow every earlier node that it is not
        independent of. Those are found from the dependencies it leaves,
        upwards through the recorded parents: a recorded launch it is
        independent of is passed through to its own parents, and any other
        node (one that touches a common storage, or one the guard has no
        record of) is one the launch must follow. Such a node gets an edge
        unless a dependency the launch keeps, or another such node, is
        already ordered behind it.

        Every node captured on the stream before the launch is then either
        ahead of the launch in the graph or independent of it, given that
        every such node is ahead of the stream's dependencies (the adapter
        keeps it so: the nodes a launch left stay among them) and that the
        launch's node has exactly ``dependencies`` when the plan is applied
        (``DetachPlan.edges``). The walk is bounded: a plan that would visit
        more than ``max_walk`` nodes is not made."""
        launches = self.launches.get(key) if key is not None else None
        if (
            launches is None
            or effects is None
            or not 0 < len(dependencies) <= self.max_detached
            or any(not dependency.supported() for dependency in dependencies)
        ):
            return None
        launch = Launch.of(effects, dependencies)
        if len(launch.accessed) > self.max_ranges:
            return None

        def passable(candidate: int) -> bool:
            recorded = launches.get(candidate)
            return recorded is not None and recorded.independent_of(launch)

        ahead = tuple(d.node for d in dependencies)
        if len(set(ahead)) != len(ahead):
            return None
        left = tuple(node for node in ahead if passable(node))
        if not left:
            return None
        kept = [node for node in ahead if node not in left]
        budget = self.max_walk
        # The nearest nodes above the dependencies the launch leaves that
        # it must follow, in the order the walk finds them.
        required: list[int] = []
        seen = set(left)
        pending = [parent for node in left for parent in launches[node].parents]
        while pending:
            candidate = pending.pop()
            if candidate in seen:
                continue
            seen.add(candidate)
            budget -= 1
            if budget < 0:
                return None
            if passable(candidate):
                pending.extend(launches[candidate].parents)
            else:
                required.append(candidate)
        # A node that a kept dependency or another required node already
        # follows needs no edge: what the graph orders behind it.
        followed: list[int] = []
        for candidate in required:
            others = [*kept, *(other for other in required if other != candidate)]
            above_others: set[int] = set()
            pending = list(others)
            while pending:
                above = pending.pop()
                if above in above_others:
                    continue
                above_others.add(above)
                budget -= 1
                if budget < 0:
                    return None
                recorded = launches.get(above)
                if recorded is not None:
                    pending.extend(recorded.parents)
            # (a kept dependency is itself in ``above_others``; of two
            # required nodes at most one follows the other, and that one
            # stays)
            if candidate not in above_others:
                followed.append(candidate)
        return DetachPlan(
            ahead,
            left,
            tuple(followed),
            frozenset(node for node in followed if node in launches),
        )

    def record(
        self,
        key: CaptureKey,
        node: int,
        decision: Decision,
        launch: Launch | None = None,
    ) -> None:
        """Keep ``decision`` for the launches behind ``node`` and, with
        ``launch``, what a later launch needs to be detached from it."""
        if not decision.trackable:
            return
        nodes = self.captures.setdefault(key, OrderedDict())
        nodes[node] = decision.pending_writes
        nodes.move_to_end(node)
        self.captures.move_to_end(key)
        launches = self.launches.setdefault(key, {})
        if launch is None:
            launches.pop(node, None)
        else:
            launches[node] = launch
        while len(nodes) > self.max_nodes:
            evicted, _ = nodes.popitem(last=False)
            launches.pop(evicted, None)
        while len(self.captures) > self.max_captures:
            self.captures.popitem(last=False)
        # (a capture's nodes may also be released from outside, with the
        # graph that held them: ``launch_caches.CudaGraphResources``, whose
        # finalizer can run at any point of this loop, so it walks a copy
        # of the keys and takes an entry that is gone as released)
        for stale in list(self.launches):
            if stale not in self.captures:
                self.launches.pop(stale, None)

    def release(self, key: CaptureKey) -> None:
        self.captures.pop(key, None)
        self.launches.pop(key, None)
