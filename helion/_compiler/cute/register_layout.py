"""Which lane holds which element when a root keeps its tensors in registers.

A block spreads each logical axis of a root over the lanes of a warp, the warps
of the block and the slots of a lane (:class:`Spread`).  A value then needs no
shared memory as long as every reader walks it along the axes it is held on: a
sum over an axis is a sum over the slots, a butterfly shuffle over the lanes and
an exchange over the warps of that axis, and nothing else moves.

The axes are not declared anywhere.  :class:`AxisTrace` records them while the
root's recipes are read once: every walk over a shape names one coordinate
variable per dimension, and every read of a held value says which variables it
used.  :func:`plan_axes` unites the variables that must agree, spreads the
resulting axes and picks the values that have to be published in shared memory
because some reader walks them along another axis (``x`` in ``A[i, j] * x[j]``
against ``x[i]``).

The module knows nothing about code generation or the config: the emitter
(``fragment_registers.py``) records the trace and follows the plan.
"""

from __future__ import annotations

from dataclasses import dataclass
from dataclasses import field
import itertools
import math
from typing import TYPE_CHECKING

from ... import exc

if TYPE_CHECKING:
    from collections.abc import Iterable

LANES = 32
# What one block barrier costs against one shared-memory element, in the
# comparison of homes for a vector.  Only the order of magnitude matters.
_BARRIER_COST = 64
# What a plan costs against an operation on one element (:func:`plan_cost`): a value
# that a shuffle brings, one in shared memory, a load of up to 16 bytes, and the wait
# for the shuffles of one distance.  Chosen on a GB300 among the plans of nine kernels
# (solvers, a delta rule, a Viterbi decoder, the best experts of a token) in blocks of
# 64 and 128 threads, 168 in all: the plan that costs the least takes 1.05 times as
# long as the fastest one on average, and 1.4 times at worst.
_SHUFFLE = 2
_SHARED = 1
_LOAD = 4
_DISTANCE = 20
_PACKET = 16
# The operations that take one more element into a reduction, and into an argmin or
# argmax, and the values of a partial result.
_FOLD = {False: 1, True: 3}
_MERGE = {False: 2, True: 8}
_PARTS = {False: 1, True: 2}
# A lane has 255 registers of 32 bits: a wider tile only spills.
LANE_WORDS = 255


class RegisterLayoutRefused(exc.Base):
    """No layout holds a root in registers, or a plan of another lowering has the root, and
    the config left the layout to the compiler.

    ``generate_ast`` generates the kernel again without the option.
    """


@dataclass(frozen=True)
class Spread:
    """One axis over the block: a lane holds ``slots`` consecutive coordinates.

    The lane bits from ``lane_stride`` up and the warp bits from ``warp_stride``
    up enumerate the axis; the other lanes and warps hold copies.  The slots past the
    end of an axis that does not divide evenly stay empty.
    """

    size: int
    lanes: int = 1
    lane_stride: int = 1
    warps: int = 1
    warp_stride: int = 1

    @property
    def slots(self) -> int:
        return -(-self.size // (self.lanes * self.warps))

    @property
    def has_empty_slots(self) -> bool:
        return self.slots * self.lanes * self.warps > self.size


@dataclass(frozen=True)
class HeldValue:
    """A value kept in registers: one variable per dimension, None for size 1."""

    axes: tuple[int | None, ...]
    weight: int
    itemsize: int = 4
    # Whether it is loaded, in packets where its last axis has room for them.
    loaded: bool = False


@dataclass(frozen=True)
class HeldRead:
    """A read of ``value`` at variables ``at``.

    ``at`` holds one entry per dimension: None for a dimension of size 1, and
    -1 for a coordinate that is not a plain variable (a flattened index, a
    selected element).
    """

    value: int
    at: tuple[int | None, ...]
    weight: int


@dataclass(frozen=True)
class AxisReduction:
    """A reduction over ``axis`` that yields one result per ``outputs``."""

    axis: int
    outputs: tuple[int, ...]
    weight: int
    # Whether it yields a position (an argmin or argmax).
    indexed: bool = False


ANYWHERE = -1


@dataclass
class AxisTrace:
    """The coordinate variables of a root and how its held values use them."""

    sizes: list[int] = field(default_factory=list)
    # Variables that one walk enumerates together: no two may share an axis.
    walks: list[tuple[int, ...]] = field(default_factory=list)
    values: list[HeldValue] = field(default_factory=list)
    reads: list[HeldRead] = field(default_factory=list)
    reductions: list[AxisReduction] = field(default_factory=list)
    # Where each value that any lane can compute is read.  Every set of axes
    # that reads one holds its own copy, so nothing forces its readers together.
    copies: list[dict[tuple[int | None, ...], int]] = field(default_factory=list)
    # The bytes of an element of each of them, and the numbers of those that are loaded.
    copy_bytes: list[int] = field(default_factory=list)
    loaded: set[int] = field(default_factory=set)

    def variables(self, shape: Iterable[int]) -> tuple[int | None, ...]:
        """New variables for a walk over ``shape``."""
        result: list[int | None] = []
        for size in shape:
            if size == 1:
                result.append(None)
                continue
            result.append(len(self.sizes))
            self.sizes.append(size)
        return tuple(result)

    def walk(self, variables: Iterable[int | None]) -> None:
        live = tuple(v for v in variables if v is not None)
        if len(live) > 1:
            self.walks.append(live)


@dataclass(frozen=True)
class AxisPlan:
    """Every variable's axis, every axis's spread and the published values."""

    axis: tuple[int, ...]
    spreads: tuple[Spread, ...]
    published: frozenset[int]

    def axes(self, variables: Iterable[int | None]) -> tuple[int | None, ...]:
        return tuple(None if v is None else self.axis[v] for v in variables)


class _Classes:
    """Union-find over variables that refuses to unite variables kept apart."""

    def __init__(self, trace: AxisTrace) -> None:
        self.sizes = trace.sizes
        self.parent = list(range(len(trace.sizes)))
        self.apart: list[set[int]] = [set() for _ in trace.sizes]
        for walk in trace.walks:
            for a in walk:
                self.apart[a].update(b for b in walk if b != a)

    def find(self, v: int) -> int:
        while self.parent[v] != v:
            self.parent[v] = self.parent[self.parent[v]]
            v = self.parent[v]
        return v

    def roots(self) -> list[int]:
        return [v for v in range(len(self.parent)) if self.parent[v] == v]

    def separate(self, a: int, b: int) -> bool:
        """Whether some walk enumerates both axes, so that they must differ."""
        return self.find(b) in {self.find(x) for x in self.apart[self.find(a)]}

    def unite(self, a: int, b: int) -> bool:
        """Give ``b`` the axis of ``a``; False when the two must differ."""
        a, b = self.find(a), self.find(b)
        if a == b:
            return True
        if self.sizes[a] != self.sizes[b] or self.separate(a, b):
            return False
        self.parent[b] = a
        self.apart[a] |= self.apart[b]
        return True


def _pairs(trace: AxisTrace, read: HeldRead) -> list[tuple[int, int]]:
    """The (reader, holder) variables a read would like to share."""
    return [
        (at, own)
        for at, own in zip(read.at, trace.values[read.value].axes, strict=True)
        if at is not None and at != ANYWHERE and own is not None
    ]


def _spread(
    size: int,
    lanes: int,
    lane_stride: int,
    warps: int,
    warp_stride: int,
    uneven: bool = False,
) -> Spread:
    """As many of the offered lanes and warps as divide the axis evenly, or with
    ``uneven`` all of them, if most of them have a coordinate then."""
    if uneven and 2 * size > lanes * warps:
        return Spread(size, lanes, lane_stride, warps, warp_stride)
    lanes = math.gcd(lanes, size)
    return Spread(size, lanes, lane_stride, math.gcd(warps, size // lanes), warp_stride)


def _exchanges(
    trace: AxisTrace,
    classes: _Classes,
    spreads: dict[int, Spread],
    group: int,
    home: int,
) -> int:
    """What it costs to keep the vectors of axis ``group`` on the axis ``home``."""

    def axis(v: int) -> int:
        root = classes.find(v)
        return home if root == group else root

    crossing = {
        read.value
        for read in trace.reads
        for at, own in _pairs(trace, read)
        if axis(at) != axis(own)
    }
    cost = sum(
        value.weight
        * (
            _BARRIER_COST
            + math.prod(trace.sizes[v] for v in value.axes if v is not None)
        )
        for index, value in enumerate(trace.values)
        if index in crossing
    )
    for reduction in trace.reductions:
        reduced = axis(reduction.axis)
        warps = spreads[reduced].warps if reduced in spreads else 1
        if warps > 1:
            outputs = math.prod(trace.sizes[v] for v in reduction.outputs)
            cost += reduction.weight * (_BARRIER_COST + warps * outputs)
    return cost


def plan_cost(trace: AxisTrace, plan: AxisPlan, warps: int) -> float:
    """What ``warps`` warps issue and wait for under ``plan``: only for comparing the
    plans of one root, all of which compute the same elements.

    Infinite for a plan that makes a lane hold more than its registers.
    """

    def slots(axes: Iterable[int | None]) -> int:
        return math.prod(plan.spreads[axis].slots for axis in axes if axis is not None)

    def held(axes: Iterable[int | None], itemsize: int) -> int:
        nonlocal fits
        elements = slots(axes)
        fits = fits and elements * itemsize <= 4 * LANE_WORDS
        return elements

    fits = True
    issued = 0.0
    waits = 0

    def load(axes: tuple[int | None, ...], itemsize: int) -> float:
        """What the loads of one value cost: one for each packet of its last axis."""
        run = 1 if not axes or axes[-1] is None else plan.spreads[axes[-1]].slots
        return _LOAD * slots(axes) * itemsize / math.gcd(run * itemsize, _PACKET)

    for index, value in enumerate(trace.values):
        axes = plan.axes(value.axes)
        elements = held(axes, value.itemsize)
        issued += value.weight * (
            load(axes, value.itemsize) if value.loaded else elements
        )
        if index in plan.published:
            issued += value.weight * _SHARED * elements
    for read in trace.reads:
        if read.value in plan.published:
            elements = 1 if ANYWHERE in read.at else slots(plan.axes(read.at))
            issued += read.weight * _SHARED * elements
    for reduction in trace.reductions:
        spread = plan.spreads[plan.axis[reduction.axis]]
        results = slots(plan.axes(reduction.outputs))
        distances = (spread.lanes - 1).bit_length()
        merge = _MERGE[reduction.indexed]
        parts = _PARTS[reduction.indexed]
        issued += reduction.weight * results * _FOLD[reduction.indexed] * spread.slots
        issued += reduction.weight * results * distances * (_SHUFFLE * parts + merge)
        if spread.warps > 1:
            shared = _SHARED * parts * (1 + spread.warps)
            issued += reduction.weight * results * (shared + merge * (spread.warps - 1))
        waits += reduction.weight * distances
    for number, (copies, itemsize) in enumerate(
        zip(trace.copies, trace.copy_bytes, strict=True)
    ):
        for axes, at in {plan.axes(at): at for at in copies}.items():
            elements = held(axes, itemsize)
            issued += copies[at] * (
                load(axes, itemsize) if number in trace.loaded else elements
            )
    return warps * issued + _DISTANCE * waits if fits else math.inf


def choose_axes(trace: AxisTrace, warps: int) -> AxisPlan:
    """The plan of :func:`plan_axes` over ``warps`` warps that costs the least."""
    best: AxisPlan | None = None
    least = math.inf
    # Empty slots are registers that other blocks of the SM could use: only for axes that
    # no layout divides evenly.
    for uneven in (False, True):
        for sums, power in itertools.product((False, True), range(LANES.bit_length())):
            try:
                plan = plan_axes(
                    trace, 1 << power, warps, reduce_over_warps=sums, uneven=uneven
                )
            except exc.InvalidConfig:
                continue
            cost = plan_cost(trace, plan, warps)
            if cost < least:
                best, least = plan, cost
        if best is not None:
            break
    if best is None:
        raise exc.InvalidConfig(
            f"no register layout spreads the root over {warps} warps"
        )
    return best


def named_plan(trace: AxisTrace, lanes: int, warps: int, sums: bool) -> AxisPlan:
    """:func:`plan_axes`, with empty slots if the lanes divide the axes in no other way."""
    try:
        return plan_axes(trace, lanes, warps, reduce_over_warps=sums)
    except exc.InvalidConfig:
        return plan_axes(trace, lanes, warps, reduce_over_warps=sums, uneven=True)


def plan_axes(
    trace: AxisTrace,
    lanes: int,
    warps: int,
    *,
    reduce_over_warps: bool = False,
    uneven: bool = False,
) -> AxisPlan:
    """Unite the variables into axes and spread them over ``warps`` warps.

    ``lanes`` lanes enumerate the axis that the root reduces most; the other
    lanes and the warps enumerate the largest axis that shares a walk with it.
    With ``reduce_over_warps`` the warps go to the reduced axis instead.
    An axis that shares no walk with one of the two reuses its lanes and warps,
    and a third axis of one walk stays in the slots of a lane.  Raises
    ``InvalidConfig`` when the two leave lanes or warps without work: unless ``uneven``
    lets an axis end inside the slots of a lane.
    """
    if not trace.sizes:
        raise exc.InvalidConfig("a register layout needs an axis")
    classes = _Classes(trace)
    # Matrices fix the axes: publishing one would cost the whole tile.
    by_weight = sorted(trace.reads, key=lambda read: -read.weight)
    for read in by_weight:
        if sum(v is not None for v in read.at) > 1:
            for at, own in _pairs(trace, read):
                classes.unite(own, at)
    # One copy of a matrix is better than two, where its readers can agree.
    for copies in trace.copies:
        sites = sorted(copies, key=lambda at: -copies[at])
        for at in sites[1:]:
            if sum(v is not None for v in at) > 1:
                for a, b in zip(sites[0], at, strict=True):
                    if a is not None and b is not None:
                        classes.unite(a, b)
    fixed = {
        classes.find(v)
        for walk in (*trace.walks, *(value.axes for value in trace.values))
        if sum(v is not None for v in walk) > 1
        for v in walk
        if v is not None
    }
    # Vectors combined element by element stay together.  Each such group goes
    # to the axis that then costs the fewest exchanges.
    for read in by_weight:
        for at, own in _pairs(trace, read):
            if not {classes.find(at), classes.find(own)} & fixed:
                classes.unite(own, at)

    sizes = trace.sizes
    volume: dict[int, int] = {}
    for reduction in trace.reductions:
        root = classes.find(reduction.axis)
        elements = math.prod(sizes[v] for v in (reduction.axis, *reduction.outputs))
        volume[root] = volume.get(root, 0) + reduction.weight * elements
    anchors = sorted(fixed) or classes.roots()
    first = max(anchors, key=lambda a: (volume.get(a, 0), sizes[a], -a))
    second = max(
        (a for a in anchors if classes.separate(first, a)),
        key=lambda a: (sizes[a], volume.get(a, 0), -a),
        default=None,
    )
    if reduce_over_warps and (warps == 1 or second is None):
        raise exc.InvalidConfig("only one axis can take the warps")
    if second is None:
        if lanes != LANES:
            raise exc.InvalidConfig("a single axis takes every lane")
        spreads = {first: _spread(sizes[first], LANES, 1, warps, 1, uneven)}
    else:
        owner = first if reduce_over_warps else second
        stride = {first: 1, second: lanes}
        width = {first: lanes, second: LANES // lanes}
        spreads = {
            owner: _spread(sizes[owner], width[owner], stride[owner], warps, 1, uneven)
        }
        other = second if owner == first else first
        taken = spreads[owner].warps
        spreads[other] = _spread(
            sizes[other], width[other], stride[other], warps // taken, taken, uneven
        )
    if math.prod(s.lanes for s in spreads.values()) != LANES:
        raise exc.InvalidConfig(f"the axes of the root do not divide {LANES} lanes")
    if math.prod(s.warps for s in spreads.values()) != warps:
        raise exc.InvalidConfig(f"the axes of the root do not divide {warps} warps")

    for group in classes.roots():
        if group in spreads or group in fixed:
            continue
        homes = [
            a
            for a in dict.fromkeys((*spreads, *anchors))
            if sizes[a] == sizes[group] and not classes.separate(group, a)
        ]
        if homes:
            classes.unite(
                min(
                    homes,
                    key=lambda a: _exchanges(trace, classes, spreads, group, a),
                ),
                group,
            )
    # The other axes reuse the lanes and warps of the first two, each those of
    # the axis it exchanges the most vectors with.
    roles = list(spreads.values())
    holders = {role: [axis] for axis, role in spreads.items()}
    linked: dict[tuple[int, int], int] = {}
    for at, own, weight in (
        *((at, own, r.weight) for r in trace.reads for at, own in _pairs(trace, r)),
        *(
            (a, b, copies[site])
            for copies in trace.copies
            for site in copies
            for other in copies
            for a, b in zip(site, other, strict=True)
            if a is not None and b is not None
        ),
    ):
        pair = classes.find(at), classes.find(own)
        linked[pair] = linked.get(pair, 0) + weight

    def links(axis: int, others: Iterable[int]) -> int:
        return sum(
            linked.get((axis, other), 0) + linked.get((other, axis), 0)
            for other in others
        )

    pending = [root for root in classes.roots() if root not in spreads]
    while pending:
        root = max(
            pending,
            key=lambda a: (links(a, spreads), volume.get(a, 0), sizes[a], -a),
        )
        pending.remove(root)
        role = max(
            (
                role
                for role in roles
                if not any(classes.separate(root, axis) for axis in holders[role])
            ),
            key=lambda role: (links(root, holders[role]), role.lanes * role.warps),
            default=None,
        )
        if role is None:
            spreads[root] = Spread(sizes[root])
            continue
        holders[role].append(root)
        spreads[root] = _spread(
            sizes[root],
            role.lanes,
            role.lane_stride,
            role.warps,
            role.warp_stride,
            uneven,
        )

    # A lane holds the same coordinates of two axes that are spread alike.
    distinct = list(dict.fromkeys(spreads.values()))
    axis = tuple(distinct.index(spreads[classes.find(v)]) for v in range(len(sizes)))
    published = {
        read.value
        for read in trace.reads
        if ANYWHERE in read.at
        or any(axis[at] != axis[own] for at, own in _pairs(trace, read))
    }
    return AxisPlan(axis, tuple(distinct), frozenset(published))
