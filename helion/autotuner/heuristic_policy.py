"""What a backend tells :class:`~helion.autotuner.heuristic_search.HeuristicSearch`
about its knobs.

A policy is data: which single changes of the best seed to try first (which
of them ahead of the others, and of the loop geometry in a search that
starts from no seed, and which ahead of all where the readings hold a
launch gap), which knobs to walk early, which to leave alone, which
structures to branch to and which knobs together lay a loop out on threads.
A backend returns one from ``BackendSearchSurface.heuristic_search_policy``;
without one the search uses the default policy, which knows nothing.
"""

from __future__ import annotations

import dataclasses
from typing import TYPE_CHECKING
from typing import Any

if TYPE_CHECKING:
    from collections.abc import Mapping

# A flat coordinate, named as the config names it: a key and the position in
# the key's list (None for a knob that is no list).
Coordinate = tuple[str, int | None]

# "Not given", for the fields of a move whose values may be None.
UNSET: Any = object()


@dataclasses.dataclass(frozen=True)
class HeuristicMove:
    """One single change a policy tries from the best seed.

    Exactly one of ``to`` (set a knob), ``step`` (move an ordered knob that
    many values up or down its search values) and ``fill`` (set every site of
    a per-site list) is given. A move applies to every coordinate of ``key``
    that it changes; a ``step`` that helps is repeated while it helps when
    ``follow`` is set. A per-site list is one coordinate that holds a value
    per site. A knob with a coordinate of its own per block (a switch per
    loop, say) is none: ``fill`` passes over it, as ``to`` passes over a
    list, and ``to`` sets each of its coordinates in a config of its own.

    ``together`` names more knobs that a ``to`` move sets to the same value
    in the same config, where a kernel has them: switches that belong with
    the move's own, tried as one timed config instead of one each. The move
    is tried where it changes its own knob, as without them, and its one
    config changes every coordinate of that knob with the others (without
    ``together`` each coordinate of the knob is a config of its own).

    ``keep`` makes the move's config the incumbent unless it reads slower
    (by the search's tolerance), where another has to read faster: for
    changes that cost nothing by themselves and that later steps build on.
    (With a tolerance of 0 the two are one rule: it has to read faster.) A
    config that generates the code the incumbent was timed with has nothing
    to read and stays too: the steps after it start from it, as it was
    timed (a change that the backend repairs away, or the user's
    ``autotune_config_filter`` rewrites away, changes nothing). So do they
    where the config generates the code of another config the search timed
    and takes the place as that config's member. A ``step`` cannot be kept:
    at a tie it would go on along its knob's values (to their end where it
    is followed, one more in every round of the stages where it is not),
    and could read up to the tolerance slower each time.

    ``below_us`` limits a move to short kernels: it is tried only while the
    incumbent's candidate reading is below that many microseconds (never in
    a search whose readings are no durations).
    """

    key: str
    to: Any = UNSET
    step: int = 0
    fill: Any = UNSET
    follow: bool = True
    together: tuple[str, ...] = ()
    keep: bool = False
    below_us: float | None = None

    def __post_init__(self) -> None:
        given = (self.to is not UNSET) + (self.step != 0) + (self.fill is not UNSET)
        if given != 1:
            raise ValueError(
                f"HeuristicMove({self.key!r}) takes exactly one of to, step and fill"
            )
        if self.together and self.to is UNSET:
            raise ValueError(
                f"HeuristicMove({self.key!r}) sets knobs together with to only"
            )
        if self.keep and self.step:
            raise ValueError(
                f"HeuristicMove({self.key!r}) cannot keep a step: at a tie it "
                "would go on along the knob's values"
            )

    def describe(self) -> list[object]:
        """The move as plain data, the same in every process."""
        described: list[object]
        if self.to is not UNSET:
            described = [self.key, "to", repr(self.to)]
        elif self.fill is not UNSET:
            described = [self.key, "fill", repr(self.fill)]
        else:
            described = [self.key, "step", self.step, self.follow]
        if self.together:
            described += ["together", list(self.together)]
        if self.keep:
            described.append("keep")
        if self.below_us is not None:
            described += ["below_us", self.below_us]
        return described


@dataclasses.dataclass(frozen=True)
class LoopAxis:
    """One loop of a kernel that a config lays out on threads.

    A config gives the loop a ``size`` (the elements a launch takes at a
    time: a tile, a chunk), a count of ``threads`` (0: automatic) and, for
    the lane loop in which each thread walks its ``size / threads`` elements,
    a ``width``: the elements it reads at a time, which the backend ignores
    unless it divides the lane loop. The three are separate knobs, so a
    search that changes one knob at a time cannot grow a tile with its
    threads, or a lane loop with its width; ``HeuristicSearch`` steps the
    axis instead (its geometry stage), and keeps the width dividing the lane
    loop.

    The search reads the lane loop off the config, which is an estimate of
    the loop the backend generates: it takes automatic threads for one per
    element, up to the most the knob searches, where a backend may run fewer.
    It changes no width of a loop it reads with one element per thread, and
    where the config does not say (``thread_limit``) it neither changes the
    width nor steps the axis. Where the backend runs a loop on fewer threads
    than its config asks for and reads the width there (``folded``), a step
    of the width alone keeps the width it asks for.

    A search that starts from no seed (the kernel has none, the compiler's
    or the user's, or none of them compiled and ran) starts from a layout
    of these loops that nothing chose. It times other layouts first
    (``HeuristicSearch._run_layouts``): each loop with a ``size`` in turn
    whole in a block (the largest size its knob searches within the
    ``extent``) and read in lanes (the widest ``width``, on the ``threads``
    that leave each thread that many elements), with the other loops at
    their smallest size; and, for three such loops or more, every loop but
    the first whole. The lanes of a loop that the config merges with others
    (``merged``) are the merged loop's, read at its ``merged_width``. A
    ``threads`` or ``width`` knob that the user pinned stays as it is.
    """

    # The loop's thread count.
    threads: Coordinate
    # Its size (None: no knob has it; the loop holds ``extent`` elements).
    size: Coordinate | None = None
    # The width its lane loop is read at (None: no knob has it).
    width: Coordinate | None = None
    # The most elements the loop holds, where that bounds what a size
    # stands for (a chunk of a row's length or more is the whole padded
    # row); 0: a size stands for itself, and the largest one the knob
    # searches for the whole loop.
    extent: int = 0
    # A switch that merges this loop with the others naming it, where it is
    # True, into one loop: the product of their sizes on the product of their
    # threads, with one lane loop, read at ``merged_width``.
    merged: Coordinate | None = None
    # The width the merged loop's lane loop is read at (None: no knob has
    # it). The backend says which: it need not be the width of an axis (the
    # loop can hold a block whose size and threads no knob has).
    merged_width: Coordinate | None = None
    # For a loop whose thread count the backend lowers when it generates
    # code, until the loop fits beside the others: the threads they share
    # (0: the loop runs on the count its config has). The config keeps the
    # count it asked for, so where the counts of the policy's axes multiply
    # to more than this, it does not say what this loop's lane loop is.
    thread_limit: int = 0
    # More knobs whose values multiply into that product: counts of loops
    # that a block holds side by side, each on threads of its own.
    thread_factors: tuple[Coordinate, ...] = ()
    # For a loop that the backend runs on fewer threads than its config asks
    # for unless each thread reads its elements at once (its width is its
    # lane loop): the size from which it does (the loop held whole; the
    # ``extent`` of a loop no knob sizes counts as its size), the threads it
    # then runs on where the config asks for more, and the widths the
    # backend reads on those (None: the loop runs on the count its config
    # has). The config keeps the count it asked for.
    folded: tuple[int, int, tuple[int, ...]] | None = None

    def describe(self) -> list[object]:
        """The axis as plain data, the same in every process."""
        return [
            None if item is None else list(item)
            for item in (
                self.threads,
                self.size,
                self.width,
                self.merged,
                self.merged_width,
            )
        ] + [
            self.extent,
            self.thread_limit,
            [list(factor) for factor in self.thread_factors],
            None if self.folded is None else [*self.folded[:2], list(self.folded[2])],
        ]


@dataclasses.dataclass(frozen=True)
class HeuristicPolicy:
    """What a backend knows about its knobs from kernels measured before.

    The default policy knows nothing: no moves, every knob walked in the
    spec's order, no branches. A backend returns its own from
    ``BackendSearchSurface.heuristic_search_policy``.
    """

    # Single changes tried first from the best seed, most promising first,
    # after the ``lead_moves``.
    moves: tuple[HeuristicMove, ...] = ()
    # Knobs walked before the others, in this order.
    walk_first: tuple[str, ...] = ()
    # Knobs that are never walked: their other values alone are a clear loss
    # or change nothing. They are branched on when ``branch_keys`` names them.
    leave: frozenset[str] = frozenset()
    # Structure switches: each gets a branch of its own.
    branch_keys: tuple[str, ...] = ()
    # Whole structures to branch to: the values a branch starts with together.
    bundles: tuple[Mapping[str, object], ...] = ()
    # The knobs of the loop geometry: walked in a search that starts from no
    # seed (the kernel has none, the compiler's or the user's, or none of
    # them compiled and ran: nothing chose the geometry it starts from)
    # before any move but the ``lead_moves`` and ``sequence_moves``, and
    # inside every branch.
    geometry: tuple[str, ...] = (
        "block_sizes",
        "num_threads",
        "num_warps",
        "reduction_loops",
    )
    # Also walked early in a search that starts from no seed, after the
    # geometry.
    loop_structure: tuple[str, ...] = ("loop_orders", "flatten_loops")
    # The loops of this kernel that a config lays out on threads: what the
    # geometry stage steps, what keeps a lane loop's width dividing it, and
    # what a search that starts from no seed times the layouts of
    # (``LoopAxis``). The search takes them in this order, which matters to
    # two things. The geometry stage steps them in it, within its cap of
    # timed configs, and a step that wins changes the config the later axes
    # step from. And the layouts take the first loop with a size for the
    # outermost one: every sized loop but that one whole is every loop
    # inside the outermost where the axes are listed from the outside in,
    # and another layout, at the cost of a trial, where they are not.
    axes: tuple[LoopAxis, ...] = ()
    # Single changes tried ahead of ``lead_moves`` and ``moves`` in a search
    # whose candidate readings hold the gap between a candidate's launch and
    # the kernel that runs before it in its sequence, and in no other search:
    # what a config does about its launch shows in those readings alone. The
    # backend says what the moves are; the search says when they are due,
    # once it knows which timer reads its candidates
    # (``HeuristicSearch._reads_launch_gaps``).
    sequence_moves: tuple[HeuristicMove, ...] = ()
    # Single changes tried ahead of ``moves`` in every search and in every
    # branch, most promising first. A search that starts from no seed lays
    # out and walks the loop geometry before it tries ``moves``, which can
    # take a small budget whole: these are tried ahead of that geometry as
    # well. They are for the few changes that gain most per attempt: each
    # costs a trial wherever it changes the incumbent's config.
    lead_moves: tuple[HeuristicMove, ...] = ()

    def describe(self) -> dict[str, object]:
        """The policy as plain data, the same in every process: what a
        search's cache key holds of it."""
        return {
            "moves": [move.describe() for move in self.moves],
            "walk_first": list(self.walk_first),
            "leave": sorted(self.leave),
            "branch_keys": list(self.branch_keys),
            "bundles": [
                sorted((key, repr(value)) for key, value in bundle.items())
                for bundle in self.bundles
            ],
            "geometry": list(self.geometry),
            "loop_structure": list(self.loop_structure),
            "axes": [axis.describe() for axis in self.axes],
            "sequence_moves": [move.describe() for move in self.sequence_moves],
            "lead_moves": [move.describe() for move in self.lead_moves],
        }
