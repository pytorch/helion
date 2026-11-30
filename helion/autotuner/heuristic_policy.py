"""What a backend tells :class:`~helion.autotuner.heuristic_search.HeuristicSearch`
about its knobs.

A policy is data: which single changes of the best seed to try first, which
knobs to walk early, which to leave alone and which structures to branch to.
A backend returns one from ``BackendSearchSurface.heuristic_search_policy``;
without one the search uses the default policy, which knows nothing.
"""

from __future__ import annotations

import dataclasses
from typing import TYPE_CHECKING
from typing import Any

if TYPE_CHECKING:
    from collections.abc import Mapping

# "Not given", for the fields of a move whose values may be None.
UNSET: Any = object()


@dataclasses.dataclass(frozen=True)
class HeuristicMove:
    """One single change a policy tries from the best seed.

    Exactly one of ``to`` (set a knob), ``step`` (move an ordered knob that
    many values up or down its search values) and ``fill`` (set every site of
    a per-site list) is given. A move applies to every coordinate of ``key``
    that it changes; a ``step`` that helps is repeated while it helps when
    ``follow`` is set.
    """

    key: str
    to: Any = UNSET
    step: int = 0
    fill: Any = UNSET
    follow: bool = True

    def __post_init__(self) -> None:
        given = (self.to is not UNSET) + (self.step != 0) + (self.fill is not UNSET)
        if given != 1:
            raise ValueError(
                f"HeuristicMove({self.key!r}) takes exactly one of to, step and fill"
            )

    def describe(self) -> list[object]:
        """The move as plain data, the same in every process."""
        if self.to is not UNSET:
            return [self.key, "to", repr(self.to)]
        if self.fill is not UNSET:
            return [self.key, "fill", repr(self.fill)]
        return [self.key, "step", self.step, self.follow]


@dataclasses.dataclass(frozen=True)
class HeuristicPolicy:
    """What a backend knows about its knobs from kernels measured before.

    The default policy knows nothing: no moves, every knob walked in the
    spec's order, no branches. A backend returns its own from
    ``BackendSearchSurface.heuristic_search_policy``.
    """

    # Single changes tried first from the best seed, most promising first.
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
    # The knobs of the loop geometry: walked first on a kernel without a seed
    # (nothing chose the default's geometry) and inside every branch.
    geometry: tuple[str, ...] = (
        "block_sizes",
        "num_threads",
        "num_warps",
        "reduction_loops",
    )
    # Also walked early on a kernel without a seed, after the geometry.
    loop_structure: tuple[str, ...] = ("loop_orders", "flatten_loops")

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
        }
