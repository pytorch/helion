"""What the runs of the fusion of one graph (fusion_plan) have in common."""

from __future__ import annotations

import sys
from typing import TYPE_CHECKING
from typing import cast

from torch._inductor.scheduler import FusedSchedulerNode
from torch._inductor.scheduler import SchedulerNode
from torch._inductor.virtualized import V

from .choices import HelionChoices
from .choices import fusion_run

if TYPE_CHECKING:
    from collections.abc import Sequence

    from torch._inductor.dependencies import Dep
    from torch._inductor.scheduler import BaseSchedulerNode
    from torch._inductor.scheduler import Scheduler


class Refusals:
    """The pairs of nodes that cannot fuse, for all runs of the fusion of one graph.

    Every run asks Scheduler.can_fuse() about the nodes that share a buffer: for each
    node and buffer about up to 64 others. Most pairs get the answer of an earlier run.
    This keeps a "no" for two nodes of which neither needs the other. It depends on
    their loops and on their places in the graph. (One that no longer held would cost a
    fusion, never a result.)

    An OrderedFusion can only add to these: a sum that waits fuses with nothing. Its
    ProducerOrder decides about a producer and its reader. Such a pair is asked again,
    and so is one that can fuse, as can_fuse() then changes its loops."""

    def __init__(self, scheduler: Scheduler) -> None:
        self.ask = scheduler.can_fuse
        self.refused: set[tuple[object, ...]] = set()
        # A number for the loops of a node, the same for equal loops: two runs can make
        # one group, but in new objects.
        self.numbers: dict[tuple[object, ...], int] = {}
        # By the ids of what holds these loops, which is kept: no new object gets them.
        self.seen: dict[tuple[int, ...], tuple[int, list[object]]] = {}
        # This hides the method of the class until remove().
        scheduler.can_fuse = self.can_fuse
        self.scheduler = scheduler

    def remove(self) -> None:
        del self.scheduler.can_fuse

    def can_fuse(
        self,
        node1: BaseSchedulerNode,
        node2: BaseSchedulerNode,
        *args: bool,
        **kwargs: bool,
    ) -> bool:
        def ask() -> bool:
            return self.ask(node1, node2, *args, **kwargs)

        # Only the search for pairs asks like this, can_fuse(node1, node2, can_reorder,
        # check_cycle=False). It asks the most.
        if (
            len(args) != 1
            or kwargs != {"check_cycle": False}
            or not node1.ancestors.isdisjoint(node2.get_operation_names())
            or not node2.ancestors.isdisjoint(node1.get_operation_names())
            or (loops1 := self._loops(node1)) is None
            or (loops2 := self._loops(node2)) is None
        ):
            return ask()
        pair = loops1, loops2
        if pair in self.refused or (*pair, *args) in self.refused:
            return False
        run = fusion_run(self.scheduler, node1, node2)
        if run is not None and run.only_joins(node1, node2):
            return ask()
        # Inductor asks this last, after it has compared all loads and stores. It
        # refuses most nodes that are far apart, whatever they share. (A user's class of
        # choices may take them if they share little.)
        horizontal = HelionChoices.can_fuse_horizontal
        if (
            V.choices.can_fuse_horizontal is horizontal
            and self.scheduler.are_long_distant_nodes(node1, node2)
            and not horizontal(self.scheduler, node1, node2, sys.maxsize)
        ):
            self.refused.add(pair)
            return False
        fuses = ask()
        if not fuses:
            self.refused.add((*pair, *args))
        return fuses

    def _loops(self, node: BaseSchedulerNode) -> int | None:
        """The number for the loops of `node`, None if a "no" can depend on more."""
        # Mixed pairs, lists and users' kernels have rules of their own.
        if type(node) not in (SchedulerNode, FusedSchedulerNode):
            return None
        members = cast("Sequence[SchedulerNode]", node.get_nodes())
        held: list[object] = [node, node.read_writes]
        for member in members:
            # Whether a search stays apart depends on other nodes (search_apart()).
            if (
                not isinstance(member, SchedulerNode)
                or member._body is None
                or member._body.op_counts["bucketize"]
            ):
                return None
            held += (member._body, member.read_writes)
        place = (node.min_order, node.max_order)
        ids = (*place, *map(id, held))
        if ids not in self.seen:
            loops = (
                *place,
                _accesses(node),
                *(
                    (
                        member.get_name(),
                        *map(tuple, member._sizes),
                        *member._body.indexing_exprs.items(),
                        _accesses(member),
                    )
                    for member in members
                ),
            )
            number = self.numbers.setdefault(loops, len(self.numbers))
            self.seen[ids] = number, held
        return self.seen[ids][0]


def _accesses(node: BaseSchedulerNode) -> tuple[frozenset[Dep], frozenset[Dep]]:
    return frozenset(node.read_writes.reads), frozenset(node.read_writes.writes)
