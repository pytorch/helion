"""Groups that Inductor's pairwise fusion cannot form."""

from __future__ import annotations

from typing import TYPE_CHECKING

from torch._inductor.scheduler import FusedSchedulerNode

if TYPE_CHECKING:
    from collections.abc import Sequence

    from torch._inductor.scheduler import BaseSchedulerNode


def fuse_group(
    anchor: BaseSchedulerNode, nodes: Sequence[BaseSchedulerNode]
) -> FusedSchedulerNode:
    """Keep the placement and lookup updates of Scheduler.fuse_two_nodes.

    The complete group has already passed the placement check. Pairwise
    fusion would try to reindex an intermediate with a different width.
    """
    scheduler = anchor.scheduler
    group = FusedSchedulerNode(scheduler, list(nodes))
    scheduler.name_to_fused_node.update({n.get_name(): group for n in nodes})
    scheduler.node_to_stream[group] = scheduler.get_node_stream(anchor)
    scheduler.node_to_mempool[group] = scheduler.node_to_mempool.get(anchor)
    return group
