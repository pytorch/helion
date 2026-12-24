"""Layout and placement checks shared by whole rows and groups of columns."""

from __future__ import annotations

from typing import TYPE_CHECKING

import sympy
from torch._inductor.loop_body import MemoryUsageType
from torch._inductor.scheduler import FusedSchedulerNode
from torch.utils._ordered_set import OrderedSet

if TYPE_CHECKING:
    from collections.abc import Sequence

    from torch._inductor.scheduler import BaseSchedulerNode
    from torch._inductor.scheduler import SchedulerNode


def contiguous_product(dot: SchedulerNode, n: int, k: int) -> tuple[str, str] | None:
    """Prove that a[i, :] @ b[j, :] supplies the tile at out[i, j].

    Record the operand names from their indices. The order of the loads
    can change independently of which operand owns each output axis.
    """
    body = dot._body
    i, j = body.iter_vars
    (r,) = body.reduce_vars
    operands = {
        sympy.expand(body.indexing_exprs[read.index_name]): read.buffer_name
        for read in body.memory_usage[MemoryUsageType.LOAD]
    }
    (write,) = body.memory_usage[MemoryUsageType.STORE_REDUCTION]
    if (
        body.indexing_exprs[write.index_name] != n * i + j
        or (lhs := operands.get(k * i + r)) is None
        or (rhs := operands.get(k * j + r)) is None
    ):
        return None
    return lhs, rhs


def private_buffers(
    nodes: Sequence[SchedulerNode], hidden: Sequence[SchedulerNode]
) -> bool:
    """A reduction tile can replace a buffer only for its local users."""
    scheduler = nodes[0].scheduler
    names = OrderedSet(s.get_name() for s in nodes)
    return all(
        scheduler.can_buffer_be_removed_through_fusion(name, names)
        for sn in hidden
        for name in sn.get_buffer_names()
    )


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
