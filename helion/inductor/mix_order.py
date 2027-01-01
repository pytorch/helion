"""Sums over x in the loop of a sum over r of the same [x, r] array.

Inductor fuses the two only if neither needs the other (MixOrderReduction). For
    y = x * x.sum(-1, keepdim=True); return y, y.sum(0)
one loop can do more. It finishes the sum over r at each x, and the sum over x then
takes the y that the loop has computed (HelionScheduling.codegen_mix_order_reduction()):
    for tile_x in hl.tile(128):
        tmp0 = in0[tile_y, tile_x, :]
        tmp1 = torch.sum(tmp0, -1)
        tmp2 = tmp0 * tmp1.reshape([tile_y, tile_x, 1])
        out0[tile_y, tile_x, :] = tmp2
        part0 = part0 + torch.sum(tmp2, 1)
This module says which sums can do that. Whether they should is for the count of what
the kernels load and store (fusion_plan)."""

from __future__ import annotations

import copy
from typing import TYPE_CHECKING
from typing import cast

import sympy
import torch
from torch._inductor import config as inductor_config
from torch._inductor.dependencies import MemoryDep
from torch._inductor.scheduler import FusedMixOrderReductions
from torch._inductor.scheduler import FusedSchedulerNode
from torch._inductor.scheduler import MixOrderReduction
from torch._inductor.scheduler import SchedulerNode
from torch._inductor.utils import sympy_product
from torch._inductor.virtualized import V
from torch.utils._ordered_set import OrderedSet

from . import config
from .choices import HelionChoices
from .choices import is_split
from .support import MIX_ORDER_PLAN

if TYPE_CHECKING:
    from collections.abc import Iterable

    from torch._inductor.dependencies import Dep
    from torch._inductor.ir import ComputedBuffer
    from torch._inductor.scheduler import BaseSchedulerNode
    from torch._inductor.scheduler import Scheduler


def sums_over_x(nodes: Iterable[BaseSchedulerNode]) -> list[SchedulerNode]:
    """The split sums over x beside a reduction over r of as many [x, r].

    Not products or maxima. A loop leaves one partial result for each split, and for
    these PyTorch finishes them itself, with a kernel that is slow here
    (HelionKernel.partial_reductions()). For
        y = x * x.sum(-1, True); return y, y.prod(0)
    of 24576 rows of 300 bf16 values, one loop took 22.2 us and two kernels 12.9 us
    (GB300)."""
    members = [
        node
        for group in nodes
        for node in group.get_nodes()
        if isinstance(node, SchedulerNode) and node.is_gpu() and node.is_reduction()
    ]
    # By [x, r]. Of a split, the sizes before it was split.
    rows = {
        tuple(MixOrderReduction.get_numel_rnumel(node))
        for node in members
        if not is_split(node)
    }
    return [
        node
        for node in members
        if is_split(node)
        and cast("ComputedBuffer", node.node).get_reduction_type() == "sum"
        and tuple(reversed(MixOrderReduction.get_numel_rnumel(node))) in rows
    ]


def loop_term(node: SchedulerNode) -> SchedulerNode:
    """What the loop over [x, r] runs for `node`, a reduction over x: the pointwise
    node that SIMDScheduling._codegen_mix_order_reduction() makes of it."""
    term = copy.copy(node)
    term.node = copy.copy(node.node)
    term.cancel_reduction_split()
    # What the node waits for without a load, such as a write in place.
    waits = OrderedSet(
        dep for dep in node.read_writes.reads if not isinstance(dep, MemoryDep)
    )
    term.set_read_writes(term.read_writes.with_read(waits))
    # In a body of its own, as the next step changes it in place.
    term.apply_new_loop_order(range(len(term.get_ranges()[0])))
    term.extract_pw_from_reduction()
    term.swap_pw_red_dimension()
    return term


def _accesses(deps: Iterable[Dep]) -> set[Dep]:
    """`deps` in a form that is equal for the same elements of an array in one order."""
    return {dep.normalize() for dep in deps if isinstance(dep, MemoryDep)}


def _arrays(term: SchedulerNode) -> list[tuple[Dep, int]]:
    """The arrays of [x, r] that `term` reads, as _accesses(), and their bytes."""
    size = sympy_product(term.get_ranges()[0])
    return [
        (dep.normalize(), term.scheduler.dep_size_hint(dep))
        for dep in term.read_writes.reads
        if isinstance(dep, MemoryDep) and dep.get_numel() == size
    ]


def _in_one_kernel(
    first: BaseSchedulerNode, last: BaseSchedulerNode, reads: BaseSchedulerNode
) -> bool:
    """What Inductor asks of any two nodes that it fuses, for `last` with the loads of
    `reads`: `first` does not wait for `last`, no kernel between them does, and `first`
    has what `last` needs of it at the same index."""
    scheduler = first.scheduler
    return (
        not scheduler._fusion_blocked_by_placement(first, last)
        and not last.get_operation_names() & first.ancestors
        and not scheduler.will_fusion_create_cycle(first, last)
        and scheduler.can_fuse_vertical(first, reads)
    )


def _can_join(
    rows: BaseSchedulerNode, node: SchedulerNode, term: SchedulerNode
) -> bool:
    """Whether the loop of `rows`, a kernel of reductions over r, can run `node` too,
    beside the reductions over x that joined it before."""
    # Helion has no fast layout yet for such a loop where a row is reduced with
    # anything but a sum, as with the amax of a softmax:
    #     for tile_x in hl.tile(32):
    #         tmp0 = in0[tile_y, tile_x, :]
    #         tmp1 = torch.amax(tmp0, -1)
    # It would run the rows one after another, slower than a kernel for each.
    if any(
        member.is_reduction()
        and cast("ComputedBuffer", member.node).get_reduction_type() != "sum"
        for member in rows.get_nodes()
    ):
        return False
    # Rows summed in float64 can be much slower in such a loop, too. For an x of 300032
    # rows in float64, Triton runs
    #     y = x.float() * x.sum(-1, True).float(); return y, y.sum(0)
    # at 0.75x with 64 values a row and at 0.44x to 0.64x with 192, against a kernel for
    # each sum (GB300). With 512 it gained up to 1.08x: a limit on the length would be
    # fitted to these three. CuTe takes only float32 sums, by has_fast_rows().
    if any(
        member.is_reduction()
        and cast("ComputedBuffer", member.node).get_dtype() == torch.float64
        for member in rows.get_nodes()
    ):
        return False
    # Under CuTe, a loop over rows of up to 64 values can be much slower than a kernel
    # for each sum. On a GB300 it runs
    #     y = x * x.sum(-1, True); return y, y.sum(0)
    # of 24 values and 2097152 rows at 0.59x, and a LayerNorm's backward of 64 values and
    # 232965 rows at 0.78x. A split runs its rows, up to 128, one after another, and a
    # short row keeps few threads busy.
    _, r = MixOrderReduction.get_numel_rnumel(rows)
    if config.backend == "cute" and isinstance(r, sympy.Integer) and r <= 64:
        return False
    scheduler = rows.scheduler
    kernel = scheduler.get_fused_node(rows)
    # Only HelionChoices.can_fuse() makes a sum wait for its loop. Another class of
    # choices (V.set_choices_handler()) may have fused it before.
    if scheduler.get_fused_node(node) is not node:
        return False
    if not _in_one_kernel(kernel, node, term):
        return False
    # Inductor lets a kernel join a mixed pair only up to so many loads.
    limit = inductor_config.triton.mix_order_reduction_max_reads
    used = kernel.read_writes.buffer_names() | term.read_writes.buffer_names()
    computed = kernel.get_buffer_names() | term.get_buffer_names()
    if 0 < limit < len(used - computed):
        return False
    # Inductor's check of a mixed pair, but for its condition that neither needs the
    # other. What the kernel computes is as good as a load that they share.
    tile, alone = copy.copy(rows), copy.copy(node)
    tile.set_read_writes(rows.read_writes.with_read(rows.read_writes.writes))
    alone.ancestors = OrderedSet()
    return (
        HelionChoices.mix_order_reductions(tile, alone)
        or MixOrderReduction.can_fuse(tile, alone)
    ) and V.choices.can_fuse(scheduler, kernel, node, MixOrderReduction.get_numel(rows))


def _fuse_leftovers(
    scheduler: Scheduler,
    kernels: OrderedSet[BaseSchedulerNode],
    sums: Iterable[SchedulerNode],
) -> None:
    """Fuse what a pair leaves of the kernels that finished its `sums` over x. For
        return y, y.sum(0) * a, (y * x).sum(0) * b
    each product is in the last kernel of its sum. The pair finishes the sums by itself,
    and two kernels are left:
        out0[tile_x] = in0[tile_x] * in1[tile_x]
    Inductor does not fuse them, as they share no data. But both loop over the same r,
    so one launch can run them. (A cast is not left: the launch that finishes the sums
    takes it, HelionKernel.partial_reductions().)"""
    finishes = [
        cast("BaseSchedulerNode", node.get_outputs()[0].users[0].node) for node in sums
    ]
    buffers = inductor_config.max_fusion_unique_io_buffers
    first = None
    for last in dict.fromkeys(map(scheduler.get_fused_node, finishes)):
        # A kernel of one node is the sum alone. A pair stays as it is.
        if type(last) is not FusedSchedulerNode:
            continue
        if first is None:
            first = last
        elif (
            _in_one_kernel(first, last, last)
            and scheduler.get_backend(first.get_device()).can_fuse_horizontal(
                first, last
            )
            # Inductor's limits for a kernel. Its own check of them,
            # V.choices.can_fuse(), refuses kernels that share no data.
            and len(first.get_nodes()) + len(last.get_nodes())
            <= inductor_config.max_fusion_size
            and (
                buffers is None
                or not scheduler.fusion_prevent_too_many_reads_and_writes(
                    first, last, buffers
                )
            )
        ):
            first = scheduler.fuse_two_nodes(first, last, kernels)


def _place_as(kernel: BaseSchedulerNode, rows: BaseSchedulerNode) -> None:
    """Give `kernel` the CUDA stream and memory pool of `rows`, which it runs."""
    scheduler = rows.scheduler
    scheduler.node_to_stream[kernel] = scheduler.get_node_stream(rows)
    scheduler.node_to_mempool[kernel] = scheduler.node_to_mempool.get(rows)


def in_order(
    scheduler: Scheduler, kernels: Iterable[BaseSchedulerNode]
) -> list[BaseSchedulerNode]:
    """`kernels` as they can run, in the order of the graph as far as that goes."""
    return scheduler.topological_sort_schedule(
        sorted(kernels, key=lambda kernel: kernel.min_order)
    )


def join_sums_over_x(
    scheduler: Scheduler,
    nodes: list[BaseSchedulerNode],
    sums: Iterable[SchedulerNode],
) -> list[BaseSchedulerNode]:
    """Put each of `sums` into the loop of a kernel among `nodes` that can run it, the
    one that has the most of what it reads."""
    joined: dict[BaseSchedulerNode, list[SchedulerNode]] = {
        node: []
        for node in nodes
        if isinstance(node, (SchedulerNode, FusedSchedulerNode))
        and node.is_gpu()
        and node.is_reduction()
        # A kernel of splits has no loop over rows. If it has several arrays of other
        # sizes, PyTorch 2.16 raises an error for the question below.
        and not MixOrderReduction.is_split_reduction(node)
    }
    # What each loop over rows loads or computes, once for all sums.
    accesses = {rows: _accesses(rows.read_writes.reads_and_writes()) for rows in joined}
    for node in sums:
        term = loop_term(node)
        arrays = _arrays(term)
        most, best = 0, None
        for rows, found in accesses.items():
            # What the loop loads or computes at the index where `term` reads it.
            shared = sum(size for dep, size in arrays if dep in found)
            if (
                shared > most
                and MixOrderReduction.has_mix_reduction_orders(rows, node)
                and _can_join(rows, node, term)
            ):
                most, best = shared, rows
        if best is None:
            continue
        joined[best].append(node)
        kernel = FusedSchedulerNode(scheduler, [*best.get_nodes(), *joined[best]])
        for name in kernel.get_operation_names():
            scheduler.name_to_fused_node[name] = kernel
        _place_as(kernel, best)
    # Inductor's check refuses a kernel that is a pair already, so they pair up last.
    kernels = OrderedSet(nodes)
    for rows, others in joined.items():
        if not others:
            continue
        over_x = (
            FusedSchedulerNode(scheduler, list(others)) if others[1:] else others[0]
        )
        if MIX_ORDER_PLAN:
            # pyrefly: ignore [unexpected-keyword]
            pair = FusedMixOrderReductions(rows, over_x, row_groups=1)
        else:
            # pyrefly: ignore [missing-argument]
            pair = FusedMixOrderReductions(rows, over_x)
        for node in (rows, *others):
            kernels.remove(node)
        kernels.add(pair)
        for name in pair.get_operation_names():
            scheduler.name_to_fused_node[name] = pair
        _place_as(pair, rows)
        _fuse_leftovers(scheduler, kernels, others)
    return in_order(scheduler, kernels)
