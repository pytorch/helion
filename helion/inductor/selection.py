"""Keep adjacent whole-row reductions together across a change of row width."""

from __future__ import annotations

import math
from typing import TypeGuard

import sympy
import torch
from torch._inductor import ir
from torch._inductor.ir import ComputedBuffer
from torch._inductor.loop_body import MemoryUsageType
from torch._inductor.scheduler import BaseSchedulerNode
from torch._inductor.scheduler import SchedulerNode

from .._compiler.online_reduction import shifted_exponential
from .online_reduction import calls
from .online_reduction import reads_buffer
from .online_reduction import reduced_value
from .row_fusion import fuse_group
from .row_fusion import private_buffers


class Selection(ir.Reduction):
    """One projection of (values, indices), reducing N into K ordered slots."""


def is_selection(sn: BaseSchedulerNode) -> TypeGuard[SchedulerNode]:
    return (
        isinstance(sn, SchedulerNode)
        and isinstance(sn.node, ComputedBuffer)
        and isinstance(sn.node.data, Selection)
    )


def same_selection(a: SchedulerNode, b: SchedulerNode) -> bool:
    """A single v, i = torch.topk(x, k) must read the same x at the same offset."""
    return (
        a.get_ranges() == b.get_ranges()
        and a.read_writes.reads == b.read_writes.reads
        and a._body.indexing_exprs == b._body.indexing_exprs
    )


def _row_ops(
    group: BaseSchedulerNode, m: int, width: int, inputs: set[str]
) -> list[SchedulerNode]:
    """Replaying a load as a local requires exactly the producer's address.

    For example v / v.sum(-1, True) reads v[row, col] and s[row].
    Replacing v[row, 0] by the whole local tile v would silently broadcast
    the wrong element. Leave views with that indexing to normal codegen.
    """
    rows = dict.fromkeys(inputs, False)
    nodes: list[SchedulerNode] = []
    for sn in group.get_nodes():
        if not isinstance(sn, SchedulerNode) or not isinstance(sn.node, ComputedBuffer):
            return []
        if sn.has_aliasing_or_mutation():
            return []
        body = sn._body
        kind = sn.node.get_reduction_type()
        if (
            not all(isinstance(i, sympy.Integer) for i in body.var_ranges.values())
            or list(body.var_ranges.values()) != [m, width]
            or (kind and list(body.reduce_vars) != list(body.var_ranges)[-1:])
            or body.op_counts.keys()
            - {
                "output",
                "load",
                "store",
                "store_reduction",
                "reduction",
                "sub",
                "exp",
                "add",
                "mul",
                "truediv",
                "to_dtype",
                "reciprocal",
            }
            or kind not in (None, "sum", "max", "min", "online_softmax_reduce")
        ):
            return []
        row, col = body.var_ranges
        matrix = row * width + col
        usage = body.memory_usage
        stores = usage[
            MemoryUsageType.STORE_REDUCTION if kind else MemoryUsageType.STORE
        ]
        if len(stores) != 1 or body.indexing_exprs[stores[0].index_name] != (
            row if kind else matrix
        ):
            return []
        for read in usage[MemoryUsageType.LOAD]:
            if read.buffer_name not in rows or body.indexing_exprs[read.index_name] != (
                row if rows[read.buffer_name] else matrix
            ):
                return []
        rows[sn.node.get_name()] = bool(kind)
        nodes.append(sn)
    return nodes if nodes and not nodes[-1].is_reduction() else []


def _stored_value(sn: SchedulerNode) -> object:
    stores = [n for n in sn._body.root_block.graph.nodes if n.target == "store"]
    if len(stores) == 1 and calls(stores[0], "store", 4):
        return stores[0].args[3]
    return None


def _online_projection(before: list[SchedulerNode], source: str) -> bool:
    """Only the online pair supports selecting after a dependent MMA reduction.

    (x.sum(-1, True) - x).topk(k) needs the sum before the first
    comparison. Leave the product separate for such rows.
    """
    if len(before) != 3:
        return False
    peak, total, finish = before
    for i, sn in enumerate((peak, total)):
        if (
            not isinstance(sn.node, ComputedBuffer)
            or sn.node.get_reduction_type() != "online_softmax_reduce"
            or getattr(sn.node.data, "output_index", None) != i
            or not reads_buffer(reduced_value(sn), source)
        ):
            return False
    value = _stored_value(finish)
    if not calls(value, "mul", 2):
        return False
    numerator, inverse = value.args[1:]
    return (
        isinstance(numerator, torch.fx.Node)
        and (shift := shifted_exponential(numerator)) is not None
        and not shift[2]
        and reads_buffer(shift[0], source)
        and reads_buffer(shift[1], next(iter(peak.get_buffer_names())))
        and calls(inverse, "reciprocal", 1)
        and reads_buffer(inverse.args[1], next(iter(total.get_buffer_names())))
    )


def _selection_store(
    after: list[SchedulerNode], picked: dict[str, torch.dtype]
) -> bool:
    """Stores understood by the staged epilogue: narrow indices and normalized values."""
    if not after:
        return False
    expr = _stored_value(after[-1])
    if len(after) == 1:
        return (
            calls(expr, "to_dtype", 2)
            and expr.args[2] is torch.int32
            and any(
                dt == torch.int64 and reads_buffer(expr.args[1], name)
                for name, dt in picked.items()
            )
        )
    total = after[0]
    return (
        len(after) == 2
        and isinstance(total.node, ComputedBuffer)
        and total.node.get_reduction_type() == "sum"
        and calls(expr, "truediv", 2)
        and reads_buffer(expr.args[2], total.node.get_name())
        and any(
            dt == torch.float32
            and reads_buffer(expr.args[1], name)
            and reads_buffer(reduced_value(total), name)
            for name, dt in picked.items()
        )
    )


def _adjacent(a: BaseSchedulerNode, b: BaseSchedulerNode) -> bool:
    return (
        a.get_device() == b.get_device()
        and not a.scheduler._fusion_blocked_by_placement(a, b)
    )


def fuse_selections(nodes: list[BaseSchedulerNode]) -> list[BaseSchedulerNode]:
    """Inductor's pairwise fusion cannot cross [rows, n] -> [rows, k]."""
    from .choices import HelionChoices

    result: list[BaseSchedulerNode] = []
    skip = 0
    for i, g in enumerate(nodes):
        if i < skip:
            continue
        picks = [sn for sn in g.get_nodes() if is_selection(sn)]
        if not picks or len(picks) != len(g.get_nodes()):
            result.append(g)
            continue
        op = picks[0].node
        assert isinstance(op, ComputedBuffer) and isinstance(op.data, Selection)
        s = op.data
        m = math.prod(map(int, s.ranges[:-1]))
        n = int(s.reduction_ranges[0])
        k = int(s.ranges[-1])
        (src,) = op.get_read_names()
        group = list(picks)
        before: list[SchedulerNode] = []
        if result and _adjacent(g, result[-1]):
            producer = result[-1]
            lead = producer.get_nodes()[0].node
            reads = lead.get_read_names() if isinstance(lead, ComputedBuffer) else set()
            if len(reads) == 1 and src in producer.get_buffer_names():
                prev = _row_ops(producer, m, n, set(reads))
                if (
                    prev
                    and src in prev[-1].get_buffer_names()
                    and all(
                        isinstance(v.node, ComputedBuffer)
                        and v.node.get_dtype() == torch.float32
                        and not v._body.op_counts["to_dtype"]
                        for v in prev
                    )
                    and private_buffers([*prev, *picks], prev)
                ):
                    result.pop()
                    before = prev
                    group = prev + group
        picked = {
            v.node.get_name(): v.node.get_dtype()
            for v in picks
            if isinstance(v.node, ComputedBuffer)
        }
        for j in range(i + 1, len(nodes)):
            after = nodes[j]
            if not _adjacent(g, after):
                break
            members = _row_ops(after, m, k, set(picked))
            if not _selection_store(members, picked) or not private_buffers(
                [*group, *members], members[:-1]
            ):
                break
            group.extend(members)
            skip = j + 1
        if (
            result
            and isinstance(dot := result[-1], SchedulerNode)
            and isinstance(dot.node, ComputedBuffer)
        ):
            name = dot.node.get_name()
            if (
                _adjacent(g, dot)
                and isinstance(group[0].node, ComputedBuffer)
                and group[0].node.get_read_names() == {name}
                and HelionChoices.select_from_product(dot, m, n)
                and (not before or _online_projection(before, name))
                and private_buffers([dot, *group], [dot])
            ):
                result.pop()
                group.insert(0, dot)
        if len(group) == len(picks):
            result.append(g)
            continue
        result.append(fuse_group(g, group))
    return result
