"""Prove that two reductions over the same row can share partials."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING
from typing import TypeGuard

import torch
from torch._inductor.ir import ComputedBuffer
from torch._inductor.virtualized import V
from torch.fx import Node

from .._compiler.online_reduction import shifted_exponential

if TYPE_CHECKING:
    from torch._inductor.scheduler import SchedulerNode


@dataclass(frozen=True)
class OnlineReduction:
    total: str
    exponential: str
    guarded: bool
    # An indexed read of a row already covered by both reductions. When
    # the matrix is returned, leave that read to the original pointwise.
    column: str | None = None
    wrap: bool = False

    @property
    def partials(self) -> tuple[str, ...]:
        return ("peaks", "sums", "selected") if self.column else ("peaks", "sums")


def calls(node: object, target: str, arity: int) -> TypeGuard[Node]:
    return (
        isinstance(node, Node)
        and node.op == "call_method"
        and node.target == target
        and len(node.args) == arity + 1
    )


def reduced_value(sn: SchedulerNode) -> Node | None:
    reductions = sn._body.root_block.graph.find_nodes(
        op="call_method", target="reduction"
    )
    if len(reductions) != 1:
        return None
    _, dtype, src_dtype, _, value = reductions[0].args
    if dtype == src_dtype == torch.float32 and isinstance(value, Node):
        return value
    return None


def reads_buffer(node: object, source: str) -> bool:
    return (
        calls(node, "load", 2)
        and isinstance(node.args[1], str)
        and node.args[1] == source
    )


def _widened_read(node: object, source: str) -> bool:
    return (
        calls(node, "to_dtype", 2)
        and node.args[2] is torch.float32
        and reads_buffer(node.args[1], source)
    )


def _zero_if_infinite(shift: Node, peak: str) -> bool:
    """Both isinf(h) and abs(h) == inf lower to a zero shift for ±inf."""
    if not calls(shift, "where", 3) or not reads_buffer(shift.args[3], peak):
        return False
    test, zero = shift.args[1:3]
    if not calls(zero, "constant", 2) or zero.args[1:] != (0.0, torch.float32):
        return False
    if calls(test, "isinf", 1):
        return reads_buffer(test.args[1], peak)
    return (
        calls(test, "eq", 2)
        and calls(value := test.args[1], "abs", 1)
        and reads_buffer(value.args[1], peak)
        and calls(limit := test.args[2], "constant", 2)
        and limit.args[1:] == (float("inf"), torch.float32)
    )


def online_reduction(
    source: str,
    peak: SchedulerNode,
    total: SchedulerNode,
    finish: SchedulerNode,
    width: int,
) -> OnlineReduction | None:
    """Preserve Inductor's FP32 pair and arbitrary pointwise consumers.

    prepare_softmax_online gives the maximum and sum directly. Other
    lowerings can use the same rescaling law as the CuTe epilogue, with
    or without an explicit guard against shifting by infinity.
    """
    if not isinstance(peak.node, ComputedBuffer) or not isinstance(
        total.node, ComputedBuffer
    ):
        return None
    maximum = peak.node.get_name()
    result = total.node.get_name()
    summed = reduced_value(total)
    if summed is None or not _widened_read(reduced_value(peak), source):
        return None
    guarded = uses_exp2 = False
    if peak.node.get_reduction_type() == "online_softmax_reduce":
        if (
            getattr(peak.node.data, "output_index", None) != 0
            or getattr(total.node.data, "output_index", None) != 1
            or not _widened_read(summed, source)
        ):
            return None
    else:
        shifted = shifted_exponential(summed)
        if shifted is None:
            return None
        value, shift, uses_exp2 = shifted
        if not _widened_read(value, source):
            return None
        guarded = _zero_if_infinite(shift, maximum)
        if not guarded and not reads_buffer(shift, maximum):
            return None

    body = finish._body
    (i,) = body.iter_vars
    graph = body.root_block.graph

    def address(index: object) -> object:
        if (
            isinstance(index, Node)
            and index.target == "get_index"
            and len(index.args) == 1
            and isinstance(index.args[0], str)
        ):
            return body.indexing_exprs.get(index.args[0])
        return None

    selected = False
    column = None
    wrap = False
    for node in graph.find_nodes(op="call_method", target="load"):
        _, name, index = node.args
        addr = address(index)
        if name in (maximum, result) and addr != i:
            return None
        if name == source:
            if (
                selected
                or len(body.indirect_vars) != 1
                or body.indirect_var_ranges.get(body.indirect_vars[0]) != width
                or addr != i * width + body.indirect_vars[0]
            ):
                return None
            selected = True
    if selected:
        (setter,) = graph.find_nodes(op="call_module", target="set_indirect0")
        (idx,) = setter.args
        # y[arange(m), -1] selects the last column. Comparing the raw
        # -1 with tile_x.index selects nothing. LoopBody keeps wrap_neg
        # on the indirect setter's clone, outside the scalar FX graph.
        wrap = body.submodules["set_indirect0"].clone.keywords["wrap_neg"]
        # take_along_dim normalizes the column before indexing.
        if calls(idx, "remainder", 2):
            _, idx, bound = idx.args
            if not calls(bound, "constant", 2) or bound.args[1:] != (
                width,
                torch.int64,
            ):
                return None
            wrap = True
        if (
            not calls(idx, "load", 2)
            or address(idx.args[2]) != i
            or not isinstance(column := idx.args[1], str)
        ):
            return None
        labels = V.graph.try_get_buffer(column)
        if (
            labels is None
            or labels.get_dtype() != torch.int64
            or labels.get_size() != [body.var_ranges[i]]
            or not labels.get_layout().is_contiguous()
            or labels.get_layout().offset != 0
        ):
            return None
    if source in V.graph.get_output_names():
        column = None
    return OnlineReduction(
        result, "exp2" if uses_exp2 else "exp", guarded, column, wrap
    )
