"""Stores of matmul results on AMD CDNA (``Config.flatten_dot_stores``).

Triton's AMD backend stores a tile computed from a dot accumulator straight
from the MFMA register layout: its ``OptimizeEpilogue`` pass removes the
layout conversion in front of a ``tt.store`` whose value is a chain of
single-operand elementwise ops on a converted MFMA tensor.  With the 16x16
MFMA layout each lane then writes 8 bytes per row, 16 rows apart (a 256x256
fp16 tile becomes 32 ``buffer_store_dwordx2`` a thread).  Storing the tile as
a flat 1-D tensor instead leaves a reshape in that chain, which the pattern
does not match: the backend converts the tile through shared memory and each
lane writes 16 contiguous bytes (``global_store_dwordx4``), which also lets a
``.cs`` (non-temporal) store skip the write-back that the cache otherwise pays
later.  The values and addresses stored are the same either way.

Which form is faster depends on the tile, the MFMA size (the 32x32 layout
already stores 16 bytes a lane through lane permutes) and the epilogue, so it
is a tunable, offered where a store writes a dot result.
"""

from __future__ import annotations

import operator
from typing import TYPE_CHECKING

import torch

from ...language import _tracing_ops
from ...language import memory_ops
from ..device_ir_analysis import matmul_operand_positions

if TYPE_CHECKING:
    from collections.abc import Iterable
    from collections.abc import Sequence

    from ..device_ir import GraphInfo

_LOOP_TARGETS = (_tracing_ops._for_loop, _tracing_ops._for_loop_step)


def stores_dot_result(store: torch.fx.Node, graphs: Sequence[GraphInfo]) -> bool:
    """Whether ``store`` (an ``hl.store`` node) writes a value computed from a
    dot accumulator by pointwise ops (casts included), possibly carried out of
    the loops that accumulate it.  ``graphs`` is the list that holds
    ``store``'s graph: loop nodes name their bodies by index into it."""
    dot_targets = matmul_operand_positions()
    value = store.args[2]
    pending = [value] if isinstance(value, torch.fx.Node) else []
    seen: set[torch.fx.Node] = set()
    while pending:
        node = pending.pop()
        if node in seen or node.op != "call_function":
            continue
        seen.add(node)
        target = node.target
        if target in dot_targets:
            return True
        if target is _tracing_ops._phi or (
            isinstance(target, torch._ops.OpOverload)
            and torch.Tag.pointwise in target.tags
        ):
            pending.extend(
                arg
                for arg in node.all_input_nodes
                if isinstance(arg.meta.get("val"), torch.Tensor)
            )
        elif target is operator.getitem:
            loop, index = node.args
            if isinstance(loop, torch.fx.Node) and loop.target in _LOOP_TARGETS:
                graph_id = loop.args[0]
                assert isinstance(graph_id, int) and isinstance(index, int)
                (outputs,) = graphs[graph_id].graph.output_node().args
                assert isinstance(outputs, (list, tuple))
                result = outputs[index]
                if isinstance(result, torch.fx.Node):
                    pending.append(result)
    return False


def has_dot_store(graphs: Sequence[GraphInfo]) -> bool:
    """Whether any store in ``graphs`` writes a dot result (``stores_dot_result``)."""
    return any(stores_dot_result(node, graphs) for node in _stores(graphs))


def _stores(graphs: Iterable[GraphInfo]) -> Iterable[torch.fx.Node]:
    for info in graphs:
        for node in info.graph.nodes:
            if node.op == "call_function" and node.target is memory_ops.store:
                yield node
