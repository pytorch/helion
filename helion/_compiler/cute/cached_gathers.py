"""Where ``cute_cached_gathers`` is offered: reduction kernels that gather.

``fuse_two_pass_loads`` caches a rolled reduction's first-sweep loads in
registers for its later sweeps.  Under ``cute_cached_gathers`` it also caches
a gather through a loaded index (``in1[tmp0]`` with ``tmp0 = in0[...]``: an
embedding row through a token id, a relative-position bias through its index
table), which a later sweep that loads the same index element reads from the
cache instead of gathering again.  The gathered values then stay live across
the sweeps, so the knob is off by default and the search decides where the
saved loads are worth the registers.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch

from ...language.memory_ops import load
from ..inductor_lowering import ReductionLowering

if TYPE_CHECKING:
    from ..device_ir import DeviceIR


def has_loaded_index_gathers(device_ir: DeviceIR) -> bool:
    """Whether a reduction kernel loads through a value it loads: an
    ``hl.load`` in a graph with a reduction whose subscript depends on the
    value of another ``hl.load`` of that graph (through any op).  Structure
    only, so ``cute_cached_gathers`` is offered at every shape of such a
    kernel, also where the index comes through an op the fuser cannot key;
    whether a config's sweeps cache the gather is the fuser's to decide at
    codegen, and a config it declines renders as without the knob."""
    for info in device_ir.graphs:
        graph = info.graph
        if not any(
            isinstance(node.meta.get("lowering"), ReductionLowering)
            for node in graph.nodes
        ):
            continue
        loads = set(graph.find_nodes(op="call_function", target=load))
        for node in loads:
            if len(node.args) < 2:
                continue
            index = node.args[1]
            parts = index if isinstance(index, (list, tuple)) else [index]
            if any(_reads_load(part, loads) for part in parts):
                return True
    return False


def _reads_load(value: object, loads: set[torch.fx.Node]) -> bool:
    """Whether ``value`` (a subscript part) is or depends on one of
    ``loads``."""
    if not isinstance(value, torch.fx.Node):
        return False
    seen: set[torch.fx.Node] = set()
    pending = [value]
    while pending:
        node = pending.pop()
        if node in loads:
            return True
        if node in seen:
            continue
        seen.add(node)
        pending.extend(node.all_input_nodes)
    return False
