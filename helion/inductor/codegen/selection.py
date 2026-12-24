"""Whole-row sorted selections inside a persistent reduction."""

from __future__ import annotations

import math
from typing import TYPE_CHECKING
from typing import Any

import sympy
import torch
from torch._inductor.ir import ComputedBuffer
from torch._inductor.loop_body import MemoryUsageType
from torch._inductor.ops_handler import WrapperHandler
from torch._inductor.scheduler import SchedulerNode
from torch._inductor.virtualized import V
from torch.utils._ordered_set import OrderedSet

from ..row_fusion import contiguous_product
from .kernel import RowKernel

if TYPE_CHECKING:
    from collections.abc import Sequence

    from torch._inductor.codegen.common import CSEVariable
    from torch._inductor.scheduler import BaseSchedulerNode

    from ..selection import Selection


class RowOperations(WrapperHandler):
    """Replay Inductor's reductions and pointwise expressions on a row tile.

    Both projections share a single tuple assignment. Emitting the usual
    tmp = torch.topk(...); tmp[0] indexes a tile in Helion.
    """

    def __init__(self, kernel: SelectionKernel, values: dict[str, CSEVariable]) -> None:
        super().__init__(V.get_ops_handler())
        self.kernel = kernel
        self.values = values
        self.picks = {}

    def load(self, name: str, index: sympy.Expr) -> CSEVariable:
        return self.values[name]

    def _default(self, name: str, args: tuple[Any, ...], kwargs: dict[str, Any]) -> Any:  # noqa: ANN401
        if name == "reduction" and args[2] in ("topk", "topk_index"):
            src = args[3]
            if src not in self.picks:
                pair = tuple(
                    self.kernel.cse.newvar(dtype=dt, shape=("tile_x", "tile_r"))
                    for dt in (torch.float32, torch.int64)
                )
                self.kernel.compute.writeline(
                    f"{pair[0]}, {pair[1]} = torch.topk({src}, {self.kernel.rank_count}, -1)"
                )
                self.picks[src] = pair
            return self.picks[src][int(args[2] == "topk_index")]
        if name in ("store", "store_reduction"):
            self.values[args[0]] = args[2]
            return None
        return super()._default(name, args, kwargs)


class SelectionKernel(RowKernel):
    def emit(self, nodes: Sequence[BaseSchedulerNode], selection: Selection) -> None:
        m = math.prod(map(int, selection.ranges[:-1]))
        n = int(selection.reduction_ranges[0])
        self.rank_count = k = int(selection.ranges[-1])
        fused_names = OrderedSet(sn.get_name() for sn in nodes)
        self.store_buffer_names.update(
            name for sn in nodes for name in sn.get_buffer_names()
        )
        c = self.body
        values = {}
        first = nodes[0]
        assert isinstance(first, SchedulerNode) and isinstance(
            first.node, ComputedBuffer
        )
        c.writeline(f"for tile_x in hl.tile({m}):")
        with c.indent():
            if first.is_native_matmul():
                self.half_dot_dtypes.add(torch.bfloat16)
                source = first.node.get_name()
                inner = int(first.get_ranges()[1][0])
                operands = contiguous_product(first, n, inner)
                assert operands is not None
                a = self.argument(operands[0], m, inner)
                b = self.argument(operands[1], n, inner)
                c.writeline(f"acc = hl.zeros([tile_x, {n}], dtype=torch.float32)")
                c.writeline(f"for tile_r in hl.tile({inner}):")
                with c.indent():
                    c.writeline(
                        f"acc = torch.addmm(acc, {a}[tile_x, tile_r], {b}[:, tile_r].T)"
                    )
                expr = "acc"
                replay = nodes[1:]
            else:
                (source,) = first.node.get_read_names()
                read = first._body.memory_usage[MemoryUsageType.LOAD][0]
                access = first._body.indexing_exprs[read.index_name]
                offset = access.xreplace(
                    dict.fromkeys(first._body.var_ranges, sympy.S.Zero)
                )
                a = self.argument(source, m, n, offset=offset)
                expr = f"{a}[tile_x, :]"
                replay = nodes
            values[source] = self.cse.generate(
                self.compute, expr, dtype=torch.float32, shape=("tile_x", "tile_r")
            )
            with V.set_ops_handler(RowOperations(self, values)):
                for node in replay:
                    assert isinstance(node, SchedulerNode)
                    body = node._body
                    body([sympy.Dummy("coord", integer=True) for _ in body.var_ranges])
            c.splice(self.compute)
            self.compute.clear()
            for sn in nodes:
                assert isinstance(sn.node, ComputedBuffer)
                name = sn.node.get_name()
                if sn.scheduler.can_buffer_be_removed_through_fusion(name, fused_names):
                    continue
                out = self.argument(name, m, k, output=True)
                c.writeline(f"{out}[tile_x, :] = {values[name]}")
