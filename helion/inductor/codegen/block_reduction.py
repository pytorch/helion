"""Codegen for a dot with a fixed local reduction and broadcast."""

from __future__ import annotations

import operator
from typing import TYPE_CHECKING
from typing import Any

import sympy
import torch
from torch._inductor.ops_handler import WrapperHandler
from torch._inductor.virtualized import V

from ..block_reduction import COLUMN
from ..block_reduction import ROW
from .kernel import RowKernel

if TYPE_CHECKING:
    from collections.abc import Sequence

    from torch._inductor.codegen.common import CSEVariable
    from torch._inductor.scheduler import SchedulerNode

    from ..block_reduction import BlockReduction


class BlockKernel(RowKernel):
    def codegen_blocks(
        self, plan: BlockReduction, nodes: Sequence[SchedulerNode]
    ) -> None:
        self.store_buffer_names.update(
            name for sn in nodes for name in sn.get_buffer_names()
        )
        self.half_dot_dtypes.add(plan.dtype)
        m, h, k, d = plan.m, plan.groups, plan.k, plan.columns
        inner = (d, plan.lanes) if plan.lanes > 1 else (d,)
        a = self.argument(plan.lhs, m, k)
        b = self.argument(plan.rhs, h, *inner, k)
        (dest,) = nodes[-1].get_buffer_names()
        out = self.argument(dest, m, h, *inner, output=True)
        code = self.body
        code.writeline(
            f"for tile_y, tile_x in hl.tile([{h}, {m}], block_size=[1, None]):"
        )
        with code.indent():
            lanes = range(plan.lanes)
            slots = [f", {j}" if plan.lanes > 1 else "" for j in lanes]
            for j in lanes:
                code.writeline(f"acc{j} = hl.zeros([tile_x, {d}], dtype=torch.float32)")
            code.writeline(f"for tile_r in hl.tile({k}):")
            with code.indent():
                code.writeline(f"lhs = {a}[tile_x, tile_r]")
                for j in lanes:
                    rhs = f"{b}[tile_y.begin, :{slots[j]}, tile_r].T"
                    code.writeline(f"acc{j} = torch.addmm(acc{j}, lhs, {rhs})")
            # After K, tile_x holds rows and the local reduction is the last axis.
            self.axes = ("x", "r0_")
            ops = BlockBody(self, plan, nodes)
            with V.set_ops_handler(ops):
                for node in nodes[1:]:
                    ops.replay(node)
            code.splice(self.compute)
            self.compute.clear()
            for j in lanes:
                value = ops.tiles[dest][j]
                code.writeline(
                    f"{out}[tile_x, tile_y.begin, :{slots[j]}] = {value}.to({plan.dtype})"
                )


class BlockBody(WrapperHandler):
    """Replay the original scalar operations on the accumulator columns.

    Two interleaved column sets use two logical dots. The backend loads
    both sets together and issues a single MMA, so each adjacent pair is
    available to either branch of a pointwise body.
    """

    def __init__(
        self, kernel: BlockKernel, plan: BlockReduction, nodes: Sequence[SchedulerNode]
    ) -> None:
        super().__init__(V.get_ops_handler())
        self.kernel = kernel
        self.plan = plan
        (product,) = nodes[0].get_buffer_names()
        (self.statistic,) = nodes[1].get_buffer_names()
        self.tiles = {
            product: [
                kernel.cse.generate(
                    kernel.compute,
                    f"acc{i}.to({plan.dtype}).to(torch.float32)",
                    dtype=torch.float32,
                    shape=("tile_x", "tile_r"),
                )
                for i in range(plan.lanes)
            ]
        }

    def replay(self, node: SchedulerNode) -> None:
        (name,) = node.get_buffer_names()
        self.tiles[name] = vals = []
        for slot in range(self.plan.lanes):
            coords = self.plan.indices(node._body, slot)
            assert coords is not None
            node._body(coords)
        if name == self.statistic and len(vals) == 2:
            self.tiles[name] = [self._inner.add(*vals)]

    def load(self, name: str, index: sympy.Expr) -> CSEVariable:
        plan = self.plan
        index = plan.simplify(index)
        if name == self.statistic:
            return self.tiles[name][0]
        if name in self.tiles:
            slot = next(j for j in range(plan.lanes) if index == plan.address(j))
            return self.tiles[name][slot]
        d = plan.columns
        if index == ROW * d + COLUMN:
            arg = self.kernel.argument(name, plan.m, d)
            load = f"{arg}[tile_x, :]"
            shape = ("tile_x", "tile_r")
        elif plan.lanes == 2:
            arg = self.kernel.argument(name, d, 2)
            load = f"{arg}[:, {int(sympy.expand(index - 2 * COLUMN))}]"
            shape = ("tile_r",)
        else:
            arg = self.kernel.argument(name, d)
            load = f"{arg}[:]"
            shape = ("tile_r",)
        if V.graph.get_dtype(name) != torch.float32:
            load += ".to(torch.float32)"
        return self.kernel.cse.generate(
            self.kernel.compute, load, dtype=torch.float32, shape=shape
        )

    def _default(self, name: str, args: tuple[Any, ...], kwargs: dict[str, Any]) -> Any:  # noqa: ANN401
        # BlockReduction.supported proves that only the final store reads
        # this conversion. Emit out[...] = value.to(dtype) there instead of
        # value.to(dtype).to(torch.float32).to(dtype).
        if name == "to_dtype" and args[1] == self.plan.dtype:
            return args[0]
        if name == "reduction":
            return self.kernel.cse.generate(
                self.kernel.compute,
                f"torch.sum({args[3]}, -1)",
                dtype=torch.float32,
                shape=("tile_x",),
            )
        if name in ("store", "store_reduction"):
            self.tiles[args[0]].append(args[2])
            return None
        if name == "index_expr" or (name == "constant" and args[1] == torch.int64):
            return int(args[0])
        if name in ("ge", "lt"):
            return getattr(operator, name)(*args)
        if name == "masked":
            return args[1]() if args[0] else args[2]
        if name == "where":
            return args[1] if args[0] else args[2]
        return super()._default(name, args, kwargs)
