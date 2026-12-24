"""Contiguous, independently reduced groups of a matrix product."""

from __future__ import annotations

from dataclasses import dataclass
import operator
from typing import TYPE_CHECKING

import sympy
import torch
from torch._inductor.loop_body import MemoryUsageType
from torch._inductor.utils import decompose_index
from torch._inductor.utils import sympy_product
from torch._inductor.virtualized import V
from torch.fx import Node

if TYPE_CHECKING:
    from collections.abc import Sequence

    from torch._inductor.loop_body import LoopBody
    from torch._inductor.scheduler import SchedulerNode

# Coordinates inside the logical output. The last index can be split
# into two adjacent columns by a consumer of a view of the product.
ROW, GROUP, COLUMN = sympy.symbols("row group column", integer=True, nonnegative=True)


@dataclass(frozen=True)
class BlockReduction:
    lhs: str
    rhs: str
    m: int
    n: int
    k: int
    width: int
    lanes: int
    dtype: torch.dtype

    @property
    def groups(self) -> int:
        return self.n // self.width

    @property
    def columns(self) -> int:
        return self.width // self.lanes

    @property
    def group(self) -> sympy.Expr:
        return ROW * self.groups + GROUP

    @property
    def base(self) -> sympy.Expr:
        return self.n * ROW + self.width * GROUP + self.lanes * COLUMN

    def address(self, lane: int) -> sympy.Expr:
        return sympy.Add(self.base, lane)

    def simplify(self, expr: sympy.Expr) -> sympy.Expr:
        ranges: dict[sympy.Expr, sympy.Expr] = {
            ROW: sympy.Integer(self.m),
            GROUP: sympy.Integer(self.groups),
            COLUMN: sympy.Integer(self.columns),
        }
        return sympy.expand(V.graph.sizevars.simplify_with_ranges(expr, ranges))

    def indices(self, body: LoopBody, lane: int) -> list[sympy.Expr] | None:
        # The output address defines the loop, independently of how the
        # frontend grouped its dimensions. Read the statistic at the outer
        # group index and replay its reduction over the inner columns.
        reduce = bool(body.reduce_vars)
        sizes = [body.var_ranges[v] for v in body.iter_vars]
        if not all(isinstance(n, sympy.Integer) for n in sizes) or sympy_product(
            sizes
        ) != self.m * (self.groups if reduce else self.n):
            return None
        flat = self.group if reduce else self.address(lane)
        args = [self.simplify(v) for v in decompose_index(flat, sizes)]
        if reduce:
            args.append(COLUMN * self.lanes + lane)
        return args

    @staticmethod
    def interleave(product: str, points: Sequence[SchedulerNode]) -> int | None:
        # Reading a different product column is local only if the reader
        # selects a lane of the same adjacent pair. Derive its width from
        # the unit-stride output variable. A mask alone proves nothing.
        lanes = 1
        for point in points:
            body = point._body
            stores = body.memory_usage[MemoryUsageType.STORE]
            if len(stores) != 1:
                return None
            write = body.indexing_exprs[stores[0].index_name]
            for read in body.memory_usage[MemoryUsageType.LOAD]:
                if read.buffer_name != product:
                    continue
                source = body.indexing_exprs[read.index_name]
                if source == write:
                    continue
                if not any(
                    write.coeff(v) == 1
                    and source.coeff(v) == 0
                    and body.var_ranges[v] == 2
                    for v in body.iter_vars
                ):
                    return None
                lanes = 2
        return lanes

    @staticmethod
    def selects(value: object, lane: int) -> bool | None:
        # A pairwise selection is static only because every index_expr
        # is proved below to be the lane in the output address.
        if not isinstance(value, Node) or value.target not in ("lt", "ge"):
            return None
        _, index, bound = value.args
        if not (
            isinstance(index, Node)
            and index.target == "index_expr"
            and isinstance(bound, Node)
            and bound.target == "constant"
            and isinstance(bound.args[1], int)
            and bound.args[2] == torch.int64
        ):
            return None
        test = operator.lt if value.target == "lt" else operator.ge
        return test(lane, bound.args[1])

    def supported(self, body: LoopBody, *, final: bool) -> bool:
        allowed = {
            "load",
            "constant",
            "to_dtype",
            "add",
            "sub",
            "mul",
            "truediv",
            "rsqrt",
            "neg",
            "output",
        }
        if body.reduce_vars:
            allowed |= {"reduction", "store_reduction"}
        else:
            allowed.add("store")
            if self.lanes == 2:
                allowed |= {"index_expr", "lt", "ge", "where", "masked"}
        if body.op_counts.keys() - allowed:
            return False
        for block in (body.root_block, *body.subblocks.values()):
            for op in block.graph.nodes:
                # A narrowed value feeding another operation must round
                # there, not later when the result is stored.
                if op.target == "to_dtype" and op.args[2] != torch.float32:
                    if (
                        not final
                        or op.args[2] != self.dtype
                        or any(
                            user.target != "store"
                            and not (
                                user.target == "to_dtype" and user.args[2] == self.dtype
                            )
                            for user in op.users
                        )
                    ):
                        return False
                if op.target in ("constant", "index_expr") and not (
                    (op.target == "constant" and op.args[2] == torch.float32)
                    or (
                        op.args[2] == torch.int64
                        and all(user.target in ("ge", "lt") for user in op.users)
                    )
                ):
                    return False
                if op.target in ("ge", "lt") and (
                    self.selects(op, 0) is None
                    or any(
                        not (
                            (user.op == "call_module" and user.args[0] == op)
                            or (user.target == "where" and user.args[1] == op)
                        )
                        for user in op.users
                    )
                ):
                    return False
                if (
                    op.op == "call_module"
                    and op.target != "get_index"
                    and (
                        self.selects(op.args[0], 0) is None
                        or any(user.target != "where" for user in op.users)
                    )
                ):
                    return False
                if op.target == "where":
                    for lane in range(self.lanes):
                        pred = self.selects(op.args[1], lane)
                        arm = op.args[2 if pred else 3]
                        if pred is None or not isinstance(arm, Node):
                            return False
                        if arm.op == "call_module" and not self.selects(
                            arm.args[0], lane
                        ):
                            return False
        return True

    def matches(self, nodes: Sequence[SchedulerNode]) -> bool:
        dot, row, *points = nodes
        (product,) = dot.get_buffer_names()
        (statistic,) = row.get_buffer_names()
        group = self.group
        # Replay only the original dot. In particular, a narrower cast
        # in a prologue must not disappear when reading a dense operand.
        if any(
            op.target == "to_dtype" and op.args[2] != self.dtype
            for op in dot._body.root_block.graph.nodes
        ):
            return False
        for i, node in enumerate([row, *points]):
            body = node._body
            if not self.supported(body, final=node is points[-1]):
                return False
            for lane in range(self.lanes):
                coords = self.indices(body, lane)
                if coords is None:
                    return False
                addresses = {
                    k: self.simplify(v)
                    for k, v in body.indexing_from_args((coords,)).items()
                }

                mem = body.memory_usage
                stores = mem[
                    MemoryUsageType.STORE if i else MemoryUsageType.STORE_REDUCTION
                ]
                if len(stores) != 1 or addresses[stores[0].index_name] != (
                    self.address(lane) if i else group
                ):
                    return False
                for access in mem[MemoryUsageType.INDEX_EXPR]:
                    if addresses[access.index_name] != lane:
                        return False
                for read in mem[MemoryUsageType.LOAD]:
                    loc = addresses[read.index_name]
                    name = read.buffer_name
                    if name == product:
                        if not any(
                            loc == self.address(j) for j in range(self.lanes)
                        ) or (not i and loc != self.address(lane)):
                            return False
                    elif not i or name is None:
                        return False
                    elif name == statistic:
                        if loc != group:
                            return False
                    elif any(name in p.get_buffer_names() for p in points):
                        if loc != self.address(lane):
                            return False
                    else:
                        if name in V.graph.unaligned_buffers or V.graph.get_dtype(
                            name
                        ) not in (self.dtype, torch.float32):
                            return False
                        # A vector broadcast across rows or one row-vector
                        # broadcast across the groups. All offsets must stay
                        # in bounds, including a final unused lane.
                        if loc == ROW * self.columns + COLUMN:
                            size = self.m * self.columns
                        elif loc - COLUMN * self.lanes in range(self.lanes):
                            size = self.width
                        else:
                            return False
                        if not V.graph.sizevars.statically_known_leq(
                            sympy.Integer(size),
                            V.graph.get_buffer(name).get_layout().storage_size(),
                        ):
                            return False
        return True
