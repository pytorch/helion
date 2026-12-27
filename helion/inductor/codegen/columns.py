"""Indexed forwarding on the columns of a matrix tile."""

from __future__ import annotations

from typing import TYPE_CHECKING
from typing import cast

import sympy
from torch._inductor.ir import ComputedBuffer
from torch._inductor.ir import FixedLayout
from torch._inductor.ir import ReinterpretView
from torch._inductor.ir import get_reduction_combine_fn
from torch._inductor.ops_handler import WrapperHandler
from torch._inductor.virtualized import OpsWrapper
from torch._inductor.virtualized import V

from ..column_groups import COLUMN
from ..column_groups import GROUP
from ..column_groups import ROW
from ..column_groups import column_indices
from ..column_groups import column_lanes
from ..column_groups import group_width
from ..column_groups import simplify
from .kernel import REDUCTION_FUNCTIONS
from .kernel import accumulator_dtype
from .kernel import reduce_call
from .overrides import upcast_compute_type

if TYPE_CHECKING:
    import torch
    from torch._inductor.codegen.common import CSEVariable
    from torch._inductor.scheduler import SchedulerNode

    from .kernel import HelionKernel


class ColumnValues(WrapperHandler):
    """Keep the CSE store cache indexed for interleaved column loads.

    For B[2*j, k] and B[2*j+1, k], the same buffer holds two
    independent values. The product has two keys, the group sum has one.
    """

    def __init__(self, kernel: HelionKernel, nodes: list[SchedulerNode]) -> None:
        super().__init__(V.get_ops_handler())
        self.kernel = kernel
        # The outer schedule ends at the dot. Include the readers of
        # private stores here so store_rounds keeps the cast in
        # y = x.bfloat16() followed by y.float() - 1.
        kernel.fused_reads.update(
            dep.name for node in nodes[1:] for dep in node.read_writes.reads
        )
        dot = nodes[0]
        self.m, self.n = map(int, dot.get_ranges()[0])
        self.k = int(dot.get_ranges()[1][0])
        width = group_width(nodes)
        assert width is not None
        self.width = width
        self.groups = self.n // self.width
        self.lanes = column_lanes(nodes)
        kernel.full_row = True
        kernel.extents["x"] = sympy.Integer(self.width // self.lanes)
        self.values: dict[tuple[str, sympy.Expr], CSEVariable] = {}

    def address(self, index: sympy.Expr) -> sympy.Expr:
        return simplify(index, self.m, self.n, self.width, self.lanes)

    def arg(
        self,
        name: str,
        *sizes: int,
        output: bool = False,
    ) -> str:
        buf = V.graph.get_buffer(name)
        layout = FixedLayout(
            buf.get_layout().device, buf.get_dtype(), [sympy.Integer(s) for s in sizes]
        )
        return self.kernel.tensor_arg(
            ReinterpretView(data=buf, layout=layout), output=output
        ).ref

    def index_expr(self, expr: sympy.Expr, dtype: torch.dtype) -> CSEVariable:
        return self._inner.index_expr(self.address(expr), dtype)

    def load(self, name: str, index: sympy.Expr) -> CSEVariable:
        index = self.address(index)
        if (name, index) in self.values:
            return self.values[name, index]
        kernel = self.kernel
        if not index.has(COLUMN):
            return self._inner.load(name, index.xreplace({ROW: kernel.symbols["y"]}))
        width = self.width // self.lanes
        dims = (width,) if self.lanes == 1 else (width, self.lanes)
        if index.has(kernel.symbols["r0_"]):
            lane = int(index.as_coeff_Add()[0]) // self.k
            suffix = "" if self.lanes == 1 else f", {lane}"
            arg = self.arg(name, self.groups, *dims, self.k)
            return kernel.cse.generate(
                kernel.compute,
                f"{arg}[tile_y.begin, :{suffix}, tile_r].T",
                dtype=V.graph.get_dtype(name),
                shape=("tile_r", "tile_x"),
            )
        if index.has(ROW):
            line = f"{self.arg(name, self.m, width)}[tile_x, :]"
            shape = ("tile_y", "tile_x")
        else:
            slot = int(index.as_coeff_Add()[0])
            suffix = "" if self.lanes == 1 else f", {slot}"
            line = f"{self.arg(name, *dims)}[:{suffix}]"
            shape = ("tile_x",)
        return self.load_operand(name, line, shape)

    def load_operand(self, name: str, line: str, shape: tuple[str, ...]) -> CSEVariable:
        dtype = V.graph.get_dtype(name)
        compute = upcast_compute_type(dtype)
        if compute != dtype:
            line += f".to({compute})"
        return self.kernel.cse.generate(
            self.kernel.compute, line, dtype=compute, shape=shape
        )

    def reduce_columns(
        self, fn: str, value: CSEVariable, dtype: torch.dtype
    ) -> CSEVariable:
        return self.kernel.cse.generate(
            self.kernel.compute,
            reduce_call(fn, value, "tile_x", dtype),
            dtype=dtype,
            shape=("tile_y",),
        )

    def reduction(
        self,
        dtype: torch.dtype,
        src_dtype: torch.dtype,
        reduction_type: str,
        value: CSEVariable | tuple[CSEVariable, ...],
    ) -> CSEVariable | tuple[CSEVariable, ...]:
        if reduction_type == "dot":
            return value
        if isinstance(value, tuple):
            (value,) = value
        dtype = accumulator_dtype(dtype)
        if reduction_type == "welford_reduce":
            # 128 values of 2**123 have the mean 2**123 and the sum 2**130.
            # Where the sum is not finite, take the mean from x / 128. Only
            # there, since x / 128 can round next to the subnormal range:
            #     tmp3 = torch.sum(acc, -1)
            #     tmp4 = tmp3 / 128.0
            #     tmp5 = acc * 0.0078125
            #     tmp6 = torch.sum(tmp5, -1)
            ops = V.ops
            weight = ops.constant(float(self.width), dtype)
            plain = ops.truediv(self.reduce_columns("sum", value, dtype), weight)
            scale = ops.constant(1.0 / self.width, dtype)
            scaled = self.reduce_columns("sum", ops.mul(value, scale), dtype)
            overflows = ops.logical_or(ops.isinf(plain), ops.isnan(plain))
            mean = ops.where(overflows, scaled, plain)
            dev = ops.sub(value, mean)
            m2 = self.reduce_columns("sum", ops.mul(dev, dev), dtype)
            return mean, m2, weight
        if reduction_type == "online_softmax_reduce":
            return self.kernel.block_softmax(value, dtype, self.reduce_columns)
        return self.reduce_columns(REDUCTION_FUNCTIONS[reduction_type], value, dtype)

    def store(
        self, name: str, index: sympy.Expr, value: CSEVariable, mode: str | None = None
    ) -> None:
        assert mode is None
        self.kernel.store_buffer_names.add(name)
        self.values[name, self.address(index)] = value

    def store_reduction(self, name: str, index: sympy.Expr, value: CSEVariable) -> None:
        key = name, self.address(index)
        if key in self.values:
            node = self.kernel.current_node
            assert node is not None and isinstance(node.node, ComputedBuffer)
            kind = node.node.get_reduction_type()
            combine = get_reduction_combine_fn(
                cast("str", kind), V.graph.get_dtype(name)
            )
            value = cast(
                "CSEVariable", OpsWrapper._unwrap(combine(self.values[key], value))
            )
        self.store(name, index, value)

    def read_back(self, value: CSEVariable, dtype: torch.dtype) -> CSEVariable:
        """Forward the value a store in dtype would make visible to a load."""
        if value.dtype == dtype:
            return value
        compute = upcast_compute_type(dtype)
        return self.kernel.cse.generate(
            self.kernel.compute,
            f"{value}.to({dtype}).to({compute})",
            dtype=compute,
            shape=value.shape,
        )

    def run(self, nodes: list[SchedulerNode]) -> None:
        kernel = self.kernel
        dot = nodes[0]
        output = nodes[-1]
        group = ROW * self.groups + GROUP
        position = group * (self.width // self.lanes) + COLUMN
        # The dot's reduction is over K. Its readers run once outside K
        # and reduce the columns already present in the accumulator.
        with kernel.set_current_node(dot):
            for lane in range(self.lanes):
                j = GROUP * self.width + COLUMN * self.lanes + lane
                dot._body([ROW, j], [kernel.symbols["r0_"]])
        # The readers compute on the FP32 accumulator, as in any epilogue.
        # The product's own bf16 is not a cast of the program.
        with kernel.disable_reduction():
            for node in nodes[1:]:
                with kernel.set_current_node(node):
                    (name,) = node.get_buffer_names()
                    for args in column_indices(
                        node._body, self.m, self.n, self.width, self.lanes
                    ):
                        node._body(args)
                    if node.is_reduction():
                        # x.sum(-1, dtype=bf16) is an FP32 reduction
                        # followed by a narrow result. For 256 + 1 the
                        # following comparison must see 256, not 257.
                        value = self.values[name, group]
                        self.values[name, group] = self.read_back(
                            value, V.graph.get_dtype(name)
                        )
                    if node is output:
                        self.store_columns(name, position)

    def store_columns(self, dest: str, position: sympy.Expr) -> None:
        kernel = self.kernel
        dims = (
            (self.width,) if self.lanes == 1 else (self.width // self.lanes, self.lanes)
        )
        output = self.arg(dest, self.m, self.groups, *dims, output=True)
        dtype = V.graph.get_dtype(dest)
        for lane in range(self.lanes):
            result = self.values[
                dest, sympy.expand(sympy.Add(sympy.Mul(position, self.lanes), lane))
            ]
            suffix = "" if self.lanes == 1 else f", {lane}"
            kernel.stores.writeline(
                f"{output}[tile_x, tile_y.begin, :{suffix}] = {result}.to({dtype})"
            )
