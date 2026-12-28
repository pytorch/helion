"""Contiguous, independently reduced groups of a matrix product."""

from __future__ import annotations

from typing import TYPE_CHECKING
from typing import cast

import sympy
from torch._inductor.loop_body import MemoryUsageType
from torch._inductor.ops_handler import MockHandler
from torch._inductor.ops_handler import OpCounterCSE
from torch._inductor.scheduler import SchedulerNode
from torch._inductor.utils import decompose_index
from torch._inductor.utils import sympy_product
from torch._inductor.virtualized import V
from torch.utils._ordered_set import OrderedSet
from torch.utils._sympy.functions import ModularIndexing

from .support import is_native_matmul

if TYPE_CHECKING:
    from collections.abc import Mapping
    from collections.abc import Sequence

    from torch._inductor.loop_body import LoopBody
    from torch._inductor.scheduler import BaseSchedulerNode

# Coordinates inside the logical output. The last index can be split
# into two adjacent columns by a consumer of a view of the product.
ROW, GROUP, COLUMN = sympy.symbols("row group column", integer=True, nonnegative=True)


def column_indices(
    body: LoopBody, m: int, n: int, width: int, lanes: int
) -> list[list[sympy.Expr]]:
    """Map a row, group and position to the original LoopBody's variables."""
    sizes = [body.var_ranges[v] for v in body.iter_vars]
    if not all(isinstance(size, sympy.Integer) for size in sizes):
        return []
    count = sympy_product(sizes)
    group = ROW * (n // width) + GROUP
    position = group * (width // lanes) + COLUMN
    if body.reduce_vars:
        if count != m * (n // width) or len(body.reduce_vars) != 1:
            return []
        return [
            [*decompose_index(group, sizes), COLUMN * lanes + lane]
            for lane in range(lanes)
        ]
    if count == m * n:
        return [
            list(decompose_index(position * lanes + lane, sizes))
            for lane in range(lanes)
        ]
    if count == m * n // lanes:
        return [list(decompose_index(position, sizes))]
    return []


def simplify(index: sympy.Expr, m: int, n: int, width: int, lanes: int) -> sympy.Expr:
    ranges: dict[sympy.Expr, sympy.Expr] = {
        ROW: sympy.Integer(m),
        GROUP: sympy.Integer(n // width),
        COLUMN: sympy.Integer(width // lanes),
    }
    index = V.graph.sizevars.simplify_with_ranges(index, ranges)
    # The residue of 2*column selects a lane of a stack. After
    # reindexing, (2*column) % 2 is the constant 0 in every group.
    if isinstance(index, ModularIndexing):
        base, divisor, modulus = cast(
            "tuple[sympy.Expr, sympy.Expr, sympy.Expr]", index.args
        )
        if V.graph.sizevars.statically_known_multiple_of(
            base, sympy.Mul(divisor, modulus)
        ):
            return sympy.S.Zero
    return sympy.expand(index)


def column_lanes(nodes: Sequence[SchedulerNode]) -> int:
    # z[..., ::2] and z[..., 1::2] read two addresses from the
    # accumulator. Repeated loads of the same address share a lane.
    (name,) = nodes[0].get_buffer_names()
    return max(
        len(
            {
                read.index_name
                for read in node._body.memory_usage[MemoryUsageType.LOAD]
                if read.buffer_name == name
            }
        )
        for node in nodes[1:]
    )


def local_column_reads(
    nodes: list[SchedulerNode],
    m: int,
    n: int,
    width: int,
    lanes: int,
) -> tuple[int, ...] | None:
    """Return the item sizes of distinct row-varying matrices, or None
    if any reader cannot run in the producer tile.

    E.g. the product writes N*i + j. A view can read D*(i*G+g) + r
    when N = D*G. A roll that reaches the next group has no matching
    local address.
    """
    dot, *consumers = nodes
    (matrix,) = dot.get_buffer_names()
    group = (n // width) * ROW + GROUP
    position = group * (width // lanes) + COLUMN
    columns = [sympy.expand(position * lanes + lane) for lane in range(lanes)]
    row_inputs: set[str] = set()
    stored = {matrix: columns}
    names = {name for sn in nodes for name in sn.get_buffer_names()}
    for sn in consumers:
        body = sn._body
        reduced = sn.is_reduction()
        if body.op_counts["to_dtype_bitcast"]:
            return None
        coords = column_indices(body, m, n, width, lanes)
        mem = body.memory_usage
        writes = mem[
            MemoryUsageType.STORE_REDUCTION if reduced else MemoryUsageType.STORE
        ]
        if not coords or len(writes) != 1:
            return None
        values = []
        for lane, args in enumerate(coords):
            locations = {
                key: simplify(expr, m, n, width, lanes)
                for key, expr in body.indexing_from_args((args,)).items()
            }
            if any(
                not locations[ref.index_name].is_Integer
                for ref in mem[MemoryUsageType.INDEX_EXPR]
            ):
                return None
            loc = locations[writes[0].index_name]
            if loc != (
                group if reduced else position if len(coords) == 1 else columns[lane]
            ):
                return None
            values.append(loc)
            for read in mem[MemoryUsageType.LOAD]:
                name = read.buffer_name
                loc = locations[read.index_name]
                if name is None:
                    return None
                if name in names:
                    if loc not in stored.get(name, []):
                        return None
                    if (
                        reduced
                        and len(coords) > 1
                        and loc not in (group, columns[lane])
                    ):
                        return None
                    continue
                if loc == 0:
                    size = 1
                elif loc in [COLUMN * lanes + i for i in range(lanes)]:
                    size = width
                elif loc == ROW * (width // lanes) + COLUMN:
                    # t[row, column] is private to this row. In contrast,
                    # t[column] above is broadcast across all rows.
                    row_inputs.add(name)
                    size = m * (width // lanes)
                else:
                    return None
                if (
                    name in V.graph.unaligned_buffers
                    or not V.graph.sizevars.statically_known_leq(
                        sympy.Integer(size),
                        V.graph.get_buffer(name).get_layout().storage_size(),
                    )
                ):
                    return None
        (dest,) = sn.get_buffer_names()
        stored[dest] = values
    return tuple(sorted(V.graph.get_dtype(name).itemsize for name in row_inputs))


# What these reductions compute for each element:
#     total = total + exp(x - top)
#     total = total + (x - mean) * (x - mean), after the two sums of
#     ColumnValues.reduction() for the mean: of x, and of x * scale
_REDUCTION_STEPS = {
    "online_softmax_reduce": ("sub", "exp", "add"),
    "welford_reduce": ("add", "mul", "add", "sub", "mul", "add"),
}


class _ColumnOps(OpCounterCSE):
    """The distinct operations of one or more lanes that vary by column."""

    def __init__(
        self, instructions: Mapping[str, int], sizes: tuple[int, int, int, int]
    ) -> None:
        super().__init__(MockHandler())
        self.instructions = instructions
        self.sizes = sizes
        self.work: dict[str, int] = {}
        self.varying: set[str] = set()

    def load(self, name: str, index: sympy.Expr) -> str:
        # A row's mean is buf[(width * group + column) // width].
        index = simplify(index, *self.sizes)
        value = super().load(name, index)
        if index.has(COLUMN):
            self.varying.add(value)
        return value

    def _default(
        self, name: str, args: tuple[object, ...], kwargs: dict[str, object]
    ) -> object:
        value = super()._default(name, args, kwargs)
        if isinstance(value, str) and any(
            isinstance(arg, str) and arg in self.varying for arg in args
        ):
            steps = (name,)
            if name == "reduction":
                # Its result is one value per row.
                steps = _REDUCTION_STEPS.get(str(args[2]), ("add",))
            else:
                self.varying.add(value)
            self.work[value] = sum(self.instructions.get(step, 1) for step in steps)
        return value


def column_work(
    nodes: Sequence[SchedulerNode],
    m: int,
    n: int,
    width: int,
    lanes: int,
    instructions: Mapping[str, int],
) -> float:
    """Instructions of the product's readers per element of the product.

    After x = (a @ b).view(m, -1, width) and x * rsqrt(mean(x * x) + eps),
    a thread squares, sums and scales every column but computes the rsqrt
    once per row. Two interleaved outputs share cos[row, column]. The mean
    and the variance of a row come from one loop, and its output repeats
    x - mean in another."""
    sizes = m, n, width, lanes
    reduced, stored = (_ColumnOps(instructions, sizes) for _ in range(2))
    for sn in nodes[1:]:
        with V.set_ops_handler(reduced if sn.is_reduction() else stored):
            for args in column_indices(sn._body, *sizes):
                sn._body(args)
    return sum((*reduced.work.values(), *stored.work.values())) / lanes


def group_width(nodes: Sequence[BaseSchedulerNode]) -> int | None:
    """The common reduction domain of the product's column readers."""
    if len(nodes) < 3 or not is_native_matmul(nodes[0]):
        return None
    dims = nodes[0].get_ranges()[0]
    if len(dims) != 2 or not all(isinstance(x, sympy.Integer) for x in dims):
        return None
    m, n = map(int, dims)
    output = nodes[-1]
    if not isinstance(output, SchedulerNode) or output.is_reduction():
        return None
    if sympy_product(output.get_ranges()[0]) != m * n:
        return None
    width = None
    for node in nodes[1:-1]:
        if not node.is_reduction():
            continue
        if not isinstance(node, SchedulerNode):
            return None
        sizes, reduced = node.get_ranges()
        if len(reduced) != 1 or not isinstance(reduced[0], sympy.Integer):
            return None
        extent = int(reduced[0])
        if (
            (width is not None and extent != width)
            or not 1 < extent < n
            or n % extent
            or sympy_product(sizes) != m * (n // extent)
        ):
            return None
        width = extent
    return width


def contiguous_product(dot: SchedulerNode, n: int, k: int) -> bool:
    """Prove that a[i, :] @ b[j, :] supplies the tile at out[i, j].

    Either operand may be loaded first. Compare their addresses.
    """
    body = dot._body
    i, j = body.iter_vars
    (r,) = body.reduce_vars
    operands = {
        sympy.expand(body.indexing_exprs[read.index_name])
        for read in body.memory_usage[MemoryUsageType.LOAD]
        if read.buffer_name is not None
    }
    (write,) = body.memory_usage[MemoryUsageType.STORE_REDUCTION]
    return (
        body.indexing_exprs[write.index_name] == n * i + j
        and k * i + r in operands
        and k * j + r in operands
    )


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
