"""Zero the rows no group covers inside the grouped worklist kernel.

``out = torch.zeros(M, N)`` ahead of a grouped GEMM over packed rows leaves
the rows outside every group's interval at zero.  The kernel stores each row
a group covers over all N columns, so the fill is needed for the complement
alone, and for nothing where the groups cover every row (the offsets of a
routed batch).  As a dependent fill kernel it still writes the whole output
ahead of the product and competes with the first tiles' operand loads for
memory: 64 MB ahead of an 8192x4096x4096 bf16 product is 8 us of a 177 us
call on GB300, and the kernel's own wait cannot be moved past it.

Where the device table's intervals are exactly the rows the kernel stores
(the proof of ``CuteTcgen05GroupedPlan.merge_adjacent_rows``) and the
worklist store is the device's only access to a host zero fill, the kernel
zeroes the complement itself and the host fill becomes ``empty``
(``host_zero_fills.kernel_written_zero_fill``).  Every CTA of the launch
owns a block of ``ceil(M / CTAs)`` consecutive rows.  A block inside the
table's first interval, which holds every row once adjacent intervals are
merged and the groups cover the rows in order, costs two shared-memory loads
and two compares.  Any other block is walked: warp ``w`` tests rows ``w``,
``w + warps``, ... of the block against every interval and its lanes store
zeros over a row that none holds, 16 bytes a store.  The blocks partition
``[0, M)`` and the walk runs in every CTA ahead of the roles, also in one
that gets no tile, so the uncovered rows are zeroed exactly once and no
covered row is touched.
"""

from __future__ import annotations

import ast
from dataclasses import dataclass
from typing import TYPE_CHECKING

import torch

from ..ast_extension import statement_from_string

if TYPE_CHECKING:
    from collections.abc import Callable

    from ..compile_environment import CompileEnvironment
    from .host_zero_fills import ZeroFill

_ELEMENTS: dict[torch.dtype, str] = {
    torch.float32: "cutlass.Float32",
    torch.float16: "cutlass.Float16",
    torch.bfloat16: "cutlass.BFloat16",
    torch.int64: "cutlass.Int64",
    torch.int32: "cutlass.Int32",
    torch.int16: "cutlass.Int16",
}
_PACKET_BYTES = 16
# The walk indexes elements in Int32.
_MAX_NUMEL = 2**31


@dataclass(frozen=True)
class GroupedUncoveredRowsPlan:
    """The output whose uncovered rows the worklist kernel zeroes:
    ``tensor`` is its kernel argument, ``fill`` the host zero fill the
    kernel's zeros replace, ``rows`` x ``columns`` its shape, ``element``
    its DSL element type and ``width`` the elements of one 16-byte store."""

    tensor: str
    fill: ZeroFill
    rows: int
    columns: int
    element: str
    width: int

    def statements(
        self,
        *,
        starts: str,
        problem_sizes: str,
        rows_column: int,
        groups: int,
        new_var: Callable[[str], str],
    ) -> list[ast.stmt]:
        """Run by every thread once the device table is final (merged),
        ahead of the roles.  ``starts[g]`` and
        ``problem_sizes[g, rows_column]`` are interval ``g``'s first row and
        row count."""
        grid = new_var("tcgen05_grouped_zero_grid")
        block = new_var("tcgen05_grouped_zero_block")
        ctas = new_var("tcgen05_grouped_zero_ctas")
        cta = new_var("tcgen05_grouped_zero_cta")
        per_cta = new_var("tcgen05_grouped_zero_rows_per_cta")
        first = new_var("tcgen05_grouped_zero_first")
        last = new_var("tcgen05_grouped_zero_last")
        head = new_var("tcgen05_grouped_zero_head")
        inside = new_var("tcgen05_grouped_zero_block_covered")
        dim = new_var("tcgen05_grouped_zero_block_dim")
        thread_idx = new_var("tcgen05_grouped_zero_thread_idx")
        threads = new_var("tcgen05_grouped_zero_threads")
        thread = new_var("tcgen05_grouped_zero_thread")
        warp = new_var("tcgen05_grouped_zero_warp")
        lanes = new_var("tcgen05_grouped_zero_lanes")
        zero = new_var("tcgen05_grouped_zero_packet")
        atom = new_var("tcgen05_grouped_zero_atom")
        row = new_var("tcgen05_grouped_zero_row")
        covered = new_var("tcgen05_grouped_zero_row_covered")
        group = new_var("tcgen05_grouped_zero_group")
        start = new_var("tcgen05_grouped_zero_start")
        packet = new_var("tcgen05_grouped_zero_index")
        target = new_var("tcgen05_grouped_zero_target")

        def extent(index: str) -> str:
            return (
                f"cutlass.Int32({problem_sizes}[{index}, cutlass.Int32({rows_column})])"
            )

        total = f"cutlass.Int32({self.rows})"
        # A warp's lanes take one row together (its test is then uniform in
        # the warp, and one store instruction writes 32 consecutive packets)
        # and the warps take the block's rows in turn: the walk is as deep as
        # one warp's share of the rows, which holds back the roles behind it.
        # ``lanes`` is the warp's width, also for a block that is not whole
        # warps.
        source = f"""
{grid} = cute.arch.grid_dim()
{block} = cute.arch.block_idx()
{ctas} = cutlass.Int32({grid}[0]) * cutlass.Int32({grid}[1]) * cutlass.Int32({grid}[2])
{cta} = cutlass.Int32({block}[0]) + cutlass.Int32({grid}[0]) * (cutlass.Int32({block}[1]) + cutlass.Int32({grid}[1]) * cutlass.Int32({block}[2]))
{per_cta} = ({total} + {ctas} - cutlass.Int32(1)) // {ctas}
{first} = min({cta} * {per_cta}, {total})
{last} = min({first} + {per_cta}, {total})
{head} = cutlass.Int32({starts}[cutlass.Int32(0)])
{inside} = {head} <= {first} and {last} <= {head} + {extent("cutlass.Int32(0)")}
if not {inside}:
    {dim} = cute.arch.block_dim()
    {thread_idx} = cute.arch.thread_idx()
    {threads} = cutlass.Int32({dim}[0]) * cutlass.Int32({dim}[1]) * cutlass.Int32({dim}[2])
    {thread} = cutlass.Int32({thread_idx}[0]) + cutlass.Int32({dim}[0]) * (cutlass.Int32({thread_idx}[1]) + cutlass.Int32({dim}[1]) * cutlass.Int32({thread_idx}[2]))
    {warp} = {thread} // cutlass.Int32(32)
    {lanes} = min(cutlass.Int32(32), {threads} - {warp} * cutlass.Int32(32))
    {zero} = cute.make_rmem_tensor(({self.width},), {self.element})
    {zero}.fill({self.element}(0))
    {atom} = cute.make_copy_atom(cute.nvgpu.CopyUniversalOp(), {self.element}, num_bits_per_copy={_PACKET_BYTES * 8})
    for {row} in cutlass.range({first} + {warp}, {last}, ({threads} + cutlass.Int32(31)) // cutlass.Int32(32), unroll=1):
        {covered} = cutlass.Boolean(False)
        for {group} in cutlass.range(cutlass.Int32(0), cutlass.Int32({groups}), unroll=1):
            {start} = cutlass.Int32({starts}[{group}])
            if {start} <= {row} and {row} < {start} + {extent(group)}:
                {covered} = cutlass.Boolean(True)
        if not {covered}:
            for {packet} in cutlass.range({thread} % cutlass.Int32(32), cutlass.Int32({self.columns // self.width}), {lanes}, unroll=1):
                {target} = cute.make_tensor({self.tensor}.iterator + cute.assume({row} * cutlass.Int32({self.tensor}.layout.stride[0]) + {packet} * cutlass.Int32({self.width}), divby={self.width}), cute.make_layout(({self.width},), stride=(1,)))
                cute.copy({atom}, {zero}, {target})
"""
        return [
            statement_from_string(ast.unparse(statement))
            for statement in ast.parse(source).body
        ]


def uncovered_rows_plan(
    output: torch.Tensor,
    tensor: str,
    fill: ZeroFill,
    *,
    rows: int,
    columns: int,
    env: CompileEnvironment,
) -> GroupedUncoveredRowsPlan | None:
    """The plan for ``output`` (kernel argument ``tensor``, host zero fill
    ``fill``), a ``rows`` x ``columns`` product: a contiguous allocation of
    a dtype the walk spells whose rows are whole 16-byte stores (the row
    starts are then as aligned as the allocation) and whose elements Int32
    counts."""
    element = _ELEMENTS.get(output.dtype)
    if (
        element is None
        or output.ndim != 2
        or output.layout != torch.strided
        or output.device != env.device
        or not output.is_contiguous()
        or output.storage_offset() != 0
        or not env.known_equal(output.shape[0], rows)
        or not env.known_equal(output.shape[1], columns)
    ):
        return None
    width = _PACKET_BYTES // output.dtype.itemsize
    if rows <= 0 or columns % width or rows * columns >= _MAX_NUMEL:
        return None
    return GroupedUncoveredRowsPlan(
        tensor=tensor,
        fill=fill,
        rows=rows,
        columns=columns,
        element=element,
        width=width,
    )
