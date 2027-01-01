"""Run a device worklist's layout prologue on the host.

A grouped tcgen05 worklist with a device layout (the groups' offsets or
split sizes) fills a table of each group's first row and row count before
its scheduler starts (``cute_mma._emit_tcgen05_device_segments_setup``).
:func:`device_layout_table` executes the statements of a rendered kernel
that fill the table, with torch scalars standing for the DSL's integers:
they wrap at each conversion as the corresponding CuTe integers do,
so the table is what the device computes from a layout's values.
"""

from __future__ import annotations

import ast
import dataclasses
from types import SimpleNamespace
from typing import TYPE_CHECKING

import torch

if TYPE_CHECKING:
    from collections.abc import Callable

STARTS = "tcgen05_grouped_starts"
PROBLEM_SIZES = "tcgen05_grouped_problem_sizes"
# The column of a group's row count in the table of problem sizes, by the
# worklist's orientation (``tcgen05_grouped_worklist_orientation``): an N,M
# worklist keeps (columns, rows, ...), an M,N worklist (rows, columns, ...).
ROW_COUNT_COLUMN = {"nm": 1, "mn": 0}


@dataclasses.dataclass
class _Entries:
    """The layout tensor's iterator: ``(iterator + offset).load()``."""

    values: torch.Tensor
    offset: int = 0

    def __add__(self, offset: object) -> _Entries:
        return _Entries(self.values, self.offset + int(offset))  # type: ignore[call-overload]

    def load(self) -> torch.Tensor:
        return self.values[self.offset]


def _scalar(dtype: torch.dtype) -> Callable[[object], torch.Tensor]:
    def convert(value: object) -> torch.Tensor:
        if isinstance(value, torch.Tensor):
            return value.to(dtype)
        return torch.tensor(value, dtype=dtype)

    return convert


def _stores(node: ast.AST, table: str) -> ast.Assign | None:
    if (
        isinstance(node, ast.Assign)
        and isinstance(node.targets[0], ast.Subscript)
        and ast.unparse(node.targets[0].value) == table
    ):
        return node
    return None


def device_layout_statements(code: str) -> list[ast.stmt]:
    """The statements of ``code``'s device function that fill the table: the
    leader's ``if`` or the threads' ``for`` over the groups, behind the two
    thread coordinates the latter reads."""
    function = next(
        node
        for node in ast.parse(code).body
        if isinstance(node, ast.FunctionDef) and node.name.startswith("_helion_")
    )
    position, setup = next(
        (position, node)
        for position, node in enumerate(function.body)
        if isinstance(node, (ast.If, ast.For))
        and any(_stores(child, STARTS) for child in ast.walk(node))
    )
    read = {node.id for node in ast.walk(setup) if isinstance(node, ast.Name)}
    coordinates = [
        node
        for node in function.body[:position]
        if isinstance(node, ast.Assign)
        and isinstance(node.targets[0], ast.Name)
        and node.targets[0].id in read
        and ast.unparse(node.value)
        in ("cute.arch.thread_idx()", "cute.arch.block_dim()")
    ]
    return [*coordinates, setup]


def device_layout_table(
    code: str, name: str, layout: torch.Tensor, *, orientation: str = "nm"
) -> list[tuple[int, int]]:
    """(first row, rows) of every group, as the prologue of the rendered
    kernel ``code`` computes them from ``layout``, its argument ``name``.

    One thread of a one-thread block runs the statements, so it owns every
    group.  ``layout`` holds the offsets of the groups (one entry more than
    groups) or their sizes, in the integer type the kernel was bound with.
    ``orientation`` is the worklist's (``"nm"``, the config's default, or
    ``"mn"``): it says which column of the table holds the row count, so a
    prologue that stores rows and columns the other way round gives another
    table.
    """
    statements = device_layout_statements(code)
    setup = statements[-1]
    split = any(
        isinstance(node, ast.Name) and node.id == "tcgen05_grouped_raw_split_value"
        for node in ast.walk(setup)
    )
    groups = layout.numel() if split else layout.numel() - 1
    column = ROW_COUNT_COLUMN[orientation]
    starts = torch.zeros(groups, dtype=torch.int32)
    sizes = torch.zeros((groups, 4), dtype=torch.int32)
    cutlass = SimpleNamespace(
        Int8=_scalar(torch.int8),
        Uint8=_scalar(torch.uint8),
        Int16=_scalar(torch.int16),
        Uint16=_scalar(torch.uint16),
        Int32=_scalar(torch.int32),
        Int64=_scalar(torch.int64),
        Boolean=bool,
        range=lambda *args, **kwargs: range(*(int(arg) for arg in args)),
    )
    namespace = {
        "cutlass": cutlass,
        "cute": SimpleNamespace(
            arch=SimpleNamespace(
                thread_idx=lambda: (0, 0, 0), block_dim=lambda: (1, 1, 1)
            )
        ),
        name: SimpleNamespace(
            iterator=_Entries(layout), layout=SimpleNamespace(stride=(1,))
        ),
        STARTS: starts,
        PROBLEM_SIZES: sizes,
    }
    module = ast.fix_missing_locations(ast.Module(body=statements, type_ignores=[]))
    exec(compile(module, "<device layout>", "exec"), namespace)
    return [(int(starts[group]), int(sizes[group, column])) for group in range(groups)]
