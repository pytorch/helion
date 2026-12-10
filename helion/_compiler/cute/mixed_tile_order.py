"""A mixed order for the tiles of a flat grid (``cute_mixed_tile_order``).

A flat grid gives block ``b`` tile ``b`` of its range.  Where the blocks of
a launch start in the order of their index (what the devices this was
measured on do; CUDA does not promise it), the blocks in flight at any time
are a run of neighbouring tiles, and when the cost of a tile differs along
the range in runs longer than that window, the launch works through slow
runs and fast runs one after the other.  Rows reached through device
pointers are the case: a gather whose first half of the rows lives on this
device and whose second half on another one moves the local rows, then
waits for the link on every block in flight, and its time is the sum of
both.

Under the knob block ``b`` of a grid coordinate with ``n`` tiles runs tile
``(b * s) % n`` instead.  ``s`` is the integer coprime to ``n`` that is
nearest ``round(n * (sqrt(5) - 1) / 2)``, the lower of two equally near
(``mixed_tile_stride``).  What that guarantees is a permutation of each
coordinate: coprime, so every tile runs exactly once.  What it is for is a
tendency: a step near the golden section sends consecutive blocks of the
fastest coordinate far apart, so slow and fast tiles along it are in
flight together.  How much time that saves depends on the workload, and
along the slower coordinates of a grid of several a run of blocks still
shares one tile (the first 96 blocks of a 96 by 96 grid all have the same
second coordinate).  Each coordinate is stepped on its own, so the mix
along one does not depend on the tile count of another.

Every tile runs the code it ran, once, on other blocks: what a tile
computes and stores does not change.  The tiles of a grid are independent
of each other's order in the source too (they run concurrently), so only a
kernel that already depended on the timing of its blocks, say tiles that
add into one floating-point word with atomics, can see another of its
possible results.

The knob is refused where the coordinates are not the whole story of a
block: a kernel with several roots, a launch that a host wrapper plans (its
grid is the plan's, not the tile count the step is taken modulo), device
code of the kernel that reads the block index, its cluster's or the block's
place in its cluster itself, and inline assembly that names a register of
these (``check_mixed_tile_order``); and a kernel that a whole-kernel
generator emits, which does not come by the coordinates at all
(``refuse_kernel_generators``).
"""

from __future__ import annotations

import ast
from dataclasses import replace
from functools import partial
import math
from typing import TYPE_CHECKING

from ... import exc
from ...language.inline_asm_ops import inline_asm_elementwise
from ..program_id import FlatProgramIDs

if TYPE_CHECKING:
    from collections.abc import Iterable

    from ...runtime.config import Config
    from ..device_ir import DeviceIR
    from ..emitter_protocols import KernelGenerator
    from ..emitter_protocols import KernelTransforms
    from ..host_function import HostFunction
    from ..program_id import ProgramIDs

_GOLDEN_SECTION = (math.sqrt(5.0) - 1.0) / 2.0
# The variable of a dependent launch's last-wave release (``passes/pdl.py``).
_DISPATCH_ORDER_INDEX = "pdl_cta"
_INT32_LIMIT = 2**31
# What device code calls (``cute.arch.<name>()``) to learn which block of the
# launch it runs in: the block's index, the index of its cluster, and the
# block's place in its cluster as a triple and as a rank.
_BLOCK_INDEX_CALLS = frozenset(
    {"block_idx", "cluster_idx", "block_in_cluster_idx", "block_idx_in_cluster"}
)
# The special registers of PTX those four calls read, in their order.
_BLOCK_REGISTERS = ("%ctaid", "%clusterid", "%cluster_ctaid", "%cluster_ctarank")


def mixed_tile_stride(count: int) -> int:
    """The step of a coordinate with ``count`` tiles.

    The integer coprime to ``count`` that is nearest ``count`` times the
    golden section rounded to an integer (the lower of two equally near),
    or 1 where the range is too short to mix (fewer than five tiles).  The
    product is rounded first: for 20 tiles it is 12.36, rounded 12, and the
    step is 11, the lower of 11 and 13.
    """
    if count < 5:
        return 1
    target = round(count * _GOLDEN_SECTION)
    for delta in range(count):
        for candidate in (target - delta, target + delta):
            if 1 < candidate < count and math.gcd(candidate, count) == 1:
                return candidate
    return 1


def mixed_tile_coordinate_expr(expr: str, count: int, *, index_dtype: str) -> str:
    """``expr``, the linear coordinate of a block among ``count`` tiles, as
    the tile it runs under the knob (``expr`` itself where the step is 1).

    The product is taken in 64 bits where the last block's would not fit a
    signed 32-bit integer.
    """
    stride = mixed_tile_stride(count)
    if stride == 1:
        return expr
    if (count - 1) * stride < _INT32_LIMIT:
        return f"(({expr}) * {stride}) % {count}"
    return f"{index_dtype}((cutlass.Int64({expr}) * {stride}) % {count})"


def _reads_block_index(node: ast.AST) -> bool:
    return any(
        isinstance(child, ast.Attribute)
        and child.attr in _BLOCK_INDEX_CALLS
        and isinstance(child.value, ast.Attribute)
        and child.value.attr == "arch"
        for child in ast.walk(node)
    )


def names_block_register(asm: object) -> bool:
    """Whether the assembly text ``asm`` names a special register that says
    which block its thread runs in (``_BLOCK_REGISTERS``).  The registers of
    the launch's size (``%nctaid``, ``%nclusterid``, ``%cluster_nctaid``)
    are the same for every block and in either order."""
    return isinstance(asm, str) and any(
        register in asm for register in _BLOCK_REGISTERS
    )


def assembly_names_block_register(device_ir: DeviceIR) -> bool:
    """Whether an ``hl.inline_asm_elementwise`` of the kernel, in its loops
    or in a function compiled beside them (a reduction's combine function),
    names a register of the block (``names_block_register``).  Such
    assembly reads the block index where no check of the generated code
    sees it: in a string."""
    return any(
        names_block_register(
            node.kwargs.get("asm", node.args[0] if node.args else None)
        )
        for info in device_ir.graphs
        for node in info.graph.find_nodes(
            op="call_function", target=inline_asm_elementwise
        )
    )


def _own_expressions(statement: ast.stmt) -> list[ast.AST]:
    """What ``statement`` evaluates itself: a compound statement's header (its
    body's statements are visited on their own), a simple statement whole."""
    if isinstance(statement, ast.For):
        return [statement.target, statement.iter]
    if isinstance(statement, (ast.While, ast.If)):
        return [statement.test]
    if isinstance(statement, ast.With):
        return [item.context_expr for item in statement.items]
    if isinstance(statement, ast.FunctionDef):
        return []
    return [statement]


def check_block_index_readers(
    definition: ast.FunctionDef,
    coordinates: Iterable[str],
    *,
    dependent_launch: bool = False,
) -> None:
    """Refuse a kernel that reads the block index outside its tile coordinates.

    The knob changes which tile a block runs through the coordinates the grid
    decomposes into (``coordinates``, their variable names).  Code that turns
    the block index, or the index of the block's cluster, into a position of
    its own would still see the linear order, so a kernel with such a reader
    cannot take the knob.  A block's place in its cluster is refused with
    them, in both calls that read it: the check goes by what is read and
    does not ask along which axis a cluster lies.  One reader means the
    index itself: the
    dispatch-order index of a dependent launch's last-wave release
    (``pdl_cta``, ``passes/pdl.py``; ``dependent_launch``: the kernel is
    one), which asks when a block starts, not which tile it runs.
    """
    allowed = frozenset(coordinates)
    for statement in ast.walk(definition):
        if not isinstance(statement, ast.stmt):
            continue
        if not any(_reads_block_index(node) for node in _own_expressions(statement)):
            continue
        if (
            isinstance(statement, ast.Assign)
            and len(statement.targets) == 1
            and isinstance(statement.targets[0], ast.Name)
            and (
                statement.targets[0].id in allowed
                or dependent_launch
                and statement.targets[0].id.startswith(_DISPATCH_ORDER_INDEX)
            )
        ):
            continue
        raise exc.BackendUnsupported(
            "cute",
            "cute_mixed_tile_order on a kernel that reads the block index, "
            "its cluster's index or the block's place in its cluster outside "
            "the tile coordinates of its grid",
        )


def check_mixed_tile_order(
    pid: ProgramIDs | None,
    definition: ast.FunctionDef,
    *,
    planned_launch: bool = False,
    dependent_launch: bool = False,
    block_register_assembly: bool = False,
) -> None:
    """Refuse the knob on a kernel it cannot reorder.

    It reorders the tiles of one flat grid through that grid's coordinates:
    a kernel with several roots (one shared block index), another grid
    strategy, or a reader of the block index outside the coordinates keeps
    the linear order by not taking the knob (``check_block_index_readers``;
    ``block_register_assembly``: the kernel's inline assembly is such a
    reader, ``assembly_names_block_register``).  So does a kernel whose
    launch a host wrapper plans (``planned_launch``): the step is a
    bijection of the tiles only on the grid of exactly one block a tile
    that a flat kernel launches itself, and a plan may launch another.

    What is read is the kernel's own definition and the assembly of its
    graphs.  The functions a generated module imports are not: of those two
    read the block index, and neither makes a tile of it
    (``remainder_fill_runtime`` shares the elements of a fill out over the
    blocks of the launch, whatever tile each runs; the grid barrier belongs
    to kernels with several roots, refused here), and the cluster
    reductions of ``reduce_helpers`` read a block's rank in its cluster,
    which picks its share of one tile's row and no tile: the blocks of a
    cluster differ in the second component of the block index, and the
    coordinates are taken from the first.
    """
    if type(pid) is not FlatProgramIDs or pid.shared_pid_var is not None:
        raise exc.BackendUnsupported(
            "cute", "cute_mixed_tile_order on a kernel without one flat grid of tiles"
        )
    if planned_launch:
        raise exc.BackendUnsupported(
            "cute",
            "cute_mixed_tile_order on a kernel whose launch a host wrapper plans",
        )
    if block_register_assembly:
        raise exc.BackendUnsupported(
            "cute",
            "cute_mixed_tile_order on a kernel whose inline assembly names a "
            f"register of the block ({', '.join(_BLOCK_REGISTERS)})",
        )
    check_block_index_readers(
        definition,
        [info.pid_var for info in pid.pid_info],
        dependent_launch=dependent_launch,
    )


def _generate_in_linear_order(
    generator: KernelGenerator,
    func: HostFunction,
    config: Config,
    emit_repro_caller: bool,
    transforms: KernelTransforms,
) -> ast.Module:
    if config.cute_mixed_tile_order:
        raise exc.BackendUnsupported(
            "cute",
            "cute_mixed_tile_order on a kernel the whole-kernel generator "
            f"{generator.name} emits",
        )
    return generator.generate(func, config, emit_repro_caller, transforms)


def refuse_kernel_generators(
    generators: tuple[KernelGenerator, ...],
) -> tuple[KernelGenerator, ...]:
    """``generators`` with the knob refused by each.

    A whole-kernel generator returns its kernel ahead of the kernel
    definition passes, ``check_mixed_tile_order`` among them, and derives its
    tiles from the block index by itself (the split-K cluster kernel reads
    its rank and both tile coordinates from it): under the knob it would run
    in the linear order without a word.  A generator that declines a call
    (its transform policy) leaves the kernel to the ordinary path and its
    check."""
    return tuple(
        replace(generator, generate=partial(_generate_in_linear_order, generator))
        for generator in generators
    )
