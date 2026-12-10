"""Per-tile completion of an ``hl.barrier()`` on Metal.

A kernel ``for tiles of phase 0: ...; hl.barrier(); for tiles of phase 1:
...`` normally runs its phases in one flat launch ordered by tickets
(``ticketed_phases.py``): every phase-1 task waits for all of phase 0.  When
each phase-1 task reads only what one group of phase-0 tasks wrote, that
wait is wider than the dependency.  Split-K is the usual case: partials over
``[chunks, g, r]`` tiles, a combine over ``[g, r]`` tiles that reads every
chunk of its own ``(g, r)`` tile.

Then the launch has only phase 0's tasks.  Each task, once done, counts
itself on its group's counter, and the task that completes the count runs
the group's phase-1 task in the same threadgroup.  No task waits for
another, so nothing depends on which threadgroups are co-resident; each
group's phase 1 overlaps the other groups' phase 0.  The last arriver resets
its counter to zero, so the counters are zero again when the launch ends.

:func:`plan_tile_completion` proves the dependency from the kernel's memory
accesses (``tile_dependency.TileAccess``) or returns ``None``, and the
ticketed launch stays.  The proof asks, for a kernel of two phases of one
root each:

* phase 1 writes no allocation phase 0 reads or writes, and neither phase
  touches an allocation the other uses through an atomic or an unknown
  address;
* each phase-1 axis that one tile does not cover is matched to a phase-0
  axis of the same extent and block size, through a dimension of every allocation phase 0 writes and
  phase 1 reads (a "handed-on" allocation): every phase-0 store indexes that
  dimension with the phase-0 axis's tile and every phase-1 access with the
  phase-1 axis's tile, unshifted and unscaled, over one view;
* neither root's loop is flattened;
* no load or store subscript holds ``None``: ``TileAccess`` numbers its
  subscripts by position, so behind a new axis they name the wrong
  dimension (KNOWN_GAPS.md, ``memory-op-facts-behind-new-axis``);
* a matched dimension spans the axes' extent, provably for a symbolic size,
  and is not of size 1, whose subscript codegen drops (every tile then names
  element 0);
* the kernel has no ``torch.topk`` where phase 0 may have no tasks: phase 1's
  case then stays in the dispatch beside the copy the completing task runs,
  and a selection runs once per kernel body.

A phase-1 task is a group: the phase-0 tasks with its tile on the matched
axes (the unmatched phase-0 axes count them).  So phase-1 task ``t``
touches, in a handed-on allocation, only elements whose matched coordinates
lie in tile ``t``, and only the phase-0 tasks of group ``t`` store there.
Everything else phase 1 reads, phase 0 doesn't write.  The handed-on buffers
keep their ``coherent(device)`` access (``msl_phases.coherent_buffers``).
The proof saw separate, non-overlapping allocations: a call where an
argument either phase writes shares its storage with another argument, or
overlaps itself, runs every phase-1 task after all of phase 0 instead
(``metal_jit``, ``ticketed_phases.serialize_tiles``).
"""

from __future__ import annotations

import dataclasses
from typing import TYPE_CHECKING

import sympy
import torch

from ...language import memory_ops

if TYPE_CHECKING:
    from ...runtime.config import Config
    from ..compile_environment import CompileEnvironment
    from ..device_ir import DeviceIR
    from ..tile_dependency import TileAccess

#: The generated module global (``ticketed_phases.order_phases``) holding
#: what a call-time check of a per-tile launch needs: the tensor arguments
#: either phase writes, which must not share storage with another argument
#: or overlap themselves (``kept_apart``), and the names and task counts
#: ``ticketed_phases.serialize_tiles`` rewrites when one does.
TILE_COMPLETION_GLOBAL = "_METAL_TILE_COMPLETION"


@dataclasses.dataclass(frozen=True)
class TileCompletion:
    """A proved per-tile completion: phase-1 axis block id -> the phase-0
    axis block id it is matched to, in phase 1's axis order.  A phase-1
    axis left out has one task."""

    matched: tuple[tuple[int, int], ...]
    #: Whether phase 0 may have no task in a group at run time (a group axis
    #: over a scalar argument): then the launch runs phase 1's tasks itself.
    may_be_empty: bool = False


def _layout(access: TileAccess) -> tuple[object, ...]:
    return (access.tensor_shape, access.tensor_strides, access.storage_offset)


def _tile_dims(access: TileAccess, block_id: int) -> set[int]:
    """The dimensions ``access`` indexes with exactly ``block_id``'s tile."""
    return {
        dim
        for dim, block, scale, offset, scalar in zip(
            access.subscript_dims,
            access.subscript_affine_block_ids,
            access.subscript_index_scales,
            access.subscript_offsets,
            access.subscript_is_scalar,
            strict=True,
        )
        if block == block_id and scale == 1 and offset == 0 and not scalar
    }


def plan_tile_completion(device_ir: DeviceIR, config: Config) -> TileCompletion | None:
    """The per-tile completion of ``device_ir``'s barrier under ``config``,
    or ``None`` when it can't be proved (module docstring)."""
    from ..compile_environment import CompileEnvironment

    graph = device_ir.tile_dependency_graph
    phases = [phase.roots for phase in device_ir.phases]
    if graph is None or phases != [[0], [1]] or len(graph.task_families) != 2:
        return None
    if graph.crosses_ranks():
        return None
    env = CompileEnvironment.current()
    families = graph.task_families
    if not all(axis.canonical_origin for f in families for axis in f.axes):
        return None
    # A flattened loop numbers its tiles on one axis, not by the axes the
    # match below pairs.
    if any(
        env.block_sizes[env.canonical_block_id(axis.block_id)].is_flattened(config)
        for f in families
        for axis in f.axes
    ):
        return None
    if _new_axis_subscript(device_ir):
        return None
    by_root: list[list[TileAccess]] = [[], []]
    for access in graph.accesses:
        if access.root not in (0, 1):
            return None
        by_root[access.root].append(access)
    allocations = [{a.allocation_id for a in accesses} for accesses in by_root]
    if -1 in allocations[0] | allocations[1]:
        return None
    written = [
        {a.allocation_id for a in accesses if a.kind == "store" or a.is_atomic}
        for accesses in by_root
    ]
    if written[1] & allocations[0]:
        return None
    shared = allocations[0] & allocations[1]
    if any(
        a.is_atomic
        for accesses in by_root
        for a in accesses
        if a.allocation_id in shared
    ):
        return None
    handed_on = written[0] & allocations[1]
    if not handed_on:
        return None

    def block_size(block_id: int) -> object:
        return env.block_sizes[env.canonical_block_id(block_id)].from_config(config)

    def same_extent(first: object, second: object) -> bool:
        if first is None or second is None:
            return False
        if isinstance(first, str) or isinstance(second, str):
            return first == second
        return sympy.simplify(sympy.sympify(first) - sympy.sympify(second)) == 0

    matched: list[tuple[int, int]] = []
    for axis1 in families[1].axes:
        found = None
        for axis0 in families[0].axes:
            if axis0.block_id in {b0 for _, b0 in matched}:
                continue
            if not same_extent(axis0.extent, axis1.extent):
                continue
            size0, size1 = block_size(axis0.block_id), block_size(axis1.block_id)
            if size0 is None or size0 != size1:
                continue
            if all(
                _matches(
                    env,
                    by_root,
                    allocation,
                    axis0.block_id,
                    axis1.block_id,
                    axis1.extent,
                )
                for allocation in handed_on
            ):
                found = axis0.block_id
                break
        if found is None:
            if _one_task(env, config, axis1.extent, block_size(axis1.block_id)):
                # One tile covers the axis: every phase-1 task has
                # coordinate 0 there, and every element of it.
                continue
            return None
        matched.append((axis1.block_id, found))
    # A group without phase-0 tasks would never run its phase-1 task: where
    # that can happen, a launch with no phase-0 task runs phase 1's.
    group_axes = set(families[0].logical_axis_order) - {b0 for _, b0 in matched}
    may_be_empty = any(
        not _positive(env, config, axis.extent)
        for axis in families[0].axes
        if axis.block_id in group_axes
    )
    if may_be_empty and _has_topk(device_ir):
        # Phase 1's case then stays in the dispatch beside the copy the
        # completing task runs, and a torch.topk site's selection runs once
        # per kernel body (``metal_jit._check_selections_run_once``).
        return None
    return TileCompletion(tuple(matched), may_be_empty)


def _new_axis_subscript(device_ir: DeviceIR) -> bool:
    """Whether a load or store of ``device_ir`` subscripts with ``None``."""
    return any(
        node.op == "call_function"
        and node.target in (memory_ops.load, memory_ops.store)
        and isinstance(index := node.args[1], (list, tuple))
        and any(i is None for i in index)
        for graph in device_ir.graphs
        for node in graph.graph.nodes
    )


def _has_topk(device_ir: DeviceIR) -> bool:
    return any(
        node.target is torch.ops.aten.topk.default
        for graph in device_ir.graphs
        for node in graph.graph.nodes
    )


def _one_task(
    env: CompileEnvironment, config: Config, extent: object, block: object
) -> bool:
    """Whether a tile of ``block`` elements covers an axis of ``extent``."""
    if not isinstance(block, int) or not isinstance(extent, (int, sympy.Expr)):
        return False
    value = env.config_value(extent, config)
    return value is not None and 0 < value <= block


def _positive(env: CompileEnvironment, config: Config, extent: object) -> bool:
    """Whether an axis has a task under ``config``: a positive extent, or
    one over the config's values (a tunable chunk count) that is."""
    if isinstance(extent, sympy.Expr) and extent.is_positive:  # pyrefly: ignore[missing-attribute]
        return True
    if isinstance(extent, (int, sympy.Expr)):
        value = env.config_value(extent, config)
        return value is not None and value > 0
    return False


def _matches(
    env: CompileEnvironment,
    by_root: list[list[TileAccess]],
    allocation: int,
    block0: int,
    block1: int,
    extent: object,
) -> bool:
    """Whether one dimension of ``allocation`` is indexed by ``block0``'s
    tile in every phase-0 store and by ``block1``'s in every phase-1 access,
    all through one exact view, and spans the axes' ``extent``."""
    stores = [
        a for a in by_root[0] if a.allocation_id == allocation and a.kind == "store"
    ]
    uses = [a for a in by_root[1] if a.allocation_id == allocation]
    accesses = stores + uses
    if not stores or not uses:
        return False
    # One shape, stride and offset, symbol for symbol: one view of the
    # allocation, so a dimension names the same elements in every access
    # (a tunable chunk count leaves the layout symbolic, not inexact).
    if len({_layout(a) for a in accesses}) != 1:
        return False
    dims = set.intersection(
        *(_tile_dims(a, block0) for a in stores),
        *(_tile_dims(a, block1) for a in uses),
    )
    # The dimension spans the axis: one of size 1, whose subscript codegen
    # drops (every tile then names element 0), spans no wider axis, and a
    # symbolic size only where it provably covers the extent, where codegen
    # keeps its subscript.
    shape = accesses[0].tensor_shape
    return isinstance(extent, (int, sympy.Expr)) and any(
        env.known_nonnegative(sympy.sympify(shape[dim]) - sympy.sympify(extent))
        and (not isinstance(shape[dim], (int, sympy.Integer)) or shape[dim] != 1)
        for dim in dims
    )
