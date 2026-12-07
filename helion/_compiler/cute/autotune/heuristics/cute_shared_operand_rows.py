"""Seeds of ``cute_share_invariant_operands``: the layout the knob changes
(on rows over several tile axes, that layout with the knob pinned off).

The knob stages an operand indexed by the reduction lanes alone (a
LayerNorm's weight and bias) once per CTA of several row groups
(``share_row_invariant_operands``).  It changes the code only of a
persistent row whose lanes load their packets in straight-line code, which
the compiler seeds of several rows per CTA rarely are: the rolled row seeds
loop over a chunk, the narrow ones load an element or two a lane.  This
family seeds that layout: the kernel's sole row on 2 and 4 one-warp rows a
CTA, persistent, at the row's 16-byte packet; where the knob is live, each
layout with the knob on and right after it its knob-off twin, so that the
search's own timing decides the staging kernel by kernel, and elsewhere the
layout alone.  On a GB300, OPT's residual add + LayerNorm of bf16
[12288, 768] rows ran 9.91 us cold there with the knob against 11.07
without; the commit that added the family holds the other measurements.

The kernel's structure offers the field at every extent (an operand
indexed by the reduction dimension alone beside a tiled row,
``ConfigSpec.cute_share_invariant_operand_sites``), so every shape of a
kernel has one structural fingerprint (``autotune_multi`` needs it).  The
family seeds the layout at a shape under two conditions:

* the layout exists.  A kernel of more than one reduction, rows on
  several tile axes none of whose static extents 2 or 4 rows divide, a
  row of no static extent, a dtype without a packet of two or more
  elements, a row whose lanes do not hold whole packets (its extent not a
  multiple of a warp's packets), a row past ``MAX_THREAD_LANES`` elements
  a lane, staged operands past the target's per-block shared memory
  (``target_facts.max_smem_per_block``, the backend's final check's
  limit), a row axis that takes no second row and a layout that
  normalization changes have none;
* the operand bytes the staging saves for each row of the CTA past the
  first (a read of every row-invariant operand, against one barrier and a
  shared-memory round trip a CTA) are at least the bytes of row data each
  row streams in (the row tensors it loads, ``_operand_and_row_bytes``,
  read only once the layout exists): the kernel's own tensors decide, with
  no device constant and no extent cutoff.  OPT's residual LayerNorm
  streams two bf16 rows of 768 against a bf16 weight and bias of 768: live
  and seeded at the equality.  A 512-wide mean with one 1024-byte weight
  beside two 1024-byte rows is below, where the search with the knob live
  landed worse than without it although staging can win there at equal
  config.

Rows on several tile axes (a LayerNorm over the dims of a permuted view,
as helion.inductor tiles Swin's windows over [Z, Y, X]) take each group on
the innermost axis whose static extent it divides, one row on every other
axis.  The staging pass is proven on one row axis, so the knob stays pinned
off there and the family seeds the layout alone, under the same two
conditions.

The knob is live at such a shape
(``ConfigSpec.cute_share_invariant_operand_fires``) where none of the pass's
known declines applies to the layout
(``share_row_invariant_operands.staging_declines``, read off the device
IR: a dropout's random cutoff, a side effect, an operand the row's first
reduction reads, a statistic of the row stored before an operand loads, no
row stored before the reductions); a decline read only off the generated
code renders the config as its knob-off twin (one timing lost, no result
changed).  Anywhere else normalization pins the knob off, an explicit True
included (a provided config's True warns once per binding, with the reason
recorded here), although the pass could stage some layout at such a shape
(4 rows of 128 threads at 2048 wide).  Seeds only, appended after every
older family (``postprocess_seed_configs``): no default and no earlier seed
changes.
"""

from __future__ import annotations

import math
from typing import TYPE_CHECKING
from typing import Any
from typing import cast

import torch

from .....exc import InvalidConfig
from .....language.memory_ops import load
from .....runtime.config import Config
from ....autotuner_heuristics.registry import AutotunerHeuristic
from ....utils import indexed_dims
from ... import target_facts
from ...reduction_lanes import WARP_THREADS
from .cute import _cute_static_block_extent
from .cute import _cute_tile_inner_block_dtype
from .cute import _cute_tile_seed_vec_width_for_dtype
from .cute import _row_tile_axes
from .cute import _seq_config_list

if TYPE_CHECKING:
    from collections.abc import Iterator

    from .....autotuner.config_spec import ReductionLoopSpec
    from ....compile_environment import CompileEnvironment
    from ....device_ir import DeviceIR

KEY = "cute_share_invariant_operands"
# One-warp rows of a seed's CTA.
GROUP_ROWS = (2, 4)
# The elements one thread keeps of its row: beyond it the row's values no
# longer stay in registers (a warp walks rows of up to 1024 elements).
MAX_THREAD_LANES = 32
# The boundary each staged operand's part of the image starts on.
IMAGE_ALIGNMENT = 16


class CuteSharedOperandRowsHeuristic(AutotunerHeuristic):
    """``shared_operand_row_seed_configs``, appended after every other seed
    (``postprocess_seed_configs``); a seed family of that postprocessor, not
    an entry of the ranked registry."""

    name = "cute_shared_operand_rows"
    backend = "cute"


def _host_loads(
    device_ir: DeviceIR,
) -> Iterator[tuple[torch.Tensor, bool, list[bool]]]:
    """Each ``hl.load`` of a host tensor: its fake tensor (the graphs'
    host-tensor nodes of one argument hold the same one), whether its
    subscript is all full slices (an operand the staging takes:
    ``share_row_invariant_operands``), and, for each dim of the tensor,
    whether the load takes it whole: a full slice, or a dim no entry names
    (one an Ellipsis spans, or past a short subscript).  A None takes a
    position of the subscript and no dim (``w[None, :]`` takes the 1-D
    ``w`` whole)."""
    for info in device_ir.graphs:
        for node in info.graph.find_nodes(op="call_function", target=load):
            index = node.args[1]
            source = node.args[0]
            tensor = (
                source.meta.get("val") if isinstance(source, torch.fx.Node) else None
            )
            if (
                isinstance(index, (list, tuple))
                and index
                and isinstance(tensor, torch.Tensor)
            ):
                dims = indexed_dims(tensor.ndim, index)
                named = {dim for dim in dims if dim is not None}
                full = {
                    dim
                    for dim, item in zip(dims, index, strict=True)
                    if isinstance(item, slice) and item == slice(None)
                }
                yield (
                    tensor,
                    all(
                        isinstance(item, slice) and item == slice(None)
                        for item in index
                    ),
                    [dim in full or dim not in named for dim in range(tensor.ndim)],
                )


def _operand_bytes(device_ir: DeviceIR) -> dict[int, int]:
    """The bytes of each operand the kernel loads with an all-slice
    subscript, each once however many graphs load it."""
    return {
        id(tensor): tensor.numel() * tensor.element_size()
        for tensor, all_slices, _ in _host_loads(device_ir)
        if all_slices
    }


def _operand_and_row_bytes(device_ir: DeviceIR) -> tuple[int, int]:
    """The bytes of the operands (``_operand_bytes``), and the bytes a row
    of the tensors the kernel loads with a row index streams in: the
    elements of the dims each load takes whole (``_host_loads``), times the
    element size, each tensor once.  A load that takes every dim whole is
    no row's stream: an operand, or one under a None or an Ellipsis, which
    the staging does not take either.  It reads those dims' sizes: call it
    only once the layout exists, whose row is static."""
    rows: dict[int, int] = {}
    for tensor, _, whole in _host_loads(device_ir):
        if all(whole):
            continue
        elements = math.prod(
            int(tensor.shape[dim]) for dim, full in enumerate(whole) if full
        )
        rows[id(tensor)] = max(
            rows.get(id(tensor), 0), elements * tensor.element_size()
        )
    return sum(_operand_bytes(device_ir).values()), sum(rows.values())


def shared_operand_row_carriers(
    env: CompileEnvironment, device_ir: DeviceIR
) -> tuple[list[Config], str]:
    """The kernel's sole row reduction on ``GROUP_ROWS`` one-warp rows per
    CTA, persistent, at the 16-byte packet of the row's dtype: a carrier
    where the kernel offers the knob, where its normalized config keeps those
    threads, that width and the row persistent, and where the staged
    operands fit the target's per-block shared memory; and when there are
    none, why."""
    spec = env.config_spec
    if not spec.cute_share_invariant_operand_sites:
        return [], "the kernel loads no operand indexed by the reduction alone"
    axes = _row_tile_axes(env, device_ir) if len(spec.reduction_loops) == 1 else None
    if axes is None:
        return [], "its rows are not tile axes of one loop beside a sole row reduction"
    rl_spec = cast("ReductionLoopSpec", spec.reduction_loops[0])
    rdim_id = rl_spec.block_id
    extent = _cute_static_block_extent(env, rdim_id)
    vec = _cute_tile_seed_vec_width_for_dtype(
        _cute_tile_inner_block_dtype(env, device_ir, rdim_id, allow_symbolic=True)
    )
    if extent is None:
        return [], "its row has no static extent"
    if vec < 2 or rdim_id not in spec.cute_vector_widths.valid_block_ids():
        return [], "its row takes no packets of two or more elements"
    if extent % (WARP_THREADS * vec):
        return [], (
            f"its {extent}-element row is no whole number of {vec}-element "
            f"packets on each lane of a warp"
        )
    if extent // WARP_THREADS > MAX_THREAD_LANES:
        return [], (
            f"its {extent}-element row holds more than {MAX_THREAD_LANES} "
            "elements on each lane of a warp"
        )
    # One shared image of every operand, each on an ``IMAGE_ALIGNMENT``
    # boundary, with the alignment padding the footprint adds; no row
    # tensor's size is read.
    staged = (
        IMAGE_ALIGNMENT
        - 1
        + sum(
            -(-size // IMAGE_ALIGNMENT) * IMAGE_ALIGNMENT
            for size in _operand_bytes(device_ir).values()
        )
    )
    limit = target_facts.max_smem_per_block(env.device, spec.target_device_capability)
    if staged > limit:
        return [], (
            f"its staged operands ({staged} bytes) pass the target's "
            f"{limit}-byte per-block shared memory"
        )
    carriers: list[Config] = []
    placed = False
    for rows in GROUP_ROWS:
        axis = _group_axis(env, axes, rows)
        if axis is None:
            continue
        placed = True
        row_spec = cast("Any", spec.block_sizes.block_id_lookup(axis))
        if not row_spec.min_size <= rows <= row_spec.max_size:
            continue
        # The rows of the group on one tile axis, one row on each other.
        blocks = dict.fromkeys(axes, 1)
        blocks[axis] = rows
        values: dict[str, Any] = {
            "block_sizes": _seq_config_list(spec.block_sizes, blocks),
            "num_threads": _seq_config_list(
                spec.num_threads, {**blocks, rdim_id: WARP_THREADS}
            ),
            "reduction_loops": [None],
            "cute_vector_widths": _seq_config_list(
                spec.cute_vector_widths, {rdim_id: vec}
            ),
        }
        try:
            normalized = spec.normalized_config(Config.from_dict(values)).config
        except InvalidConfig:
            continue
        # The staging changes persistent rows only.  Without this check 13
        # train and carried kernels gain carriers whose rows normalization
        # rolls, where the knob changes nothing (var_mean_0ada225c0a04's
        # 1024-wide rows take loops of 512 at two rows a CTA, 256 at four).
        if any(normalized.get(key) != value for key, value in values.items()):
            continue
        carriers.append(Config.from_dict(values))
    if not placed:
        return [], (
            "its rows are on several tile axes, none of whose static extents "
            "2 or 4 rows divide"
        )
    if not carriers:
        return [], (
            "normalization keeps neither 2 nor 4 one-warp rows a CTA, "
            "persistent, at its packet"
        )
    return carriers, ""


def _group_axis(env: CompileEnvironment, axes: list[int], rows: int) -> int | None:
    """The tile axis a group of ``rows`` rows takes: the kernel's one row
    axis, whatever its extent (a last CTA of masked rows, as the family
    seeded one axis before), or of several (a LayerNorm whose rows a
    [B, H, W] tiling walks) the innermost whose static extent the group
    divides, so that no CTA holds a masked row; None where it divides none,
    which drops the group."""
    if len(axes) == 1:
        return axes[0]
    for block_id in reversed(axes):
        extent = _cute_static_block_extent(env, block_id)
        if extent is not None and extent % rows == 0:
            return block_id
    return None


def record_share_invariant_operand_fires(
    env: CompileEnvironment, device_ir: DeviceIR
) -> list[Config]:
    """Record whether the knob is live at this shape
    (``ConfigSpec.cute_share_invariant_operand_fires``): its layout exists,
    the operand bytes the staging saves for each extra row of the CTA reach
    the bytes each row streams in (the module docstring), and none of the
    pass's known declines applies to that layout (``staging_declines``).
    Record why not
    (``ConfigSpec.cute_share_invariant_operand_pin_reason``), and return the
    carriers the family seeds: those of a shape that holds the layout and
    the bytes, live or not (never live on rows over several tile axes,
    which the pass does not stage)."""
    # The heuristics load while helion initializes, before the device IR the
    # pass's module imports (as in ``search_surface.register_search_surface``).
    from ...share_row_invariant_operands import staging_declines

    carriers, reason = shared_operand_row_carriers(env, device_ir)
    if carriers:
        # Only a kernel with a layout reads its sizes: a dynamic row has
        # none, and reading a symbolic size would guard it.
        operand_bytes, row_bytes = _operand_and_row_bytes(device_ir)
        if operand_bytes < row_bytes:
            carriers, reason = (
                [],
                (
                    f"its row-invariant operands' {operand_bytes} bytes per row are "
                    f"below the {row_bytes} bytes of row data each row streams in"
                ),
            )
    live = bool(carriers)
    axes = _row_tile_axes(env, device_ir) if carriers else None
    if axes is not None and len(axes) > 1:
        # Rows on several tile axes take the layout alone: the staging pass
        # is proven on one row axis (share_row_invariant_operands), so the
        # knob stays pinned off.
        live, reason = (
            False,
            "its rows are on several tile axes, which the staging pass does not take",
        )
    elif live and (declined := staging_declines(device_ir)):
        live, reason = False, declined
    env.config_spec.cute_share_invariant_operand_fires = live
    env.config_spec.cute_share_invariant_operand_pin_reason = reason
    return carriers


def shared_operand_row_seed_configs(
    env: CompileEnvironment, device_ir: DeviceIR
) -> list[Config]:
    """The carriers: where the knob is live, each with
    ``cute_share_invariant_operands`` on and right after it with the knob off
    (its twin, the same config with only the knob flipped), so that the
    search times both and keeps the staging only where it wins; elsewhere as
    they are (the layout alone, where a known decline of the pass applies:
    ``staging_declines``).  Whether the knob is
    live is recorded first, so that the seeds normalize with the knob kept."""
    carriers = record_share_invariant_operand_fires(env, device_ir)
    if not env.config_spec.cute_share_invariant_operand_fires:
        return carriers
    return [
        seed
        for carrier in carriers
        for seed in (
            Config.from_dict({**carrier.config, KEY: True}),
            Config.from_dict({**carrier.config, KEY: False}),
        )
    ]
