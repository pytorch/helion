"""Rows masked along their contiguous axis: the wide-row seed with 16-byte
packets and one tile across the row.

``CutePointwiseVecHeuristic._wide_row_packet_seeds`` gives a two-axis
pointwise kernel rows of 32-byte packets: a row per thread, the lane
threads' packets side by side (strided lanes), at most four of them per lane
thread and tile, the tile the row's extent rounded down to a power of two.
A concatenation along the contiguous axis loads every input under an
``extra_mask`` of its part of the row (``c < 24`` and ``c >= 24`` for two
inputs of 24 channels), so an element reads one input's loads.  Two things
keep that seed far from such a kernel's best config:

- A masked load takes a packet only where its mask is one value over the
  packet, which the lowering proves where the part's bounds are multiples
  of the vector width.  They are multiples of the 16-byte packet more often
  than of the 32-byte one: 24 bf16 channels are three 16-byte packets and
  one and a half 32-byte ones, and the wide-row seed renders that kernel's
  loads one element at a time.
- Rounded down, the tile leaves the row's remainder to a second CTA of as
  many threads: 16 of 48 channels, 32 of 288.

The seed of this family is the wide-row seed's CTA (its rows and lane
threads, loop order, lane layout and CTAs-per-SM minimum) with 16-byte
packets and the row's extent rounded up to a power of two as its tile, under
``cute_guarded_lanes`` and ``cute_uniform_lane_compares``: every packet is
one predicated load, the lanes past the row's end are masked off as the
parts of the row that a load does not cover are, a thread skips what its
masks turn off, and the strided lanes spread the row's packets evenly over
the lane threads.  The tile stays within the wide-row seed's four 32-byte
loads per lane thread (eight 16-byte packets), so a row wider than eight
lane threads of that many gets no seed: at 16 packets per thread the lane
loop of the second kernel below no longer issues its loads ahead of its
arithmetic (``split_lane_loads``).

Kernel time in microseconds on B200, each kernel's configs interleaved in
one process: GhostNet's BatchNorm + ReLU concatenated behind a passed-through
activation over ``[6422528, 24 + 24]`` bf16 (better-benchmark's
pointwise_808b2a6357bd), and Inception-v3's four BatchNorm + ReLU branches
over ``[156800, 64 + 64 + 96 + 64]`` (pointwise_e4b7b0947416):

==========================================  =====  =====
the wide-row seed                             515    260
16-byte packets under their guard, its tile   324    132
and the tile across the row (this seed)       229   55.5
the fastest config of any recorded search     224   60.8
==========================================  =====  =====

Read at this seed's tile as well: 32-byte packets on the second kernel,
whose bounds they divide, 71.9; the seed without the two knobs 232 and 53.7;
with 32 rows per CTA and no CTAs-per-SM minimum 222 and 54.0.  The last two
differ from the seed by under 4%, in either direction, so it keeps the
wide-row seed's CTA, and the knobs, under which a packet that a part's
bounds mask off is not loaded and a lane past the row's end computes
nothing.  Both kernels are bf16; an fp32 row takes the same packets, of
four elements, and was not timed.

Planted where the kernel has the wide-row seed (a grid of two tiles whose
rows hold whole 32-byte packets), the stores that the two tiles index have
the row contiguous (a transposed store's layouts are
``CuteTransposedStoreSeedsHeuristic``'s: rows of 16-byte packets read 2.5x
behind them on better-benchmark's ``pad_vocab_and_transpose``; a store
whose subscripts do not resolve to the two tiles, as one through ``2 *
tile.index``, is not read) and the lowering takes every load as predicated
16-byte packets along the row, which the seed reads from the graph
(``_loads_take_row_packets``): a bf16 or fp32 tensor of static shape laid
out in aligned packets, loaded along the row from a multiple of the packet,
under a mask whose bounds are multiples of it, ahead of the kernel's stores
and of what else stops a packet behind it.  Without that the seed's config
renders element loads behind their masks and no kernel was timed with it,
so there is no seed: for a concatenation of 20 and 28 channels, a part read
from an offset of 20 or of 24 spelled as 1 and 23, a kernel of dynamic
shapes (the bounds are symbols), 8-byte elements, a gather along the row,
an operand of one element broadcast along it or of none, a load of what the
kernel has just stored or behind an ``hl.device_print`` or an exact GELU.
Nor is there one for fp16, whose masked packets load from an anchor and
select every lane, for integer rows, whose packets the seeds of this
backend do not vouch for, for a mask of one value per row, which is not a
part of the row, for a load without a mask beside the masked ones, whose
packets past the row's end load from an anchor, or for a store to another
tensor ahead of a load, which the lowering has to prove apart from the
loaded tensor and this reading of the graph does not.  Nor is there one
where a store is not proven apart from the tensors the kernel loads and
from its other stores', a store in place included, or the kernel holds
another call kept for its effect, an ``hl.device_print`` behind the loads
among them (``cute_nest_storage.lanes_may_reorder``): a lane thread runs
its packets as the lanes of one loop.  Seeds only, appended after every
older family (``postprocess_seed_configs``), which ranks the seed first for
a search that times only some of the seeds (``autotuner_lead_seeds``).
"""

from __future__ import annotations

from copy import deepcopy
from typing import TYPE_CHECKING

import torch
from torch.fx import Node

from ....._utils import next_power_of_2
from .....exc import InvalidConfig
from .....language._gelu_tanh_approx import _gelu_erf
from .....language.memory_ops import load
from .....runtime.config import Config
from ....autotuner_heuristics.registry import AutotunerHeuristic
from ....fx_side_effects import is_impure_node
from ....variable_origin import BlockSizeOrigin
from ...emitters.lane_packets import PREDICATED_LANE_DTYPES
from ...indexing import match_cute_shifted_tile_index
from ...indexing import unwrap_cute_broadcast_index
from ...memory_ops import cute_tensor_is_empty
from ...transposed_stores import _packet_graph_ids
from ..search_surface import guarded_lanes_offered
from ..search_surface import packet_tile_storage_order
from .cute import CutePointwiseVecHeuristic
from .cute_nest_storage import lanes_may_reorder
from .cute_transposed_store_seeds import CuteTransposedStoreSeedsHeuristic

if TYPE_CHECKING:
    from collections.abc import Sequence

    from ....compile_environment import CompileEnvironment
    from ....device_ir import DeviceIR

# The bytes of a lane's packet.
PACKET_BYTES = 16
# ``index < bound`` and ``index >= bound``: the two ends of a part of the row.
_PART_BOUNDS = (torch.ops.aten.lt.Scalar, torch.ops.aten.ge.Scalar)


class CuteMaskedRowPacketsHeuristic(AutotunerHeuristic):
    """``masked_row_packet_seed_configs``, appended after every other seed
    (``postprocess_seed_configs``); a seed family of that postprocessor, not
    an entry of the ranked registry."""

    name = "cute_masked_row_packets"
    backend = "cute"


def _tile_block(device_ir: DeviceIR, node: object) -> int | None:
    """The block of the tile that ``node`` is, as a subscript or as the
    argument of ``tile_index``: a node whose value is a block-size symbol
    (``memory_ops._cute_tile_axis_block_id``; a tile's begin or end is not)."""
    value = node.meta.get("val") if isinstance(node, Node) else None
    if not isinstance(value, torch.SymInt):
        return None
    host_function = device_ir.host_function
    assert host_function is not None
    found = host_function.expr_to_origin.get(value._sympy_())
    if found is None or not isinstance(found.origin, BlockSizeOrigin):
        return None
    return found.origin.block_id


def _row_shifts(device_ir: DeviceIR, node: object, row: int) -> tuple[int, ...] | None:
    """The integers that ``node`` adds to the index of ``row``'s tile, one
    for each scalar it adds or subtracts: none for the tile as a subscript
    and for its ``tile.index``, -24 for ``tile.index - 24``, -23 and -1 for
    ``(tile.index - 1) - 23`` (``match_cute_shifted_tile_index``, as the load
    lowering reads a shifted lane coordinate).  None for another tile, for a
    shift that is not a Python integer (a size of dynamic shapes) and for any
    other value, a loaded index among them."""
    if _tile_block(device_ir, node) == row:
        return ()
    shifted = match_cute_shifted_tile_index(node)
    if shifted is None or _tile_block(device_ir, shifted[0].args[0]) != row:
        return None
    shifts: list[int] = []
    for term in shifted[1]:
        if type(term) is not int:
            return None
        shifts.append(term)
    return tuple(shifts)


def _masks_whole_packets(device_ir: DeviceIR, mask: object, row: int, vec: int) -> bool:
    """Whether ``mask`` is a part of the row that no packet of ``vec``
    elements straddles: ``index < bound``, ``index >= bound`` or the ``&`` of
    such, behind added axes (``part[None, :]``), where ``index`` is the index
    of ``row``'s tile plus integers (``_row_shifts``) and ``bound`` is a
    Python integer that differs from their sum by a multiple of ``vec``.  The
    seed-time reading of ``memory_ops._cute_lane_uniform_compare``, by which
    the lowering keeps a masked load's packet: it folds the integers of a
    compare, where a load's subscript is asked of each of its own
    (``_loads_packets``), and it proves more forms (``<=`` and ``>``, ``|``),
    which get no seed here.  A mask of the other tile
    (one value per row) is not a part of the row, a bound that is a kernel
    argument or a size of dynamic shapes is no known multiple, and no mask
    is no part."""
    # ``part[None, :]``: the mask along the row with axes added.
    mask = unwrap_cute_broadcast_index(mask)
    if mask is None or mask.op != "call_function" or mask.kwargs or len(mask.args) != 2:
        return False
    left, right = mask.args
    if mask.target is torch.ops.aten.bitwise_and.Tensor:
        return _masks_whole_packets(device_ir, left, row, vec) and _masks_whole_packets(
            device_ir, right, row, vec
        )
    if mask.target in _PART_BOUNDS:
        shifts = _row_shifts(device_ir, left, row)
        return (
            shifts is not None
            and type(right) is int
            and (right - sum(shifts)) % vec == 0
        )
    return False


def _loads_packets(
    env: CompileEnvironment, device_ir: DeviceIR, node: Node, row: int, vec: int
) -> bool:
    """Whether the lowering takes the ``load`` ``node`` as one predicated
    packet of ``vec`` elements (``PACKET_BYTES``) per lane of ``row``'s tile
    under ``cute_guarded_lanes`` (``memory_ops._cute_vector_load_ctx``, then
    the mask proof of the load lowering):

    - the last subscript runs along the row: its tile, or the tile's index
      plus a multiple of ``vec`` (the later parts of a concatenation), so
      that a lane's packet is one aligned packet of the tensor.  The
      lowering asks it of every integer the subscript adds, so ``(index -
      1) - 23`` loads elements where ``index - 24`` loads packets.  A
      gather along the row loads elements.
    - the other subscripts are the other tile: a coordinate computed from
      the row's index need not hold one value over a packet, and no
      computed coordinate is read here.
    - the tensor's last dim is its lane dim, the first of stride one, and
      not of one element: a dim of one is broadcast, its subscript lowers to
      0 and the load reads that element for every lane.
    - the tensor is not known to be without elements
      (``memory_ops.cute_tensor_is_empty``, the lowering's own test): one
      that is, which a valid program reads under a mask that is never on,
      the lowering loads one element at a time.
    - the tensor takes the packet as an unmasked load would
      (``CuteTransposedStoreSeedsHeuristic._packet``: a packet dtype of this
      element size, a row of whole packets from a tile that begins at one,
      the tensor's base and its other strides multiples of the packet, all
      static), and its dtype loads predicated (``PREDICATED_LANE_DTYPES``:
      an fp16 packet loads from an anchor and selects every lane).
    - the mask is a part of the row that no packet straddles
      (``_masks_whole_packets``).
    """
    tensor_node, subscripts = node.args[:2]
    mask = node.args[2] if len(node.args) > 2 else None
    tensor = tensor_node.meta.get("val") if isinstance(tensor_node, Node) else None
    if (
        not isinstance(tensor, torch.Tensor)
        or not isinstance(subscripts, (list, tuple))
        or not subscripts
        or len(subscripts) != tensor.ndim
    ):
        return False
    *others, last = subscripts
    shifts = _row_shifts(device_ir, last, row)
    contiguous = [
        dim
        for dim, stride in enumerate(tensor.stride())
        if type(stride) is int and stride == 1
    ]
    return (
        shifts is not None
        and all(shift % vec == 0 for shift in shifts)
        and all(_tile_block(device_ir, other) not in (None, row) for other in others)
        and contiguous[:1] == [tensor.ndim - 1]
        and not env.known_equal(tensor.shape[-1], 1)
        and not cute_tensor_is_empty(env, tensor)
        and tensor.dtype in PREDICATED_LANE_DTYPES
        and CuteTransposedStoreSeedsHeuristic._packet(
            env, device_ir, tensor, tensor.ndim - 1, row, PACKET_BYTES, False, False
        )
        == vec
        and _masks_whole_packets(device_ir, mask, row, vec)
    )


def _loads_precede_effects(device_ir: DeviceIR) -> bool:
    """Whether no load of the kernel follows a node with an effect, in the
    order code generation lowers them (``codegen_node_order``).  Such a
    node is a store, any other call that the graph keeps for its effect
    (``is_impure_node``: an ``hl.device_print``) except the control flow
    whose graphs the walk enters, and an exact GELU.  The lowering loads a
    packet above the statements of its lane loop's body, which it does only
    where every statement ahead of the load is proven not to write the
    loaded tensor (``memory_ops._cute_tile_unroll_hoist_allowed``): a load
    of what the kernel has just stored reads elements, and so does one
    behind a store to a tensor that may share its buffer or behind a
    statement whose effect the lowering does not know.  A print is one, and
    so is the exact GELU (``_gelu_erf``), a pure op that the lowering emits
    as a call of a helper it does not prove free of effects
    (``_cute_gelu_erf_exact_f32x2``); the tanh form is inline arithmetic.
    The op is named here because the graph shows the op and not the
    statement: another that came to be emitted through such a helper would
    have to be named too.

    The reading is narrower than the lowering.  It proves no two tensors
    apart, so a store to a fresh output between two loads, which keeps
    their packets, does not pass either; a tensor loaded and then stored
    in place does.  The walk takes an ``if``'s branch before its ``else``,
    so a store in the one counts as ahead of a load in the other, which no
    thread runs after it.

    Passing is not getting the seed: ``masked_row_packet_seed_configs``
    also asks that every store is into a tensor proven apart from the
    tensors the kernel loads (``lanes_may_reorder``), so the kernel that
    stores in place gets none."""
    # The heuristics are imported while ``device_ir`` still is.
    from ....device_ir import codegen_node_order
    from ....device_ir import control_flow_child_graph_ids

    effect = False
    for _graph_id, node in codegen_node_order(
        device_ir.graphs, device_ir.root_ids, repeat_conditions=False, unreached=False
    ):
        if node.op != "call_function":
            continue
        if node.target is load:
            if effect:
                return False
        elif node.target is _gelu_erf or (
            is_impure_node(node) and not control_flow_child_graph_ids(node)
        ):
            effect = True
    return True


def _loads_take_row_packets(
    env: CompileEnvironment, device_ir: DeviceIR, row: int, vec: int
) -> bool:
    """Whether every load of the kernel sits where the lowering takes a
    tile's lanes as packets (``_packet_graph_ids``: not in a nested loop or
    under a test of a tensor's value), ahead of the kernel's stores and of
    what else stops a packet behind it (``_loads_precede_effects``), and
    takes ``row``'s lanes as predicated packets of ``vec`` elements
    (``_loads_packets``): the loads of a concatenation along the row whose
    parts are whole packets.  A kernel that is offered
    ``cute_guarded_lanes`` has a load."""
    packet_graphs = set(_packet_graph_ids(device_ir))
    loads = [
        (graph_id, node)
        for graph_id, info in enumerate(device_ir.graphs)
        for node in info.graph.find_nodes(op="call_function", target=load)
    ]
    if not _loads_precede_effects(device_ir):
        return False
    host_function = device_ir.host_function
    assert host_function is not None
    # The packet proof reads the loaded tensors' provenance from the host
    # function, which codegen has current and the seed hooks do not: a view
    # made in the kernel's host code is looked up there.
    with host_function:
        return all(
            graph_id in packet_graphs and _loads_packets(env, device_ir, node, row, vec)
            for graph_id, node in loads
        )


def masked_row_packet_seed_configs(
    env: CompileEnvironment, device_ir: DeviceIR, configs: Sequence[Config]
) -> list[Config]:
    """The wide-row seed among ``configs`` with ``PACKET_BYTES`` packets and
    one tile across the row, under ``cute_guarded_lanes`` and
    ``cute_uniform_lane_compares`` (and ``cute_proven_bounds`` where the
    kernel is offered it, as the other pointwise seeds set it).

    No seed unless ``CutePointwiseVecHeuristic`` planted its wide-row seed,
    the row's tile fits that seed's loads per lane thread and the largest
    block the kernel gives the row, the stores that
    the two tiles index have the row contiguous
    (``packet_tile_storage_order``, which reads no other store) and the
    lowering takes every load as predicated packets along the row
    (``_loads_take_row_packets``); nor when the normalized seed is not that
    layout, or a store may land on an element that a load reads or another
    store writes, or the kernel holds another call kept for its effect
    (``cute_nest_storage.lanes_may_reorder``, which asks every store's
    tensor proven apart from the loaded tensors and the other stores'): a
    lane thread runs up to eight packets of the row as the lanes of one
    loop, whose stores the lowering does not always keep behind the loads
    of the later lanes (``split_lane_loads`` has bounds) or behind one
    another (``KNOWN_GAPS.md``,
    cute-lane-loop-runs-accesses-lane-by-lane).

    Some of the conditions are guards, which no kernel of the tests is
    stopped by alone: the two blocks and the two knobs being offered (the
    kernels that reach the other conditions have them), the wide-row seed
    being among ``configs`` (a pointwise heuristic that returned before it,
    as for several root grids) and the normalized layout (a search space
    that clamps the seed's tile or threads).
    """
    spec = env.config_spec
    candidates = [block.block_id for block in spec.block_sizes]
    if (
        not spec.pointwise_facts
        or len(candidates) != 2
        or not guarded_lanes_offered(spec)
        or "cute_uniform_lane_compares" not in spec._flat_fields()
    ):
        return []
    fact = spec.pointwise_facts[0]
    row = candidates[-1]
    pointwise = CutePointwiseVecHeuristic
    wide = pointwise._wide_row_packet_seeds(env, fact, candidates, row)
    # That seed's layout, as it read it, and this seed's packet.
    wide_layout = pointwise._packet_layout(
        env,
        fact,
        candidates,
        row,
        pointwise.WIDE_PACKET_BYTES,
        pointwise.WIDE_PACKET_LANES,
    )
    layout = pointwise._packet_layout(
        env, fact, candidates, row, PACKET_BYTES, pointwise.WIDE_PACKET_LANES
    )
    if not wide or wide[0] not in configs or wide_layout is None or layout is None:
        return []
    wide_vec, inner, lanes, fragments = wide_layout
    vec = layout[0]
    tile = next_power_of_2(inner)
    if (
        tile > lanes * wide_vec * pointwise.WIDE_PACKET_LOADS
        # A block the kernel caps below the row (``hl.register_block_size``):
        # normalization leaves a block above its largest as it is.
        or tile > fragments[row].high
        # No store of the tiles, stores that disagree, or the row not the
        # stores' stride-1 axis: a transposed store.
        or packet_tile_storage_order(spec, candidates, row) is None
        or not _loads_take_row_packets(env, device_ir, row, vec)
        # A lane thread's packets are lanes of one loop.
        or lanes_may_reorder(env, device_ir)
    ):
        return []
    values = deepcopy(wide[0].config)
    blocks = values["block_sizes"]
    widths = values["cute_vector_widths"]
    assert isinstance(blocks, list) and isinstance(widths, list)
    blocks[spec.block_sizes.block_id_to_index(row)] = tile
    widths[spec.cute_vector_widths.block_id_to_index(row)] = vec
    layout_values: dict[str, object] = {
        "block_sizes": blocks,
        "num_threads": values["num_threads"],
        "cute_vector_widths": widths,
        "cute_guarded_lanes": True,
        "cute_uniform_lane_compares": True,
    }
    values.update(layout_values)
    if spec.cute_proven_bounds_enabled:
        values["cute_proven_bounds"] = True
    seed = Config.from_dict(values)
    try:
        normalized = spec.normalized_config(seed).config
    except InvalidConfig:
        return []
    if any(normalized.get(key) != value for key, value in layout_values.items()):
        return []
    return [seed]
