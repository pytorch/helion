"""The tile-vec family's wide tile on one warp, its tile mask removed: the
seed of a row grid whose one device loop folds its tile online, by a max and
then by a sum of values rescaled to that max (the online softmax and
cross-entropy statistics of a vocabulary)."""

from __future__ import annotations

from typing import TYPE_CHECKING
from typing import Any
from typing import NamedTuple

import torch

from .....exc import InvalidConfig
from .....language.memory_ops import load as language_load
from .....runtime.config import Config
from ....autotuner_heuristics.registry import AutotunerHeuristic
from ...flat_gather_lane import base_aligned_for_seed
from ...pdl_release import MAX_RESIDENT_CTAS_PER_SM
from ...reduction_lanes import WARP_THREADS
from ...reduction_lanes import fits_row_packets
from .cute import CuteTileVecHeuristic
from .cute import _cute_static_block_extent
from .cute import _cute_tile_vector_axis
from .cute import _device_loop_reduction
from .cute import _load_operands
from .cute import _reduced_sizes
from .cute import _row_starts_aligned
from .cute import _seq_config_list
from .cute_lane_carry_rows import _PLAIN_LANGUAGE_MODULES
from .cute_nest_storage import block_dims
from .cute_nest_storage import inputs
from .cute_nest_storage import reduces

if TYPE_CHECKING:
    import sympy

    from ....autotuner_heuristics.registry import CompilerHeuristicSpecializationFact
    from ....compile_environment import CompileEnvironment
    from ....device_ir import DeviceIR

# The reductions of an online fold's tile, in program order: the max, then
# the sum that reads it.
_ONLINE_FOLDS = ("amax", "sum")
# The rows this tile takes: 16-bit floats, eight to a 16-byte packet.  The
# measured rows are bf16.
_ROW_DTYPES = (torch.float16, torch.bfloat16)
_PACKET = 8


class _OnlineRows(NamedTuple):
    """A row grid whose device loop folds its tile online."""

    row_block_id: int
    tile_block_id: int
    rows: int
    extent: int
    # Each load of the loop along its tile: the tensor, and its dim the
    # tile indexes.
    loads: tuple[tuple[torch.Tensor, int], ...]


def _target_name(node: torch.fx.Node) -> str:
    return getattr(node.target, "__name__", "").split(".")[0]


def _max_read_under_select(
    nodes: list[torch.fx.Node], folds: list[torch.fx.Node], tile: sympy.Expr
) -> bool:
    """Whether the device loop over ``tile`` (its ``nodes``) combines the
    values of its tile with its max ``folds[0]`` only under a select: an
    operation that takes both a value along the tile (one shaped by it, as
    its elements and its index are, or computed from one) and a value
    computed from the max alone is a ``torch.where``, or a difference that
    nothing but a ``torch.where`` reads (``where(m == -inf, 0.0, x - m)``,
    the guarded step of Inductor's online softmax).

    The lowering fuses a max and a sum of exponentials of a plain difference
    with a value computed from the max, ``exp(x - frame)``, into one pass
    over the packets (``fold_lane_reductions``, the online pair): each lane
    exponentiates against a frame of its own max and is rescaled to the
    tile's frame afterwards.  The seed was measured where the two folds stay
    apart, and behind a select they do: the pair takes an exponential whose
    argument is the difference itself (``_exp_term``).  Each tile's sum is
    then the program's own, which the fused pair's is not always: a tile of
    ``-inf`` sums to 0 there where the program's ``exp(-inf - -inf)`` is a
    NaN, and a frame below a lane's max (``m + m`` for a negative ``m``)
    overflows a lane's sum that the program keeps finite (``KNOWN_GAPS.md``,
    cute-online-pair-sums-lanes-in-their-own-frames)."""
    lanes: set[torch.fx.Node] = set()
    frames: set[torch.fx.Node] = {folds[0]}
    for node in nodes:
        if node in folds or node.op != "call_function":
            continue
        arguments = node.all_input_nodes
        if block_dims(node.meta.get("val"), tile, None) or not lanes.isdisjoint(
            arguments
        ):
            lanes.add(node)
            if frames.isdisjoint(arguments) or _target_name(node) == "where":
                continue
            if _target_name(node) != "sub" or any(
                _target_name(user) != "where" for user in node.users
            ):
                return False
        elif not frames.isdisjoint(arguments):
            frames.add(node)
    return True


def _online_rows(env: CompileEnvironment, device_ir: DeviceIR) -> _OnlineRows | None:
    """The kernel as ``_OnlineRows`` when it is a one-block row grid around a
    single device loop from 0 over a static extent, along the contiguous dim
    of 16-bit float rows, and that loop folds its tile online:

    * the kernel has no other loop or branch, no reduction along a full row
      (``reduction_block_ids``: the lane-carry and resident families), and
      no root the computed-fragment lowering can own
      (``cute_fragment_thread_root_ids``: a reduction that keeps its dim),
      which holds a tile in shared memory, not in lanes;
    * the loop spans more than one wide tile, a size its block may take;
    * it holds plain operations only and stores nothing, and carries no
      value shaped by its tile, so every value of the tile ends in a
      reduction over it;
    * it reduces its tile twice: by a floating-point max, then by a sum of
      values computed from that max (an online softmax step), which meet
      the values along the tile only under a select
      (``_max_read_under_select``).
      That is the loop the seed was measured on, and one the lowering takes
      on one warp whichever way the seed removes the mask.  Of the other
      loops that reduce their tile it rejects some there, a min in every
      form of the seed and a loop that also stores its tile
      (``fold_lane_reductions``, which combines the reductions of a tile
      wider than its threads' packets across the lanes, or
      ``hoist_warp_reduce``), and renders others that were not measured:
      sums alone, a max beside a sum that does not read it, an integer max;
    * each load along the tile takes the tile's index on its tensor's
      contiguous dim and no ``extra_mask``.  A load under a mask of its own
      keeps it whatever removes the tile's, and a loop from an offset
      (``hl.tile(1, n)``) loads packets that far past the starts of the
      rows, which are what ``_aligned_packet`` tests: either would leave
      the masked tile on one warp.

    These are facts of the kernel and of its shapes.  Whether its rows start
    on a packet (``_aligned_packet``) and whether its grid fills the device
    (``unmasked_warp_tile_seeds``) are not part of it.
    """
    from ....device_ir import ForLoopGraphInfo

    spec = env.config_spec
    axis = _cute_tile_vector_axis(env, device_ir, require_lane_layout=True)
    nest = _device_loop_reduction(env, device_ir)
    if (
        axis is None
        or nest is None
        or spec.reduction_block_ids
        or spec.cute_fragment_thread_root_ids
    ):
        return None
    row_block_id, tile_block_id, _vec, extent = axis
    loops = [info for info in device_ir.graphs if isinstance(info, ForLoopGraphInfo)]
    rows = _cute_static_block_extent(env, row_block_id)
    block = CuteTileVecHeuristic.WIDE_BLOCK
    if (
        nest[:2] != ((row_block_id,), tile_block_id)
        or len(loops) != 1
        or len(device_ir.graphs) != 2
        or tile_block_id in device_ir.noncanonical_task_origin_block_ids
        or extent is None
        or extent <= block
        or spec.block_sizes.block_id_lookup(tile_block_id)._fragment(spec).high < block
        or rows is None
    ):
        return None
    tile = env.block_sizes[tile_block_id].symbol()
    nodes = list(loops[0].graph.nodes)
    folds = [node for node in nodes if reduces(node, tile, None)]
    if (
        tuple(_target_name(node) for node in folds) != _ONLINE_FOLDS
        or any(_reduced_sizes(node, tile) is None for node in folds)
        or not folds[0].meta["val"].dtype.is_floating_point
        or folds[0] not in inputs(folds[1])
        or not _max_read_under_select(nodes, folds, tile)
        or any(
            block_dims(value.meta.get("val"), tile, None)
            for node in nodes
            if node.op == "output"
            for value in node.all_input_nodes
        )
    ):
        return None
    loads: list[tuple[torch.Tensor, int]] = []
    for node in nodes:
        module = getattr(node.target, "__module__", "") or ""
        if node.op != "call_function" or not module.startswith("helion.language"):
            continue
        if module not in _PLAIN_LANGUAGE_MODULES or (
            module == "helion.language.memory_ops" and node.target is not language_load
        ):
            # A store, an atomic, ``hl.reduce``, a scan, a barrier.
            return None
        if node.target is not language_load or not block_dims(
            node.meta.get("val"), tile, None
        ):
            continue
        tensor, subscripts = _load_operands(node)
        extra_mask = (
            node.args[2] if len(node.args) >= 3 else node.kwargs.get("extra_mask")
        )
        if (
            tensor is None
            or extra_mask is not None
            or tensor.dtype not in _ROW_DTYPES
            or not isinstance(subscripts, (list, tuple))
            or len(subscripts) != tensor.ndim
        ):
            return None
        along = [
            dim
            for dim, subscript in enumerate(subscripts)
            if isinstance(subscript, torch.fx.Node)
            and isinstance(index := subscript.meta.get("val"), torch.SymInt)
            and index._sympy_() == tile
        ]
        if len(along) != 1:
            return None
        stride = tensor.stride(along[0])
        if not isinstance(stride, int) or stride != 1:
            return None
        loads.append((tensor, along[0]))
    if not loads:
        return None
    return _OnlineRows(row_block_id, tile_block_id, rows, extent, tuple(loads))


def _aligned_packet(env: CompileEnvironment, plan: _OnlineRows) -> int:
    """Elements of the widest packet, twice ``_PACKET`` or ``_PACKET``, on
    which every row the loop of ``plan`` loads starts, by its tensor's base
    (``base_aligned_for_seed``) and its strides from row to row
    (``_row_starts_aligned``), so that a lane load whose mask is removed is
    one packet; 0 where some row starts on neither.  A fact of the example
    input, and for strides that are not static one proven only once the
    binding's facts are registered (``specialized_multiple``)."""
    aligned = 2 * _PACKET
    for tensor, dim in plan.loads:
        while aligned >= _PACKET and not (
            _row_starts_aligned(env, tensor, dim, 0, aligned)
            and base_aligned_for_seed(env, tensor, aligned * tensor.dtype.itemsize)
        ):
            aligned //= 2
    return aligned if aligned >= _PACKET else 0


def unmasked_warp_tile_seeds(
    env: CompileEnvironment, device_ir: DeviceIR
) -> list[Config]:
    """One warp per row on the tile-vec family's wide tile, with the tile
    mask removed by arithmetic on the loop's extent; none for another kernel.

    The wide tile-vec seed (``CuteTileVecHeuristic.WIDE_BLOCK`` elements over
    two warps) does not divide a vocabulary, so every lane load of every tile
    is masked against the row's end: scalar loads, or packets with a compare
    and a select per element.  What removes the mask depends on the extent:

    * the tile divides it: nothing is masked;
    * else a packet divides it: one compare per packet
      (``cute_uniform_lane_compares``);
    * else the partial last tile is split off (``cute_tail_peel``), which the
      lowering does only where the tile's reductions stay in one warp's
      shuffles.  That is why the two-warp seed never gets it.

    One warp walks the tile either way, eight 16-byte packets per thread per
    trip, and reduces a max natively where the kernel has one
    (``cute_warp_fp32_redux``).  The lanes are 32-byte packets where the
    target loads them, they divide the extent and the rows stay aligned to
    them.  The knob and the single warp gain nothing alone, and a search
    moves one of them at a time: on ten online-softmax and cross-entropy
    kernels of bf16 rows (8192 to 16384 rows of 50005 to 262144 columns,
    B200) a search of ten configs chose configs 1.26x as slow as a full
    search's without this seed and 1.00x with it.

    Only where the rows alone fill the device: a row is one CTA of one warp,
    and an SM holds ``MAX_RESIDENT_CTAS_PER_SM`` CTAs, so a grid of fewer
    rows than that per SM leaves warp slots idle that a wider CTA per row
    would use (at 16 and 64 rows of a row sum, one warp per row ran 1.45x
    and 1.58x behind the best seed).  Only on a loop that folds its tile
    online (``_online_rows``), and only where its rows start on a packet
    (``_aligned_packet``).  Within that, the seed rests on its mechanism
    where nothing was measured: float16 rows, rows of a few tiles (any
    extent past one tile is seeded; the shortest measured row spans 25),
    and a guarded sum other than the measured one, of
    ``exp(where(m == -inf, 0.0, x - m))`` for the tile's max ``m``.
    """
    spec = env.config_spec
    plan = _online_rows(env, device_ir)
    block = CuteTileVecHeuristic.WIDE_BLOCK
    if plan is None or plan.rows < spec.num_sm * MAX_RESIDENT_CTAS_PER_SM:
        return []
    host_function = device_ir.host_function
    assert host_function is not None
    # The base's alignment reads the loaded tensors' provenance from the
    # host function, which codegen has current and the seed hooks do not: a
    # view made in the kernel's host code is looked up there.
    with host_function:
        aligned = _aligned_packet(env, plan)
    if not aligned:
        return []
    vec = _PACKET
    if (
        aligned > vec
        and plan.extent % aligned == 0
        # 32-byte packets of 16-bit floats, where the target loads them.
        and fits_row_packets(2, aligned, spec.target_device_capability)
    ):
        vec = aligned
    seed: dict[str, Any] = {
        "block_sizes": _seq_config_list(
            spec.block_sizes, {plan.row_block_id: 1, plan.tile_block_id: block}
        ),
        "num_threads": _seq_config_list(
            spec.num_threads, {plan.tile_block_id: WARP_THREADS}
        ),
        "cute_vector_widths": _seq_config_list(
            spec.cute_vector_widths, {plan.tile_block_id: vec}
        ),
        "cute_lane_layouts": _seq_config_list(
            spec.cute_lane_layouts, {plan.tile_block_id: "strided"}
        ),
    }
    fields = spec._flat_fields()
    if plan.extent % block:
        if plan.extent % vec == 0:
            unmask = "cute_uniform_lane_compares"
        elif plan.tile_block_id in spec.cute_tail_peel_blocks:
            unmask = "cute_tail_peel"
        else:
            return []
        if unmask not in fields:
            return []
        seed[unmask] = True
    if spec.cute_native_redux_sites and "cute_warp_fp32_redux" in fields:
        seed["cute_warp_fp32_redux"] = True
    config = Config(**seed)
    # A space that pins one of these knobs has no such config.
    try:
        normalized = spec.normalized_config(config).config
    except InvalidConfig:
        return []
    if any(normalized.get(key) != value for key, value in seed.items()):
        return []
    return [config]


class CuteTileVecUnmaskedHeuristic(AutotunerHeuristic):
    """``unmasked_warp_tile_seeds``, appended after every other seed
    (``postprocess_seed_configs``) and ranked first for a search that times
    few configs (``autotuner_lead_seeds``).  Whether it fires depends on the
    SM count (``ConfigSpec.num_sm``), so every kernel of the structure it
    seeds (``_online_rows``) keys its binding on it, one of too few rows
    included: the kernel binds again on a device with fewer SMs, where its
    rows may fill the CTA slots.  The rows' alignment is left out of that
    test: it is read from the binding's own facts, which are not registered
    yet when ``register_facts`` runs, so a kernel of dynamic shapes would
    pass it for its seeds only."""

    name = "cute_tile_vec_unmasked"
    backend = "cute"
    CACHE_SPECIALIZATION_FACTS = frozenset({"config_num_sm"})

    @classmethod
    def register_facts(
        cls, env: CompileEnvironment, device_ir: DeviceIR
    ) -> frozenset[CompilerHeuristicSpecializationFact]:
        if _online_rows(env, device_ir) is None:
            return frozenset()
        return cls.CACHE_SPECIALIZATION_FACTS

    @classmethod
    def is_eligible(cls, env: CompileEnvironment, device_ir: DeviceIR) -> bool:
        return bool(unmasked_warp_tile_seeds(env, device_ir))
