"""One warp per row on scalar strided lanes: the seed of a row grid whose one
device loop folds its tile online, by a max and then by a sum of values
rescaled to that max, and stores the tile's elements as well (the online
softmax statistics of rows the kernel also writes out)."""

from __future__ import annotations

import itertools
from typing import TYPE_CHECKING
from typing import Any
from typing import NamedTuple

import torch

from .....exc import InvalidConfig
from .....language.memory_ops import load as language_load
from .....language.memory_ops import store as language_store
from .....runtime.config import Config
from ....autotuner_heuristics.registry import AutotunerHeuristic
from ...pdl_release import MAX_RESIDENT_CTAS_PER_SM
from ...reduction_lanes import WARP_THREADS
from .cute import CuteTileVecHeuristic
from .cute import _cute_static_block_extent
from .cute import _cute_tile_vector_axis
from .cute import _device_loop_reduction
from .cute import _reduced_sizes
from .cute import _seq_config_list
from .cute_lane_carry_rows import _PLAIN_LANGUAGE_MODULES
from .cute_nest_storage import block_dims
from .cute_nest_storage import host_tensor_accesses
from .cute_nest_storage import inputs
from .cute_nest_storage import proven_apart
from .cute_nest_storage import reduces
from .cute_tile_vec_unmasked import _ONLINE_FOLDS
from .cute_tile_vec_unmasked import _target_name

if TYPE_CHECKING:
    import sympy

    from .....autotuner.config_spec import ConfigSpec
    from ....autotuner_heuristics.registry import CompilerHeuristicSpecializationFact
    from ....compile_environment import CompileEnvironment
    from ....device_ir import DeviceIR

# The tile loads the measured loop has (a row and a bias).  A loop of more
# was not measured.
_MAX_TILE_LOADS = 2


class _StoredRows(NamedTuple):
    """A row grid whose device loop folds its tile online and stores it."""

    rows: int
    # One row per CTA on one warp of scalar strided lanes (``_warp_row_seed``).
    seed: Config


def _contiguous_along(node: torch.fx.Node, tile: sympy.Expr) -> bool:
    """Whether the load or store ``node`` indexes its tensor with the tile
    on exactly one dim, the tensor's stride-1 dim: the elements a warp's
    threads hold in one strided lane are then adjacent in memory."""
    tensor_node = node.args[0] if node.args else None
    tensor = (
        tensor_node.meta.get("val") if isinstance(tensor_node, torch.fx.Node) else None
    )
    subscripts = node.args[1] if len(node.args) > 1 else None
    if (
        not isinstance(tensor, torch.Tensor)
        or not isinstance(subscripts, (list, tuple))
        or len(subscripts) != tensor.ndim
    ):
        return False
    along = [
        dim
        for dim, subscript in enumerate(subscripts)
        if isinstance(subscript, torch.fx.Node)
        and isinstance(index := subscript.meta.get("val"), torch.SymInt)
        and index._sympy_() == tile
    ]
    if len(along) != 1:
        return False
    stride = tensor.stride(along[0])
    return isinstance(stride, int) and stride == 1


def _warp_row_seed(
    spec: ConfigSpec, row_block_id: int, tile_block_id: int
) -> Config | None:
    """One row per CTA on one warp, ``LANES`` scalar strided lanes per
    thread; ``None`` where the kernel's config space holds no such config:
    a block that starts above the seed's size (a row block of two rows or
    more, a tile of more than ``WARP_THREADS * LANES`` elements), a space
    that pins one of the seed's knobs to another value.  Normalization
    leaves a block above its cap as it is: ``_stored_online_rows`` tests the
    cap."""
    seed: dict[str, Any] = {
        "block_sizes": _seq_config_list(
            spec.block_sizes,
            {
                row_block_id: 1,
                tile_block_id: WARP_THREADS * CuteTileVecStoredHeuristic.LANES,
            },
        ),
        "num_threads": _seq_config_list(
            spec.num_threads, {tile_block_id: WARP_THREADS}
        ),
        "cute_vector_widths": _seq_config_list(
            spec.cute_vector_widths, {tile_block_id: 1}
        ),
        "cute_lane_layouts": _seq_config_list(
            spec.cute_lane_layouts, {tile_block_id: "strided"}
        ),
    }
    config = Config(**seed)
    try:
        normalized = spec.normalized_config(config).config
    except InvalidConfig:
        return None
    if any(normalized.get(key) != value for key, value in seed.items()):
        return None
    return config


def _stored_online_rows(
    env: CompileEnvironment, device_ir: DeviceIR
) -> _StoredRows | None:
    """The kernel as ``_StoredRows`` when it is a one-block row grid around a
    single device loop over a static extent that folds its tile online and
    stores it:

    * the kernel is a tile-vec row grid (``_cute_tile_vector_axis``) with no
      other loop or branch, no reduction along a full row
      (``reduction_block_ids``: the lane-carry and resident families) and no
      root the computed-fragment lowering can own
      (``cute_fragment_thread_root_ids``), which holds a tile in shared
      memory, not in lanes;
    * the loop spans more than one tile of the seed, a size its block may
      take;
    * the loop holds plain operations only and carries no value shaped by
      its tile;
    * it reduces its tile twice: by a max, then by a sum of values computed
      from that max (an online softmax step), the loop the seed was measured
      on;
    * it stores at least one value of the tile's shape.  Between the
      reductions that store is what keeps ``hoist_warp_reduce`` from
      hoisting them out of a vector lane loop: the hoisted form has no
      place for it, and in the loop left as it is the sum would read one
      lane's max, so the pass refuses the config where both reductions
      would hoist (and leaves the loop as it is where they would not).  So
      the family's other seeds, all of vector lanes, are refused there
      wherever their reductions would hoist.  Behind both reductions the
      store runs in a lane loop of its own behind the hoisted reductions
      where that loop computes the program
      (``hoist_warp_reduce._trailing_vloop_members``), and the family's
      vector seeds compile; none of them was timed against this seed.  (A
      store ahead of both
      reductions runs in the first one's fold loop where its tensor is
      proven apart from the tensors the loop reads: the reductions of a
      one-packet vector seed then hoist.  The loop takes the seed all the
      same, on the mechanism alone);
    * every load and store of the tile's shape addresses its tensor along
      the stride-1 dim (``_contiguous_along``), and there are at most
      ``_MAX_TILE_LOADS`` such loads;
    * every tensor the kernel loads is proven apart from every tensor the
      loop stores, by the storage rule the lowering applies
      (``cute_nest_storage.proven_apart``).  The scalar-lane split runs the
      passes of the reductions, which load, ahead of the pass that stores,
      and the lowering declines to move a store past a load it may alias
      (``_lane_split_reorders_aliasing_memory``): an output argument that is
      an input or overlaps one, a row stored and read back.  Two forms the
      lowering admits have no seed for it, neither measured: a tile stored
      back to the elements it was loaded from, and a store that may alias a
      tensor loaded only ahead of the loop;
    * the tensors of two stores of the loop are proven apart by the same
      rule.  The pass that stores runs every store of the loop lane by
      lane, an order the lowering does not check (``KNOWN_GAPS.md``,
      cute-lane-loop-runs-accesses-lane-by-lane): a thread's second store
      of one lane precedes its first store of the next, where the program
      finishes one store of a tile before it begins the next.  Two outputs
      that are views of one buffer 32 elements apart keep the first store's
      values where the program leaves the second's.  A tensor the loop
      stores twice has no seed either;
    * the kernel's config space holds the seed (``_warp_row_seed``).

    These are facts of the kernel and of its binding.  Whether the grid
    fills the device is not part of it (``stored_tile_warp_seeds``).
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
    block = WARP_THREADS * CuteTileVecStoredHeuristic.LANES
    if (
        nest[:2] != ((row_block_id,), tile_block_id)
        or len(loops) != 1
        or len(device_ir.graphs) != 2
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
        or folds[0] not in inputs(folds[1])
        or any(
            block_dims(value.meta.get("val"), tile, None)
            for node in nodes
            if node.op == "output"
            for value in node.all_input_nodes
        )
    ):
        return None
    loads = stores = 0
    for node in nodes:
        module = getattr(node.target, "__module__", "") or ""
        if node.op != "call_function" or not module.startswith("helion.language"):
            continue
        if module not in _PLAIN_LANGUAGE_MODULES:
            # ``hl.reduce``, a scan, a barrier, inline assembly.
            return None
        if module != "helion.language.memory_ops":
            continue
        if node.target is language_load:
            if not block_dims(node.meta.get("val"), tile, None):
                # An element per row, which no lane holds.
                continue
            loads += 1
        elif node.target is language_store:
            value = node.args[2] if len(node.args) > 2 else None
            if not isinstance(value, torch.fx.Node) or not block_dims(
                value.meta.get("val"), tile, None
            ):
                return None
            stores += 1
        else:
            # An atomic.
            return None
        if not _contiguous_along(node, tile):
            return None
    if not stores or not 1 <= loads <= _MAX_TILE_LOADS:
        return None
    accesses = host_tensor_accesses(device_ir)
    if accesses is None:
        return None
    stored = accesses.stored(loops[0].graph_id)
    apart = proven_apart(env, device_ir, accesses.tensors)
    if apart is None or not all(
        frozenset(pair) in apart
        for pair in (
            *itertools.product(accesses.loaded, stored),
            *itertools.combinations(stored, 2),
        )
    ):
        return None
    seed = _warp_row_seed(spec, row_block_id, tile_block_id)
    if seed is None:
        return None
    return _StoredRows(rows, seed)


def stored_tile_warp_seeds(
    env: CompileEnvironment, device_ir: DeviceIR
) -> list[Config]:
    """One warp per row on scalar strided lanes, ``LANES`` elements per
    thread and trip; none for another kernel.

    The tile-vec seeds give the tile vector lanes.  A vector lane loop runs
    the loop's whole body once per element of a packet and relies on
    ``hoist_warp_reduce`` to fold the packet per thread and reduce across
    the threads once.  That pass does not hoist the reductions of a loop
    whose lanes do more than feed them, and a store of the lane's element is
    such an effect.  Between the reductions the store has to run in every
    lane and the hoisted form has no place for it; in the loop left as it
    is, each of the eight lanes of a packet pays both cross-thread
    reductions and the online combine (an ``exp`` among it), loads its
    element alone and sums against its own lane's max.  The pass refuses
    the config where both reductions would hoist.  Behind the reductions,
    where the measured loop has it, the store runs in a lane loop of its
    own behind the hoisted reductions where that loop computes the program
    (``hoist_warp_reduce._trailing_vloop_members``): a form that compiles
    and was not timed against this seed.  (A loop whose reductions do not
    hoist for another reason
    keeps them, and the store, in every lane.  Ahead of both reductions the
    store runs in the first reduction's fold loop where its tensor is
    proven apart from every tensor the loop reads, and the reductions of a
    seed with one packet per thread hoist.)  Scalar lanes are lowered another
    way, as one pass over a thread's lanes per reduction and one for the
    store, with one cross-thread reduction per tile; the measured loop's
    loaded elements stay in registers from the first pass to the others (a
    mask loaded along the tile is loaded again by each pass); and strided,
    a lane of a warp's threads is 32 adjacent elements.

    On the kernel this was measured on (bf16 rows of 30522 columns, 32768
    of them, plus a bias row, stored as their sum; B200), as the time over
    that of a full search's config, read in one process: the best seed that
    compiled then, two rows per CTA on one warp with a 256-element tile of
    8-wide vector lanes that reduced once per lane (that config hoists its
    reductions now, a form that was not timed), 2.60; the
    same with scalar lanes 1.91; those
    strided 1.11; this seed, one row per CTA with the tile-vec family's own
    elements per thread (its wide tile over its threads,
    ``CuteTileVecHeuristic``), 1.01.  Half and twice the lanes read 1.06
    and 1.11, two warps on the tile at 16 and 32 lanes per thread 1.09 and
    1.07.  A search of ten configs chose configs at 2.51 without the seed
    and 1.03 with it, one of a hundred at 1.14 and 1.03.

    Only where the rows alone fill the device, as for the other one-warp
    row seeds: a row is one CTA of one warp and an SM holds
    ``MAX_RESIDENT_CTAS_PER_SM`` CTAs, so fewer rows than that per SM leave
    warp slots idle.  Fewer rows were not measured, nor were fp32 and
    float16 rows, which the seed takes on its mechanism alone.
    """
    plan = _stored_online_rows(env, device_ir)
    if plan is None or plan.rows < env.config_spec.num_sm * MAX_RESIDENT_CTAS_PER_SM:
        return []
    return [plan.seed]


class CuteTileVecStoredHeuristic(AutotunerHeuristic):
    """``stored_tile_warp_seeds``, appended after every other seed
    (``postprocess_seed_configs``) and ranked first for a search that times
    few configs (``autotuner_lead_seeds``).  Whether it fires depends on the
    SM count (``ConfigSpec.num_sm``), so every kernel it may seed
    (``_stored_online_rows``) keys its binding on it, one of too few rows
    included: the kernel binds again on a device with fewer SMs, where its
    rows may fill the CTA slots."""

    name = "cute_tile_vec_stored"
    backend = "cute"
    CACHE_SPECIALIZATION_FACTS = frozenset({"config_num_sm"})
    # Elements of the tile per thread and trip: the tile-vec family's wide
    # tile over its threads.
    LANES = CuteTileVecHeuristic.WIDE_BLOCK // CuteTileVecHeuristic.WIDE_THREADS

    @classmethod
    def register_facts(
        cls, env: CompileEnvironment, device_ir: DeviceIR
    ) -> frozenset[CompilerHeuristicSpecializationFact]:
        if _stored_online_rows(env, device_ir) is None:
            return frozenset()
        return cls.CACHE_SPECIALIZATION_FACTS

    @classmethod
    def is_eligible(cls, env: CompileEnvironment, device_ir: DeviceIR) -> bool:
        return bool(stored_tile_warp_seeds(env, device_ir))
