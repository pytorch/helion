from __future__ import annotations

import functools
import itertools
import math
from typing import TYPE_CHECKING
from typing import NamedTuple
from typing import cast

import numpy as np

from ....._utils import next_power_of_2
from ....._utils import prev_power_of_2
from .....autotuner.config_spec import _CUTE_LANE_UNROLL_CHOICES
from .....autotuner.config_spec import GRID_PROGRAMS_PER_COMPUTE_UNIT
from .....language import memory_ops as lang_mem_ops
from .....runtime.config import Config
from ....autotuner_heuristics.registry import AutotunerHeuristic
from ....runtime_tensor_guards import tensor_pairs_with_proven_disjoint_storage
from ...emitters.lane_packets import _CUTE_VECTOR_DTYPES
from ...emitters.lane_packets import _CUTE_VECTOR_MAX_BYTES
from ...emitters.lane_packets import _CUTE_VECTOR_UNROLL_CARRIER
from ...emitters.lane_packets import _CUTE_VECTOR_UNROLL_DTYPES
from ...flat_gather_lane import _packet_layout_aligned
from ...flat_gather_lane import base_aligned_for_seed
from ...jam_grid_lanes import MAX_PRIVATE_CACHE_ELEMENTS
from ...lane_memory_order import stores_keep_apart_in_every_call
from ...staged_stores import PACKET_BYTES
from ...staged_stores import grid_admitted
from ...staged_stores import span_layout
from ...target_facts import static_smem_budget
from ...target_facts import widest_packet_bytes
from ...thread_budget import MAX_THREAD_BLOCK_DIMS
from ...transposed_stores import BatchedLayoutStore
from ...transposed_stores import GatheredTransposedStore
from ...transposed_stores import PermutedInnerStore
from ...transposed_stores import RolledTransposedStore
from ...transposed_stores import TransposedStore
from ...transposed_stores import batched_layout_stores
from ...transposed_stores import flat_row_store
from ...transposed_stores import gathered_transposed_stores
from ...transposed_stores import moves_values
from ...transposed_stores import permuted_inner_stores
from ...transposed_stores import rank2_staged_load_stores
from ...transposed_stores import rolled_transposed_stores
from ...transposed_stores import root_tile_begins_at_multiple
from ...transposed_stores import transposed_accesses
from ...transposed_stores import transposed_stores
from ..search_surface import _reads_packets
from ..search_surface import explicit_reduction_chunk
from ..search_surface import guarded_lanes_offered
from ..search_surface import predicated_element_loads_offered
from .cute import _cached_sweep_values
from .cute import _device_num_sm
from .cute import _seq_config_list
from .cute_nest_storage import addresses_are_traced
from .cute_nest_storage import host_tensor_accesses
from .cute_nest_storage import lanes_may_reorder

if TYPE_CHECKING:
    from collections.abc import Container
    from collections.abc import Mapping

    import torch

    from .....autotuner.config_spec import ConfigSpec
    from ....autotuner_heuristics.registry import CompilerHeuristicSpecializationFact
    from ....compile_environment import CompileEnvironment
    from ....device_ir import DeviceIR


class _StagedLayout(NamedTuple):
    """The tile of ``CuteTransposedStoreSeedsHeuristic._staged_layout``: a
    store of the layout change, the elements of a load packet, every tile's
    block and threads, the tiles with threads in thread-axis order (the
    load's tile first, the store's last), and the tiles whose block lies
    under the search's occupancy floor."""

    store: BatchedLayoutStore
    packet: int
    sizes: dict[int, int]
    threads: dict[int, int]
    lead: tuple[int, ...]
    floored: tuple[int, ...]


class CuteTransposedStoreSeedsHeuristic(AutotunerHeuristic):
    """Seed the layouts that coalesce both sides of a transposed tile store.

    Without them the layout that coalesces the load scatters the transposed
    store, and the search settles on a compromise (``pad_vocab_and_transpose``
    of better-benchmark's ``sum_6119d597d188``: threads along the rows, so
    each warp load reads 16 rows).  The seeds run thread axis 0 along the
    store's other dim, which the loads and the untransposed stores have
    contiguous (``SEED_LANE_THREADS`` threads), give every thread vectors of
    the store's contiguous dim (``SEED_PACKET_BYTES``, a whole sector of the
    transposed rows, ``SEED_ROW_THREADS`` threads along it; a 1-byte dtype
    gets the widest vector width, 16 elements, half a sector) and issue every
    lane's loads first (``cute_lane_unroll``, ``cute/unroll_lane_loads.py``):
    small CTAs that each keep many loads in flight, each warp store writing
    whole sectors of 32 rows.  ``SEED_SHAPES`` lists the tiles, as columns
    of the other dim and bytes of the contiguous one: the first holds 64
    loads per thread, the second the same loads over twice the rows.  Only a
    rank-2 store qualifies for these (``transposed_stores``).

    Those shapes pay where the store takes its packets.  Where a load the
    store transposes takes packets (``transposed_accesses``;
    ``_load_packet_seed`` says when), one more seed, ``LOAD_PACKET_SHAPE``,
    lays the threads out the other way: two threads along the load's
    contiguous dim on thread axis 0, each with four 32-byte packets of it,
    the two threads' packets side by side (strided lanes), and 32 threads
    along the store's contiguous dim, one element each, 16 of them to a
    warp.  Every store instruction of a warp then writes whole 32-byte
    sectors: the transposed store's scalars 16 consecutive two-byte elements
    for each of the two threads, and an untransposed store of the tile,
    which takes the load's lanes as packets (16 bytes of bf16 beside an
    fp32 load), two packets side by side.  The case is the tied LM-head
    weight of better-benchmark's ``pointwise_52fe1925ccda``, fp32
    ``[50265, 1024]`` cast to bf16 and stored as is and transposed: no
    packet divides the 50265 elements of a transposed row, so the shapes
    above render scalar loads and stores there, and a search that starts
    from them settles on the rows on thread axis 0, a third slower than
    this seed.  The thread layout carries it.  One packet thread (the
    untransposed packets no longer pair up), blocked lanes (they are not
    side by side) and four or more packet threads (fewer than 16 rows left
    to a warp) each cost a quarter or more; the packets per thread, the
    rows per CTA, the lane unroll, a CTAs-per-SM minimum and the store
    policy move it by about a percent.  The seed names no load policy: the
    weight is larger than L2, which no policy keeps resident, and the
    choice is left to the search.

    Which seed leads follows the side that takes packets.  Where the
    transposed rows take none, this seed was the fastest of the kernel's
    seeds by a wide margin on the kernels timed; where they do, the shapes
    above stayed a few percent ahead, and this seed is one more candidate.

    This seed and the batched ones below are planted where a proof says
    their packets are packets (``_packet``), and a config renders such a
    layout only in a kernel whose CTA is the seed's tiles' alone.  They
    share one admission by the kernel's structure (``_layout_holds``): a
    pointwise kernel, the seed's tiles the only blocks with threads, no
    store into a tensor the kernel loads.  Their accesses are read from the
    graphs in which the lowering takes packets (``transposed_accesses``): a
    root loop's, and a branch's that codegen folds away, not a branch on a
    tensor's value or a nested loop.

    A thread with packets of the load's tile may load other tensors one value
    at a time beside them: ``b`` in ``a[z, y, x] + b[z, y, x]``.  Then all of
    these loads go ahead of its first store, too (``_loads_first``).

    A batched layout change (``batched_layout_stores``: a store of rank 3 or
    more whose contiguous tile is not the one a load of the same tiles has
    contiguous, NCHW to channels-last and back) gets seeds of its own, not
    the rank-2 shape: with many column lanes per thread and
    ``cute_lane_unroll`` the copy of better-benchmark's
    ``pointwise_06377502b8f5`` spills its lanes to the stack.  Every thread
    takes ONE packet of one side's contiguous tile and one element of the
    other side's, and the threads run along the store's contiguous tile
    first, then along the load's:

    * ``BATCHED_STORE_SHAPES``, packets of the store's tile: 32 bytes, or 16
      bytes beside the packets of the threads next to it, so a warp stores
      whole sectors in runs of 64 bytes and each of its loads reads 16, 32 or
      8 consecutive elements of two or four rows;
    * ``BATCHED_LOAD_SHAPES``, packets of the load's tile, for the stores
      that take none (the 289-element rows a channels-last activation is
      stored into as ``[N, C, 17 * 17]``): a warp of threads along the
      store's tile stores 32 consecutive elements with each of its scalar
      stores.

    Both are planted where the lowering will prove them (``_batched_seed``)
    in a kernel that renders their layout (``_layout_holds``).
    The batch tiles take their smallest block with a thread per element,
    lanes are blocked and the store policy is the default one: on that copy
    and on larger and smaller ones ``cute_store_policy="streaming"`` slows
    the packet stores down.  The other compiler seeds vectorize the
    innermost tile whichever side has it contiguous, and are slower there
    than the default config.

    All of those keep the stores direct, so their threads run along the
    store's tile first and a warp's load instruction reads one packet from
    each of 32 rows: 32 requests to L2 for a quarter of a 128-byte line
    each, where the padded keys of better-benchmark's
    ``pointwise_2db21af13668`` (bf16 ``[512, 16, 32, 49]``, contiguous
    along 32, stored contiguous along 49 + 7) spend their time (three times
    the read requests of the kernel TorchInductor generates, and 13 us
    against its 10).  Where the block can stage the stores
    (``cute_staged_store``, a kernel with ``cute_staged_batched_store_sites``)
    ``_staged_seed`` lays the threads out for the loads
    instead: 16-byte packets of the load's tile on thread axis 0, behind
    them the tile whose stride in the loaded tensor is one row of packets
    (``STAGED_LINE_BYTES`` of consecutive bytes per row of threads, a whole
    cache line), then the store's tile, whole, with ``STAGED_LANES`` of its
    elements per thread, one packet each under the sunk V-loop
    (``cute_vloop_sink``), and one element of every other tile per block.
    Two lanes per thread measured a tenth slower and seven spill registers;
    32-byte packets take 39 registers with four lanes; four rows of packet
    threads per warp leave two of them on one shared-memory bank whatever
    the staged image's gaps.  The seed is the layout of TorchInductor's
    kernel for that copy less its ``ldmatrix``, and reads the same 0.3
    million L2 requests.  It is planted for a pure layout change, one load
    and its stores (a copy as fp32 beside one as bf16, say) with nothing
    computed between them, where the packet proof holds for the load and the
    staged store's own layout premises for the block (``_staged_layout``).

    The last seeds are the tiles whose loads go through a shared-memory image
    (``cute_staged_load``, ``_staged_tile_seeds``).  They serve rows of every
    kind, also those that take no packet and have none of the seeds above, in a
    kernel whose wrapper places none of its tensors (``addresses_are_traced``).
    Some layout changes get one more, and register transposes that need the same,
    behind the seeds of every other family (``CompilerSeeds.later_seeds``) but those
    of plain tiles (``CuteTilePacketsHeuristic``) and of repeated rows
    (``CuteRepeatedRowsHeuristic``).

    A looped row reduction that stores its rows transposed
    (``rolled_transposed_stores``: ``out_t[:, tile_r]`` beside ``x[tile_r,
    :]``) has no second tile to thread: the rows are the kernel's one tile
    and the reduction's loop walks the other dim.  With a row per CTA, or
    with the rows as a lane loop around the loop, the transposed store
    writes one element per column, each in a sector of its own
    (better-benchmark's ``sum_fd21659bddfb``, GPTNeo's cross-entropy
    backward: 1430 of its 1705 us).  ``ROLLED_SHAPE``'s seed
    (``_rolled_seeds``) gives every thread one 16-byte packet of the
    store's contiguous dim as lanes and turns on ``cute_grid_lane_jam``,
    which interleaves the lanes into the loop and stores each column's rows
    as a packet, with the CTA's threads along the reduced dim, one element
    each: 620 us there.  The packet is the unit, not the sector: at the
    seed's other settings 16 rows per thread were no faster (642 us) and
    depend on the proven-bounds twin (2356 us without it: 16 lanes with
    their bounds predicates), four rows cost 15%, and between 256 and 1024
    threads the time moves by 6%.  The search goes on from the seed (there
    to 16 rows with two elements per thread and trip, 476 us).  The seed
    is planted by the kernel's structure (``_rolled_stores``) at every
    static shape, so that the knob it opens is searchable at each of them:
    where no packet divides the rows it asks for fewer lanes, down to one.

    Where that search ends is its draw: the form it found there is two
    moves from the seed, and each move alone is slower.  On a GB300 three
    cold searches of that kernel ended on 1024 threads of one element (438
    us), on 128 threads of four (372 us) and on 512 threads of two (354 us;
    the kernel's hand-written oracle takes 362 us).  ``ROLLED_PACKET_SHAPE``'s
    seed (``_rolled_packet_seed``) plants the last one beside the first
    seed, where the jam stores two packets of rows: two packets a thread as
    lanes, two elements of the row a thread and trip (a 4-byte packet of a
    16-bit row, which a warp loads and stores as two whole cache lines) on
    half the threads, strided, and two trips of them a chunk.  The trips
    are part of the form: with one trip a chunk the loop issues the next
    chunk's packets ahead (``pipeline_inner_loads``), which keeps the
    bounds predicates of the row's partial last chunk in every chunk (620
    us for 355 at the seed's other settings).  At the seed's settings 16
    rows of four elements on 128 threads read 382 us, of two on 256 threads
    426 us, of two on 1024 threads 1656 us, and eight rows of two on 512
    threads 528 us.
    """

    name = "cute_transposed_store_seeds"
    backend = "cute"
    priority = 98

    SEED_LANE_THREADS = 64
    SEED_ROW_THREADS = 2
    SEED_PACKET_BYTES = 32
    SEED_SHAPES = ((256, 64), (128, 128))
    # A transposed store whose load takes the packets: threads along the
    # load's contiguous tile, bytes of a packet, packets per thread, threads
    # along the store's contiguous tile (one element each).
    LOAD_PACKET_SHAPE = (2, 32, 4, 32)
    # A batched layout change, with the packets on the store's contiguous
    # tile and on the load's: threads along the packet tile, bytes of the
    # packet each of them takes, threads along the other tile (one element
    # each).  Two threads of 32-byte stores and four of 16-byte ones both
    # store 64 contiguous bytes per warp row; 32 threads of scalar stores do
    # too.
    BATCHED_STORE_SHAPES = ((2, 32, 16), (2, 32, 32), (4, 16, 8))
    BATCHED_LOAD_SHAPES = ((1, 32, 32), (2, 32, 32), (2, 16, 32))
    # The most threads of the CTA of a seed planted on a packet proof: a
    # batched seed's batch tiles get what its two lane tiles leave of it.
    SEED_CTA_THREADS = 512
    # A transposed store beside a looped row reduction: bytes of the store's
    # contiguous dim each thread takes as jammed lanes (one of the jam's
    # packets) and threads along the reduced dim (one element each).
    ROLLED_SHAPE = (_CUTE_VECTOR_MAX_BYTES, 1024)
    # The same store with the rows' own packets: packets of the store's
    # contiguous dim each thread takes as jammed lanes, elements of the
    # reduced dim a thread takes per trip, threads along the reduced dim and
    # trips of them a chunk of the loop.
    ROLLED_PACKET_SHAPE = (2, 2, 512, 2)
    # A batched layout change with staged stores: the bytes a row of packet
    # threads reads side by side (a cache line), and the elements of the
    # store's tile a thread takes, a packet of the load's tile for each.
    STAGED_LINE_BYTES = 128
    STAGED_LANES = 4

    @classmethod
    def register_facts(
        cls, env: CompileEnvironment, device_ir: DeviceIR
    ) -> frozenset[CompilerHeuristicSpecializationFact]:
        # Every round of seeding starts from the floors the first one saw.
        # ``compiler_seed_configs`` may run again on a bound kernel, after
        # ``lower_staged_floors`` has lowered occupancy floors for the
        # staged seed: put those back (and no floor another surface
        # lowered), so that the heuristics size their seeds the same way in
        # every round.
        spec = env.config_spec
        for block_id in spec.cute_staged_lowered_floors:
            item = spec.block_sizes.block_id_lookup(block_id)
            floor = item.occupancy_floor
            if floor is not None and item.autotuner_min == floor[0]:
                item.autotuner_min = floor[1]
        spec.cute_staged_lowered_floors = ()
        if not env.settings.disable_autotuner_heuristics and any(
            store.batch
            and isinstance(extent := env.block_sizes[store.contiguous].size, int)
            and extent >= 16
            for store in cls._gathered_stores(env, device_ir)
        ):
            # The extra seeds of 4 or 8 batches a CTA (``_gathered_staged_store_seeds``)
            # need two waves of CTAs on the SMs.
            return frozenset({"device_num_sm"})
        return frozenset()

    @classmethod
    def lower_staged_floors(
        cls, env: CompileEnvironment, device_ir: DeviceIR, configs: list[Config]
    ) -> None:
        """Lower the occupancy floors the planted staged seed lies under,
        once every seed of the kernel is sized.

        The staged seed gives a batch tile one element per block (one image
        per CTA), below the occupancy floor a large grid gets
        (``ConfigSpec.raise_grid_block_minimums``, which never exceeds the
        default block size, so the default stays put).  The floor keeps a
        grid's programs within a budget, which the seed's grid is within
        (``_staged_layout``): the search gets the tiles under it, so that
        it can time the seed and its neighbours.  The heuristics size their
        seeds from the search floor they see (``cute_pointwise_vec`` a batch
        tile's block), so the floor comes down only here, the last step of
        ``postprocess_seed_configs``: every other seed is the one planted
        without the staged seed, in a later round of seeding too
        (``register_facts`` first puts back the floors recorded here).
        Nothing is lowered where the seed is not among ``configs`` (the
        heuristic planted nothing)."""
        layout = cls._staged_layout(env, device_ir)
        if layout is None or cls._staged_seed(env, layout) not in configs:
            return
        spec = env.config_spec
        for block_id in layout.floored:
            spec.block_sizes.block_id_lookup(block_id).drop_occupancy_floor()
        spec.cute_staged_lowered_floors = layout.floored

    @classmethod
    def is_eligible(cls, env: CompileEnvironment, device_ir: DeviceIR) -> bool:
        return bool(
            cls._stores(env, device_ir)
            or cls._batched_stores(env, device_ir)
            or cls._rolled_stores(env, device_ir)
            or cls._gathered_stores(env, device_ir)
            or cls._permuted_inner_stores(env, device_ir)
        )

    @classmethod
    def get_seed_config(
        cls, env: CompileEnvironment, device_ir: DeviceIR
    ) -> Config | None:
        seeds = cls.get_seed_configs(env, device_ir)
        return seeds[0] if seeds else None

    @classmethod
    def get_seed_configs(
        cls, env: CompileEnvironment, device_ir: DeviceIR
    ) -> list[Config]:
        seeds: list[Config] = []
        later: list[Config] = []
        env.config_spec.cute_loads_first_seeds = []
        layout_stores: list[BatchedLayoutStore] = []
        stores = cls._stores(env, device_ir)
        host_function = device_ir.host_function
        if stores:
            for columns, row_bytes in cls.SEED_SHAPES:
                seed = cls._seed(env, stores[0], columns, row_bytes)
                if seed not in seeds:
                    seeds.append(seed)
            assert host_function is not None
            # The packet proof reads the loaded and stored tensors'
            # provenance from the host function, which codegen has current
            # and the seed hooks do not.
            with host_function:
                seed = cls._load_packet_seed(env, device_ir, stores[0])
                if seed is not None and seed not in seeds:
                    seeds.append(seed)
                for r2 in rank2_staged_load_stores(env, device_ir):
                    if not cls._layout_holds(
                        env.config_spec, {r2.other, r2.contiguous}
                    ):
                        continue
                    layout_stores.append(r2)
                    for rseed in cls._rank2_staged_load_seeds(env, device_ir, r2):
                        if rseed not in seeds:
                            seeds.append(rseed)
        batched_stores = cls._batched_stores(env, device_ir)
        if batched_stores:
            assert host_function is not None
            # As above, for the stored and loaded tensors.
            with host_function:
                for batched in batched_stores:
                    for stored, shapes in (
                        (True, cls.BATCHED_STORE_SHAPES),
                        (False, cls.BATCHED_LOAD_SHAPES),
                    ):
                        for shape in shapes:
                            seed = cls._batched_seed(
                                env, device_ir, batched, stored, *shape
                            )
                            if seed is not None and seed not in seeds:
                                seeds.append(seed)
                    seed = cls._staged_load_seed(env, device_ir, batched)
                    if seed is not None and seed not in seeds:
                        seeds.append(seed)
                    seed = cls._staged_load_packet_seed(env, device_ir, batched)
                    if seed is not None and seed not in seeds:
                        seeds.append(seed)
                    for seed in cls._batched_staged_store_seeds(
                        env, device_ir, batched
                    ):
                        if seed not in seeds:
                            seeds.append(seed)
                    for seed in cls._register_transpose_seeds(env, device_ir, batched):
                        if seed not in seeds:
                            seeds.append(seed)
        rolled_stores = cls._rolled_stores(env, device_ir)
        if rolled_stores:
            assert host_function is not None
            # As above, for the stored tensor.
            with host_function:
                seeds.extend(
                    seed
                    for seed in cls._rolled_seeds(env, device_ir, rolled_stores[0])
                    if seed not in seeds
                )
        layout = cls._staged_layout(env, device_ir)
        if layout is not None:
            seed = cls._staged_seed(env, layout)
            if seed not in seeds:
                seeds.append(seed)
                # (An AOT bundle stages several outputs only if the kernel allocates
                # them: ``stores_keep_apart_in_every_call``.)
                if len(batched_stores) > 1:
                    env.config_spec.seeds_rest_on_addresses = True
        gathered_stores = cls._gathered_stores(env, device_ir)
        if gathered_stores:
            assert host_function is not None
            with host_function:
                for gathered in gathered_stores:
                    for seed in cls._gathered_staged_store_seeds(
                        env, device_ir, gathered
                    ):
                        if seed not in seeds:
                            seeds.append(seed)
        permuted_stores = cls._permuted_inner_stores(env, device_ir)
        if permuted_stores:
            assert host_function is not None
            with host_function:
                for perm in permuted_stores:
                    for seed in cls._permuted_inner_seeds(env, device_ir, perm):
                        if seed not in seeds:
                            seeds.append(seed)
        layout_stores.extend(batched_stores)
        if layout_stores:
            assert host_function is not None
            with host_function:
                # (The images are filled, and flushed, in packets from the start of the
                # tensors on.)
                if not lanes_may_reorder(env, device_ir) and addresses_are_traced(
                    env, device_ir
                ):
                    for store in layout_stores:
                        tiles, more = cls._staged_tile_seeds(env, device_ir, store)
                        for seed in tiles:
                            if seed not in seeds:
                                seeds.append(seed)
                                env.config_spec.seeds_rest_on_addresses = True
                        if store.batch:
                            transposes = cls._register_transpose_seeds(
                                env, device_ir, store, traced=True
                            )
                            more = [*transposes, *more]
                        more = [seed for seed in more if seed not in seeds]
                        if more:
                            # A short search times a quarter of the seeds first, each
                            # the one that differs most from those before it.  With
                            # these in the list it could miss the first tile, often the
                            # fastest of the others: that one leads it, then these.
                            later.extend((*tiles[:1], *more))
        # (Once all is done: a heuristic that fails leaves nothing.)
        env.config_spec.seeds.later_seeds = later
        return seeds

    @staticmethod
    def _alike(
        env: CompileEnvironment,
        device_ir: DeviceIR,
        store: BatchedLayoutStore,
        kind: str,
        *,
        columns: bool = False,
    ) -> bool:
        """Whether every tensor the kernel loads (``kind="load"``), or every one it
        stores (``"store"``), lies as that of ``store``'s layout change does.

        In ``out[z, y, x] = a[z, y, x] + b[...]`` with ``a`` contiguous along ``y`` and
        ``out`` along ``x``, the loads are alike where ``b[z, y, x]`` is contiguous along
        ``y`` as well, or ``b[z]`` is one value for the whole tile, but not with a row
        ``b[x]``, nor (unless ``columns``) with a column ``b[z, y]``.  Where no index is
        ``x``, one that belongs to no tile counts as it: those of a join run along ``x``,
        ``2 * z`` does not.  Stores are alike where each is contiguous along ``x``, by its
        strides or at a flat index (``flat_row_store``)."""
        # The heuristics are imported while ``device_ir`` still is.
        from ....device_ir import MEMORY_OP_FACT_META

        for node in (node for info in device_ir.graphs for node in info.graph.nodes):
            for fact in node.meta.get(MEMORY_OP_FACT_META, ()):
                # (The load of a tile's index vector reads no tensor.)
                if fact.tensor_name is None or fact.kind != kind:
                    continue
                strides: dict[int | None, int] = dict(
                    zip(fact.subscript_block_ids, fact.subscript_strides, strict=True)
                )
                if kind == "store":
                    flat = flat_row_store(env, node)
                    in_rows = strides.get(store.contiguous) == 1
                    alike = flat[1] == store.contiguous if flat else in_rows
                else:
                    along_y = strides.get(store.other, 0)
                    # (With the transposes in registers that ``b[2 * z, y]`` gets from
                    # this, a search ends level with one without them.)
                    along_x = strides.get(store.contiguous, strides.get(None, 0))
                    if along_y == 1:
                        alike = along_x > 1 or (columns and along_x == 0)
                    else:
                        alike = along_y == along_x == 0
                if not alike:
                    return False
        return True

    # The tile of ``_staged_tile_seeds`` for rows of 8 or 16 values of 2 bytes.
    SHORT_ROW_TILE_BYTES = 4096

    @classmethod
    def _staged_tile_seeds(
        cls, env: CompileEnvironment, device_ir: DeviceIR, store: BatchedLayoutStore
    ) -> tuple[list[Config], list[Config]]:
        """The tiles of a layout change whose loads go through a shared-memory image
        (``cute_staged_load``), for rows of every kind: whole packets, cropped, or an
        odd number of values.

        For ``out[z, y, x] = a[z, y, x]`` with ``a`` contiguous along ``y``, a tile is
        one ``z`` and, with L values of ``a`` in a cache line,

            L y by 32 x, on two and on four warps,
            L/4 y by 64 x, on two warps.

        Each of a warp of x reads its line of ``a`` in the first, and each of two
        warps of x its sector in the second.  A shorter y or x is taken whole.  The
        values of a line follow from the item size: 64 y of bf16, 32 of fp32.

        Some layout changes get one more, returned apart, where all stores of the kernel
        are alike (``_alike``): beside a store that lies like the loads, a config that this
        module adds to these was the fastest start of 3 of 21 kernels only.

        Rows of ``out`` of 8 or 16 values of 2 bytes that take packets of 16 bytes leave
        such a tile 2 KB or less.  Where the loads are alike too, columns included, they
        get one on up to two warps: two lines of y, and as many z as fill
        ``SHORT_ROW_TILE_BYTES``.  Rows of 8 bf16: 2 z by 128 y by 8 x.  (With 4 or 8
        fp32 a row, that tile is no faster than the others.)  Of 3, 5, 7, ... z the last
        of those tiles would hold one beyond the tensor, and the mask for it keeps all
        loads out of shared memory.  There it is 1 z by 256 y by 8 x, where there are 256
        y and the first load along y takes packets of 4 bytes.  (A single z keeps 128 y,
        which was up to 1.14 times as fast.  Rows of 383 bf16, which load one by one, were
        up to 1.15 times as fast with 2 z by 128 y.  Loads of 4 bytes keep 4 z by 64 y:
        start configs without shared memory were as fast as either tile.)

        Rows that take packets of 8 bytes only, such as 100 bf16, get the tiles above
        with single values, and one more with these packets: a line of y by a line of
        x, on four warps, each of which stores two lines of ``out``.

        Where y takes packets of 4 bytes only, such as 74 bf16, the image is filled in
        those, and no transpose in registers (``_register_transpose_seeds``) stands
        beside the tiles.  Rows of whole cache lines get one more then, for 2-byte types:
        half a line of y by a line of x, on two warps that store 16 bytes a thread.  It
        leaves less of a short y empty: 74 y fill 58% of two tiles of 64, 77% of three
        of 32.

        Where y takes packets of 8 or 4 bytes at most, as 140 and 90 bf16, the tiles of a
        line of 2-byte types store 16 bytes a thread and not 32: the hardware turns the
        rows of four threads along x, not of two (``staged_loads._turned_reads``).  Rows
        of 16 bf16 keep 32 bytes, as they have no four threads in either way, and so do
        the rows beside a store that lies otherwise (``_alike``).

        A thread stores a packet of x where the rows of ``out`` take one, of 32 bytes
        or else of 16, and has one y or a few, as far apart as there are threads along
        y.  Otherwise it stores one value at a time and has neighbouring y, whose
        packets the pass then reads whole (``staged_loads._read_strip``).

        A thread with a few y stores a packet of x at once only where the tile of x is
        the innermost loop.  In ``out[z, x, y] = a[z, y, x]`` it is not, and the seed of
        such a tile names an order that ends with it: that made 128 of 128 seeds of 76
        such kernels faster on a GB300, 1.1x to 5.3x.  With one y a thread the packets
        are stored in any order and the written one stays: the other took up to 1.5x as
        long.  It stays beside a store that lies otherwise (``_alike``), too.

        Whether a tile stages, the pass decides on the generated body.  Where it
        refuses (a second load of ``a`` at another index), the tile loads directly.  Of a
        tile of several z beside a column ``b[z, y]`` it may stage the column alone, as
        it does for rows of 8 with 192 y.

        A thread runs its y one after another, so the kernel may not load what it
        stores (``lanes_may_reorder``): ``out[z, y, x] = a[z, y, x] + b[z, y, x]`` with
        ``b = buf[:, :-1]`` and ``out = buf[:, 1:]`` would add up what the y before
        has stored."""
        spec = env.config_spec
        x, y = store.contiguous, store.other
        rows, columns = env.block_sizes[y].size, env.block_sizes[x].size
        if (
            not spec.cute_transposed_load_sites
            or not isinstance(rows, int)
            or not isinstance(columns, int)
            or not base_aligned_for_seed(env, store.load_tensor, PACKET_BYTES)
        ):
            return [], []
        itemsize, offsets = store.tensor.dtype.itemsize, store.flat_row_shift_gcd
        packets = [
            packet
            for size in (2 * PACKET_BYTES, PACKET_BYTES, PACKET_BYTES // 2)
            if offsets is None or offsets % (size // itemsize) == 0
            if (
                packet := cls._packet(
                    env,
                    device_ir,
                    store.tensor,
                    store.lane_dim,
                    x,
                    size,
                    store.masked,
                    store.shifted,
                )
            )
        ]
        widest = packets[0] if packets else 1
        vector = widest if widest * itemsize >= PACKET_BYTES else 1
        line, warp = cls.STAGED_LINE_BYTES // store.load_tensor.dtype.itemsize, 32
        # The rows of a tile higher than a row of ``a`` would meet in its image.
        pitch = store.load_tensor.stride(store.load_blocks.index(x))
        tall = next_power_of_2(rows)
        tall = tall if tall <= pitch else prev_power_of_2(pitch)
        seeds: list[Config] = []
        more: list[Config] = []
        row = next_power_of_2(columns)
        stores_alike = cls._alike(env, device_ir, store, "store")

        def loads(
            size: int, dtypes: Container[torch.dtype] = _CUTE_VECTOR_DTYPES
        ) -> int | None:
            return cls._packet(
                env,
                device_ir,
                store.load_tensor,
                store.load_lane_dim,
                y,
                size,
                store.load_masked,
                store.load_shifted,
                dtypes,
            )

        lined = vector
        if (
            stores_alike
            and itemsize == store.load_tensor.dtype.itemsize == 2
            and vector > 1
            and row >= warp
            and not loads(PACKET_BYTES)
            and (loads(PACKET_BYTES // 2) or loads(PACKET_BYTES // 4))
        ):
            lined = PACKET_BYTES // itemsize
        tiles = [
            (1, line, warp, 2 * warp, lined, seeds),
            (1, line, warp, 4 * warp, lined, seeds),
            (1, line // 4, 2 * warp, 2 * warp, vector, seeds),
        ]
        if (
            store.batch
            and vector > 1
            and itemsize == 2
            and row * itemsize <= 2 * PACKET_BYTES
            and stores_alike
            and cls._alike(env, device_ir, store, "load", columns=True)
        ):
            height = min(2 * line, tall)
            z = max(1, cls.SHORT_ROW_TILE_BYTES // (itemsize * row * height))
            extent = env.block_sizes[store.batch[-1]].size
            z_block, y_block = (
                spec.block_sizes.block_id_lookup(b) for b in (store.batch[-1], y)
            )
            if (
                isinstance(extent, int)
                and extent > 1
                and extent % z
                and store.load_tensor.dtype.itemsize == 2
                and loads(PACKET_BYTES // 4, _CUTE_VECTOR_UNROLL_DTYPES)
                and z_block.min_size == 1
                and z * height <= min(rows, tall, y_block.max_size)
            ):
                # The last tile would hold z beyond the tensor.
                z, height = 1, z * height
            tiles.append((z, height, row, 2 * warp, vector, more))
        if widest > vector and row * itemsize >= cls.STAGED_LINE_BYTES and stores_alike:
            width = cls.STAGED_LINE_BYTES // itemsize
            tiles.append((1, line, width, 4 * warp, widest, more))
        if (
            store.batch
            and stores_alike
            and itemsize == 2
            and columns * itemsize % cls.STAGED_LINE_BYTES == 0
            and vector * itemsize >= PACKET_BYTES
            and (loads(PACKET_BYTES // 4) or 1) > 1
            and not loads(PACKET_BYTES // 2)
        ):
            width = cls.STAGED_LINE_BYTES // itemsize
            tiles.append(
                (1, line // 2, width, 2 * warp, PACKET_BYTES // itemsize, more)
            )
        for batch, height, width, threads, vector, group in tiles:
            sizes = cls._default_block_sizes(spec)
            sizes.update(dict.fromkeys(store.batch, 1))
            if batch > 1:
                sizes[store.batch[-1]] = min(
                    batch,
                    prev_power_of_2(
                        spec.block_sizes.block_id_lookup(store.batch[-1]).size_hint
                    ),
                )
            sizes[y] = min(height, tall)
            sizes[x] = min(width, next_power_of_2(columns))
            moved = max(vector, sizes[y] * sizes[x] // threads)
            counts = dict.fromkeys(store.batch, 1)
            counts[y] = sizes[y] * vector // moved
            counts[x] = sizes[x] // vector
            blocks = {
                b: spec.block_sizes.block_id_lookup(b) for b in (x, y, *store.batch)
            }
            orders = {
                item.block_id: sorted(
                    range(len(item.block_ids)), key=lambda i: item.block_ids[i] == x
                )
                for item in spec.loop_orders
                if vector > 1
                and stores_alike
                and sizes[y] > counts[y]
                and x in item.block_ids[:-1]
            }
            if counts[x] * counts[y] < warp or any(
                not block.min_size <= sizes[b] <= block.max_size
                for b, block in blocks.items()
            ):
                continue
            group.append(
                Config.from_dict(
                    {
                        "block_sizes": _seq_config_list(spec.block_sizes, sizes),
                        "num_threads": _seq_config_list(spec.num_threads, counts),
                        "cute_vector_widths": _seq_config_list(
                            spec.cute_vector_widths, {x: vector}
                        ),
                        "cute_lane_layouts": _seq_config_list(
                            spec.cute_lane_layouts,
                            dict.fromkeys(blocks, "blocked")
                            | {y: "blocked" if vector == 1 else "strided"},
                        ),
                        "cute_staged_load": True,
                    }
                    | (
                        {"loop_orders": _seq_config_list(spec.loop_orders, orders)}
                        if orders
                        else {}
                    )
                )
            )
        return seeds, more

    # A batched layout change whose loads ``cute_staged_load`` stages: 16- or
    # 8-byte packets of the store's contiguous tile on
    # ``STAGED_PACKET_THREADS`` threads with ``STAGED_ROW_THREADS`` threads
    # along the load's contiguous tile (for 16-byte packets, pure batch tiles
    # stay at their search floor; for 8- and 4-byte store packets, pure batch
    # tiles are planted at their natural minimum ``min_size`` even below
    # ``raise_grid_block_minimums``, falling back to the search minimum if the
    # resulting grid would exceed ``_MAX_BLOCKS``), or, for 4-byte store
    # packets, a full ``STAGED_ROW_BYTES`` store row of column threads with CTA
    # threads capped at ``STAGED_4B_CTA_THREADS``, with ``STAGED_ROW_BYTES`` of
    # the load per CTA (a 128-byte image row).  On 35b8's [32, 512, 768] bf16
    # copy: 5.98 us, against 7.70 us for the best unstaged search result and
    # 5.4-6.0 us for inductor_cd's.
    STAGED_PACKET_THREADS = 8
    STAGED_ROW_THREADS = 16
    STAGED_ROW_BYTES = 128
    STAGED_4B_CTA_THREADS = 256

    # Rank-2 pure-tile transposes stage 512-byte (32-thread warp-wide) and
    # 256-byte load rows into SMEM with 256-thread CTAs and strided lane
    # layouts so consecutive warp threads read consecutive SMEM columns and
    # emit coalesced 128-byte stores (`(load_row_bytes, store_row_bytes,
    # row_threads, col_threads)`).
    RANK2_STAGED_SHAPES = (
        (512, 128, 64, 4),
        (256, 128, 32, 8),
    )
    RANK2_STAGED_MIN_CTAS = 128

    @classmethod
    def _rank2_staged_load_seeds(
        cls, env: CompileEnvironment, device_ir: DeviceIR, store: BatchedLayoutStore
    ) -> list[Config]:
        """Seed 256-thread strided SMEM-staged transposes (``cute_staged_load=True``)
        for rank-2 pure-tile stores whose store tile takes aligned 16-byte
        packets and whose grid has at least ``RANK2_STAGED_MIN_CTAS`` CTAs.
        512-byte / 256-byte load rows let a full warp coalesce 16-byte loads
        from one row of the transposed input, and strided lane layouts avoid
        SMEM bank conflicts and keep warp stores contiguous."""
        spec = env.config_spec
        if (
            not spec.supports_config_key("cute_staged_load")
            or not spec.cute_transposed_load_sites
        ):
            return []
        packet = cls._packet(
            env,
            device_ir,
            store.tensor,
            store.lane_dim,
            store.contiguous,
            16,
            store.masked,
            store.shifted,
        )
        if packet is None:
            return []
        load_itemsize = store.load_tensor.dtype.itemsize
        store_itemsize = store.tensor.dtype.itemsize
        other_extent = env.block_sizes[store.other].size
        store_extent = env.block_sizes[store.contiguous].size
        if not isinstance(other_extent, int) or not isinstance(store_extent, int):
            return []
        results: list[Config] = []
        for (
            load_row_bytes,
            store_row_bytes,
            want_row_threads,
            want_col_threads,
        ) in cls.RANK2_STAGED_SHAPES:
            want_rows = load_row_bytes // load_itemsize
            if other_extent < want_rows:
                continue
            rows = cls._block_size(spec, store.other, want_rows)
            columns = cls._block_size(
                spec, store.contiguous, store_row_bytes // store_itemsize
            )
            if (
                rows > other_extent
                or columns < packet
                or columns % packet != 0
                or rows * columns * load_itemsize > static_smem_budget()
                or (-(-other_extent // rows)) * (-(-store_extent // columns))
                < cls.RANK2_STAGED_MIN_CTAS
            ):
                continue
            col_threads = min(want_col_threads, columns // packet)
            row_threads = min(want_row_threads, rows)
            if (
                col_threads < 1
                or row_threads < 1
                or rows % row_threads != 0
                or (columns // packet) % col_threads != 0
                or row_threads * col_threads < 32
                or row_threads * col_threads > cls.SEED_CTA_THREADS
            ):
                continue
            sizes = cls._default_block_sizes(spec)
            sizes.update({store.other: rows, store.contiguous: columns})
            values: dict[str, object] = {
                "block_sizes": _seq_config_list(spec.block_sizes, sizes),
                "num_threads": _seq_config_list(
                    spec.num_threads,
                    {store.other: row_threads, store.contiguous: col_threads},
                ),
                "cute_vector_widths": _seq_config_list(
                    spec.cute_vector_widths,
                    {store.other: 1, store.contiguous: packet},
                ),
                "cute_lane_layouts": _seq_config_list(
                    spec.cute_lane_layouts,
                    {store.other: "strided", store.contiguous: "strided"},
                ),
                "cute_staged_load": True,
            }
            cfg = Config.from_dict(values)
            if cfg not in results:
                results.append(cfg)
        return results

    @classmethod
    def _staged_load_seed(
        cls, env: CompileEnvironment, device_ir: DeviceIR, store: BatchedLayoutStore
    ) -> Config | None:
        """The staged-load seed of a batched layout change, where the config
        spec offers ``cute_staged_load`` and the store's tile takes aligned
        16-byte packets, 8-byte packets alongside an at least 8-byte-aligned
        load row, or 4-byte packets (columns >= 16) alongside aligned 16-byte
        load packets; None elsewhere."""
        spec = env.config_spec
        if not spec.supports_config_key("cute_staged_load"):
            return None
        if not spec.cute_transposed_load_sites:
            return None
        packet = None
        packet_bytes = 16
        for cand_bytes in (16, 8, 4):
            packet = cls._packet(
                env,
                device_ir,
                store.tensor,
                store.lane_dim,
                store.contiguous,
                cand_bytes,
                store.masked,
                store.shifted,
            )
            if packet is not None and (
                store.flat_row_shift_gcd is None
                or store.flat_row_shift_gcd % packet == 0
            ):
                packet_bytes = cand_bytes
                break
            packet = None
        if packet is None:
            return None
        load_itemsize = store.load_tensor.dtype.itemsize
        load_elements = cls.STAGED_ROW_BYTES // load_itemsize
        # Target a full 128-byte store row when store packets are 4 bytes
        # (e.g. 64 bf16 = 32 col threads x 2 elements) so warp stores write
        # whole cache lines instead of 32-byte quarter lines.
        want_col_threads = (
            cls.STAGED_ROW_BYTES // packet_bytes
            if packet_bytes == 4
            else cls.STAGED_PACKET_THREADS
        )
        columns = cls._block_size(spec, store.contiguous, want_col_threads * packet)
        other_extent = store.load_tensor.size(store.load_lane_dim)
        # Keep the load tile width <= the contiguous dim extent so adjacent
        # rows in a CTA's 2D box never overlap in flat memory offsets.
        want_rows = (
            min(load_elements, other_extent)
            if isinstance(other_extent, int) and other_extent >= cls.STAGED_ROW_THREADS
            else load_elements
        )
        rows = cls._block_size(spec, store.other, want_rows)
        outer_block: int | None = None
        outer_rows = 1
        load_row_extent = other_extent if isinstance(other_extent, int) else None
        if rows % cls.STAGED_ROW_THREADS:
            # A reshaped contiguous load dim (e.g. [N, H, C, 2] where dim 3 has
            # extent 2 and dim 2 sits contiguously outside it with stride 2):
            # take all of store.other and tile the contiguous outer dim to reach
            # the 128-byte staged image row.
            if (
                isinstance(other_extent, int)
                and 1 <= other_extent < cls.STAGED_ROW_THREADS
                and (other_extent & (other_extent - 1)) == 0
                and cls._block_size(spec, store.other, other_extent) == other_extent
                and len(store.load_blocks) == store.load_tensor.ndim
            ):
                for dim, blk in enumerate(store.load_blocks):
                    if (
                        blk in store.batch
                        and store.load_tensor.stride(dim) == other_extent
                    ):
                        dim_extent = store.load_tensor.size(dim)
                        want_outer = max(1, load_elements // other_extent)
                        if isinstance(dim_extent, int):
                            want_outer = min(want_outer, dim_extent)
                        cand = cls._block_size(spec, blk, want_outer)
                        if cand % cls.STAGED_ROW_THREADS == 0:
                            outer_block = blk
                            outer_rows = cand
                            rows = other_extent
                            load_row_extent = (
                                dim_extent * other_extent
                                if isinstance(dim_extent, int)
                                else None
                            )
                            break
            if outer_block is None:
                return None
        if packet_bytes == 8 and (
            load_row_extent is None or (load_row_extent * load_itemsize) % 8 != 0
        ):
            return None
        if packet_bytes == 4 and (
            columns < 16
            or cls._packet(
                env,
                device_ir,
                store.load_tensor,
                store.load_lane_dim,
                store.other,
                16,
                store.load_masked,
                store.load_shifted,
            )
            is None
        ):
            return None
        image_rows = rows * outer_rows
        col_threads = columns // packet
        row_threads = (
            min(cls.STAGED_ROW_THREADS, cls.STAGED_4B_CTA_THREADS // col_threads)
            if packet_bytes == 4
            else cls.STAGED_ROW_THREADS
        )
        row_axis_extent = outer_rows if outer_block is not None else rows
        cta_threads = col_threads * row_threads
        if (
            columns % packet
            or row_threads < 1
            or row_axis_extent % row_threads
            or cta_threads < 32
            or cta_threads > cls.SEED_CTA_THREADS
            # The image: the CTA's footprint of the load.
            or columns * image_rows * load_itemsize > static_smem_budget()
        ):
            return None
        sizes = cls._default_block_sizes(spec)
        sizes.update({store.contiguous: columns, store.other: rows})
        threads: dict[int, int] = {store.contiguous: col_threads}
        if outer_block is not None:
            sizes[outer_block] = outer_rows
            threads[store.other] = 1
            threads[outer_block] = row_threads
        else:
            threads[store.other] = row_threads
        pure_batch_ids = [b for b in store.batch if b != outer_block]
        for block_id in pure_batch_ids:
            sizes[block_id] = max(
                1, spec.block_sizes.block_id_lookup(block_id).min_size
            )
            threads[block_id] = 1
        blocks = {store.other, store.contiguous, *store.batch}
        # Plant pure batch tiles at their natural minimum (typically 1) even
        # below ``raise_grid_block_minimums`` so staged SMEM transposes avoid
        # extra per-slice barriers and grid starvation; fall back to the search
        # minimum if the grid would exceed ``staged_loads``'s CTA ceiling.
        if packet_bytes not in (4, 8) or (
            pure_batch_ids
            and not grid_admitted(
                math.prod(
                    -(-spec.block_sizes.block_id_lookup(b).size_hint // sizes[b])
                    for b in blocks
                )
            )
        ):
            for block_id in pure_batch_ids:
                sizes[block_id] = cls._block_size(spec, block_id, 1)
        # Put pure batch tiles outermost (so a multi-slice batch loop wraps the
        # 2D SMEM transpose cleanly), then the load's contiguous tile(s), then
        # the store's contiguous tile innermost so its packet store vectorizes.
        orders: dict[int, list[int]] = {}
        for item in spec.loop_orders:
            if set(item.block_ids) == blocks:
                pure_batch = [b for b in store.batch if b != outer_block]
                ordered_blocks = [
                    *pure_batch,
                    *([outer_block] if outer_block is not None else []),
                    store.other,
                    store.contiguous,
                ]
                order = [item.block_ids.index(b) for b in ordered_blocks]
                if order != list(range(len(item.block_ids))):
                    orders[item.block_id] = order
        values: dict[str, object] = {
            "block_sizes": _seq_config_list(spec.block_sizes, sizes),
            "num_threads": _seq_config_list(spec.num_threads, threads),
            "cute_vector_widths": _seq_config_list(
                spec.cute_vector_widths,
                dict.fromkeys(blocks, 1) | {store.contiguous: packet},
            ),
            "cute_staged_load": True,
        }
        if orders:
            values["loop_orders"] = _seq_config_list(spec.loop_orders, orders)
        return Config.from_dict(values)

    # A batched layout change whose store's contiguous tile takes no 16-byte
    # packet stages its loads with the packets on the load's side: one
    # STAGED_LOAD_PACKET_BYTES packet of the load's contiguous tile per
    # thread, the threads on the other tiles from the innermost out until
    # the CTA has STAGED_LOAD_CTA_THREADS (each tile its largest power-of-two
    # divisor that fits so every box is whole without masking), the load's tile
    # first in the loop order and the others innermost first; a CTA of fewer
    # than a warp gets no seed.  MobileViT's
    # fold after a LayerNorm, tiled [v 2, w 2, z 128, y 240, u 4, x 4] with
    # its loads stride-1 along y and its store along w, of 2 elements: the
    # seed's [1, 1, 8, 16, 4, 4] tile with threads on z, u and x took the
    # kernel to 5.31 us, against 7.18 us for the best of the searches of its
    # unsplit form and 5.99 us with the tiles in their own order (GB300,
    # cold); the staged pass's relabeled threads carry it (16.1 us without
    # cute_staged_load).
    STAGED_LOAD_PACKET_BYTES = 32
    STAGED_LOAD_CTA_THREADS = 128

    @classmethod
    def _staged_load_packet_seed(
        cls, env: CompileEnvironment, device_ir: DeviceIR, store: BatchedLayoutStore
    ) -> Config | None:
        """The staged-load seed with the load's packets of a batched layout
        change whose store's contiguous tile takes no 16-byte packet
        (``_packet``), where the config spec offers ``cute_staged_load`` and
        the load's contiguous tile takes a ``STAGED_LOAD_PACKET_BYTES`` one;
        None elsewhere."""
        spec = env.config_spec
        if not spec.supports_config_key("cute_staged_load"):
            return None
        if not spec.cute_transposed_load_sites:
            return None
        store_packet_16 = cls._packet(
            env,
            device_ir,
            store.tensor,
            store.lane_dim,
            store.contiguous,
            16,
            store.masked,
            store.shifted,
        )
        if store_packet_16 is not None and (
            store.flat_row_shift_gcd is None
            or store.flat_row_shift_gcd % store_packet_16 == 0
        ):
            return None
        packet = cls._packet(
            env,
            device_ir,
            store.load_tensor,
            store.load_lane_dim,
            store.other,
            cls.STAGED_LOAD_PACKET_BYTES,
            store.load_masked,
            store.load_shifted,
        )
        if packet is None or cls._block_size(spec, store.other, packet) != packet:
            return None
        blocks = {store.other, store.contiguous, *store.batch}
        tiles: list[int] = []
        orders = {}
        for item in spec.loop_orders:
            if set(item.block_ids) == blocks:
                tiles = list(item.block_ids)
                orders[item.block_id] = [
                    tiles.index(store.other),
                    *(
                        i
                        for i in reversed(range(len(tiles)))
                        if tiles[i] != store.other
                    ),
                ]
        if not tiles:
            return None
        sizes = cls._default_block_sizes(spec)
        sizes[store.other] = packet
        threads = {store.other: 1}
        # The other tiles, innermost first, each from the smallest block the
        # search gives it (raise_grid_block_minimums raises it on large
        # grids), a thread per element, the inner ones growing while the CTA
        # has threads left. A launch has three thread axes
        # (tile_loop_thread_count()), and a fourth tile of threads would run
        # as a lane loop of several packets a thread, so at most three tiles
        # take more than one.
        others = [block_id for block_id in reversed(tiles) if block_id != store.other]
        extents: dict[int, int] = {}
        floors: dict[int, int] = {}
        for block_id in others:
            extent = env.block_sizes[block_id].size
            if not isinstance(extent, int):
                return None
            extents[block_id] = extent
            floors[block_id] = cls._block_size(spec, block_id, 1)
        held = math.prod(floors.values())
        axes = 3 - sum(floor > 1 for floor in floors.values())
        if held > cls.STAGED_LOAD_CTA_THREADS or axes < 0:
            return None
        budget = cls.STAGED_LOAD_CTA_THREADS // held
        for block_id in others:
            extent, floor = extents[block_id], floors[block_id]
            take = floor
            if floor > 1 or axes:
                take = cls._block_size(
                    spec, block_id, min(floor * budget, extent & -extent)
                )
                if floor == 1 and take > 1:
                    axes -= 1
            if extent % take:
                return None
            sizes[block_id] = threads[block_id] = take
            budget = budget * floor // take
        if cls.STAGED_LOAD_CTA_THREADS // budget < 32:
            return None
        values: dict[str, object] = {
            "block_sizes": _seq_config_list(spec.block_sizes, sizes),
            "num_threads": _seq_config_list(spec.num_threads, threads),
            "cute_vector_widths": _seq_config_list(
                spec.cute_vector_widths,
                dict.fromkeys(blocks, 1) | {store.other: packet},
            ),
            "cute_lane_layouts": _seq_config_list(
                spec.cute_lane_layouts, dict.fromkeys(blocks, "blocked")
            ),
            "loop_orders": _seq_config_list(spec.loop_orders, orders),
            "cute_staged_load": True,
        }
        return Config.from_dict(values)

    # Tile shapes ``(store_block, load_block)`` for ``_batched_staged_store_seeds``,
    # staging a transposed output through SMEM while keeping masked loads and
    # any same-orientation output vectorized along ``store.other``.
    BATCHED_STAGED_STORE_SHAPES = ((32, 64), (16, 128))

    @classmethod
    def _staged_store_flush_width(
        cls,
        env: CompileEnvironment,
        device_ir: DeviceIR,
        store: BatchedLayoutStore | GatheredTransposedStore,
    ) -> int | None:
        """Largest 16B or 8B aligned flush packet width for ``store.tensor``."""
        store_itemsize = store.tensor.dtype.itemsize
        for cand_bytes in (16, 8):
            w = cand_bytes // store_itemsize
            if (
                w >= 2
                and root_tile_begins_at_multiple(env, device_ir, store.contiguous, w)
                and _packet_layout_aligned(env, store.tensor, store.lane_dim, w)
            ):
                return w
        return None

    @classmethod
    def _staged_store_seed_values(
        cls,
        spec: ConfigSpec,
        store: BatchedLayoutStore | GatheredTransposedStore,
        blocks: set[int],
        store_block: int,
        load_block: int,
        load_packet: int,
        orders: dict[int, list[int]],
    ) -> tuple[dict[int, int], dict[str, object]] | None:
        """Build ``(sizes, values)`` for a store-staging ``cute_staged_load``
        seed vectorized along ``store.other``, or ``None`` if CTA/SMEM bounds
        reject the tile shape."""
        store_itemsize = store.tensor.dtype.itemsize
        load_threads = load_block // load_packet
        store_threads = min(store_block, 32)
        cta_threads = store_threads * load_threads
        if (
            cta_threads < 32
            or cta_threads > cls.SEED_CTA_THREADS
            or store_block * load_block * store_itemsize > static_smem_budget()
        ):
            return None
        sizes = cls._default_block_sizes(spec)
        sizes.update({store.contiguous: store_block, store.other: load_block})
        threads: dict[int, int] = {
            store.contiguous: store_threads,
            store.other: load_threads,
        }
        for block_id in store.batch:
            sizes[block_id] = max(
                1, spec.block_sizes.block_id_lookup(block_id).min_size
            )
            threads[block_id] = 1
        if store.batch and not grid_admitted(
            math.prod(
                -(-spec.block_sizes.block_id_lookup(b).size_hint // sizes[b])
                for b in blocks
            )
        ):
            for block_id in store.batch:
                sizes[block_id] = cls._block_size(spec, block_id, 1)
        values: dict[str, object] = {
            "block_sizes": _seq_config_list(spec.block_sizes, sizes),
            "num_threads": _seq_config_list(spec.num_threads, threads),
            "cute_vector_widths": _seq_config_list(
                spec.cute_vector_widths,
                dict.fromkeys(blocks, 1) | {store.other: load_packet},
            ),
            "cute_lane_layouts": _seq_config_list(
                spec.cute_lane_layouts, dict.fromkeys(blocks, "blocked")
            ),
            "cute_staged_load": True,
        }
        if orders:
            values["loop_orders"] = _seq_config_list(spec.loop_orders, orders)
        return sizes, values

    @classmethod
    def _batched_staged_store_seeds(
        cls, env: CompileEnvironment, device_ir: DeviceIR, store: BatchedLayoutStore
    ) -> list[Config]:
        """Seed ``cute_staged_load=True`` store-staging configs vectorized along
        ``store.other`` for a batched layout change whose load is masked or
        shares the kernel with a competing store contiguous on ``store.other``.

        In a dual-output or masked-load kernel (e.g. rotary embedding writing
        both ``[S, H, D]`` and ``[H, D, S]`` with masked ``in0``), staging the
        loads via ``_staged_load_seed`` leaves the masked loads scalar, whereas
        vectorizing along ``store.other`` takes 128-bit packets on the loads and
        the contiguous output while ``stage_cta_loads`` stages the transposed
        output through swizzled shared memory."""
        spec = env.config_spec
        if (
            not spec.supports_config_key("cute_staged_load")
            or not spec.cute_transposed_load_sites
            or store.flat_row_shift_gcd is not None
        ):
            return []
        has_competing_other_store = any(
            op.kind == "store"
            and len(op.subscript_block_ids) == len(op.subscript_strides)
            and any(
                bid == store.other and stride == 1
                for bid, stride in zip(
                    op.subscript_block_ids, op.subscript_strides, strict=True
                )
            )
            for op in spec.memory_op_facts
        )
        if not store.load_masked and not has_competing_other_store:
            return []
        if store.tensor.dtype not in _CUTE_VECTOR_DTYPES:
            return []
        store_extent = env.block_sizes[store.contiguous].size
        load_extent = env.block_sizes[store.other].size
        if not isinstance(store_extent, int) or not isinstance(load_extent, int):
            return []
        flush_width = cls._staged_store_flush_width(env, device_ir, store)
        if flush_width is None:
            return []
        load_packet: int | None = None
        for cand_bytes in (16, 8):
            # Pass masked=False because a masked load whose mask is uniform
            # over each packet (``_cute_lane_uniform_mask``, e.g.
            # ``tile.index < n`` with ``n % V == 0``) still vectorizes through
            # predicated packet loads along ``store.other`` when the tensor's
            # layout and tile alignment hold.
            pkt = cls._packet(
                env,
                device_ir,
                store.load_tensor,
                store.load_lane_dim,
                store.other,
                cand_bytes,
                False,
                store.load_shifted,
            )
            if pkt is not None and pkt >= 2:
                load_packet = pkt
                break
        if load_packet is None:
            return []
        blocks = {store.other, store.contiguous, *store.batch}
        orders: dict[int, list[int]] = {}
        for item in spec.loop_orders:
            if set(item.block_ids) == blocks and item.block_ids[-1] != store.other:
                ordered_blocks = [*store.batch, store.contiguous, store.other]
                orders[item.block_id] = [
                    item.block_ids.index(b) for b in ordered_blocks
                ]
        results: list[Config] = []
        for want_store_block, want_load_block in cls.BATCHED_STAGED_STORE_SHAPES:
            if want_store_block > store_extent or want_load_block > load_extent:
                continue
            store_block = cls._block_size(spec, store.contiguous, want_store_block)
            load_block = cls._block_size(spec, store.other, want_load_block)
            if (
                store_block > store_extent
                or load_block > load_extent
                or store_block % flush_width
                or load_block % load_packet
            ):
                continue
            planned = cls._staged_store_seed_values(
                spec, store, blocks, store_block, load_block, load_packet, orders
            )
            if planned is None:
                continue
            _, values = planned
            cfg = Config.from_dict(values)
            if cfg not in results:
                results.append(cfg)
        return results

    @staticmethod
    def _stores(env: CompileEnvironment, device_ir: DeviceIR) -> list[TransposedStore]:
        """The transposed stores whose two blocks the config tiles, threads
        and vectorizes, and one loop orders (the seeds lead with the other
        dim; tiles of nested loops have no common order and no common
        lanes to unroll)."""
        spec = env.config_spec
        tiled = (
            set(spec.block_sizes.valid_block_ids())
            & set(spec.num_threads.valid_block_ids())
            & set(spec.cute_vector_widths.valid_block_ids())
        )
        ordered = [set(item.block_ids) for item in spec.loop_orders]
        return [
            store
            for store in transposed_stores(env, device_ir)
            if {store.other, store.contiguous} <= tiled
            and {store.other, store.contiguous} in ordered
        ]

    @classmethod
    def _batched_stores(
        cls, env: CompileEnvironment, device_ir: DeviceIR
    ) -> list[BatchedLayoutStore]:
        """The batched layout stores whose blocks the config tiles, threads
        and vectorizes and one loop orders, as for ``_stores``: the tiles of
        one ``hl.tile``, in a kernel that renders the seeds' layout
        (``_layout_holds``)."""
        spec = env.config_spec
        tiled = (
            set(spec.block_sizes.valid_block_ids())
            & set(spec.num_threads.valid_block_ids())
            & set(spec.cute_vector_widths.valid_block_ids())
        )
        ordered = [set(item.block_ids) for item in spec.loop_orders]
        return [
            store
            for store in batched_layout_stores(env, device_ir)
            if (blocks := {store.other, store.contiguous, *store.batch}) <= tiled
            and blocks in ordered
            and cls._layout_holds(spec, blocks)
        ]

    @classmethod
    def _rolled_stores(
        cls, env: CompileEnvironment, device_ir: DeviceIR
    ) -> list[RolledTransposedStore]:
        """The transposed stores of a looped row reduction
        (``rolled_transposed_stores``) in a kernel whose structure admits
        ``_rolled_seeds``' layout:

        - the reduction's loop is not pinned, and it is no argmin or
          argmax, which reduces in warps of at most 32 threads
          (``reduction_loop_limits``) and keeps its lanes rolled;
        - the kernel stores into no tensor it loads (the jam keeps each
          lane's own elements apart; no in-place kernel was measured) and
          has no atomic, which keeps the lanes rolled;
        - the store has no ``extra_mask`` and no shifted subscript (a mask
          that differs per row keeps its lanes' stores scalar);
        - the loop's dim and the row tile are the only blocks with threads:
          a second root tile or loop, a second reduction dim or a device
          loop's tile takes a thread axis of its own.

        The jam proves the lanes independent on the generated code; where
        it declines (a scan, a gather by subscript) the seed's config
        renders the lanes rolled, a row after the other.
        """
        spec = env.config_spec
        stores = rolled_transposed_stores(env, device_ir)
        if (
            not stores
            or not spec.supports_config_key("cute_grid_lane_jam")
            or spec.reduction_loops[0].pinned
            or stores[0].reduced in spec.cute_indexed_reduction_block_ids
            or cls._stores_into_a_loaded_tensor(spec)
            or device_ir.has_atomic_ops()
        ):
            return []
        return [
            store
            for store in stores
            if not store.masked
            and not store.shifted
            and set(spec.num_threads.valid_block_ids())
            == {store.contiguous, store.reduced}
        ]

    @classmethod
    def _rolled_lanes(
        cls, env: CompileEnvironment, device_ir: DeviceIR, store: RolledTransposedStore
    ) -> int | None:
        """The rows ``_rolled_seeds`` gives a thread: a packet of
        ``store``'s contiguous dim (``ROLLED_SHAPE``), halved until the
        lanes are one the jam stores: they divide the row tile's extent (no
        lane is masked, which the jam would keep rolled), the tile begins
        at a static multiple of them (``root_tile_begins_at_multiple``),
        and the tensor's base and its other strides are multiples of the
        packet (``_packet_layout_aligned``, the seed-time reading of the
        jam's proof).  One lane still counts (the seed is then a row per
        CTA), so that the knob the seed opens is searchable at every static
        shape and dtype; elements of one or eight bytes, which the jam
        stores one by one, take one.  None for a symbolic count of rows:
        the jam proves static multiples only."""
        tensor = store.tensor
        rows = env.block_sizes[store.contiguous].numel
        if not (isinstance(rows, int) or rows.is_Integer):
            return None
        if tensor.dtype not in _CUTE_VECTOR_UNROLL_CARRIER:
            return 1
        lanes = cls.ROLLED_SHAPE[0] // tensor.dtype.itemsize
        while lanes > 1 and (
            int(rows) % lanes
            or not root_tile_begins_at_multiple(env, device_ir, store.contiguous, lanes)
            or not _packet_layout_aligned(env, tensor, store.lane_dim, lanes)
        ):
            lanes //= 2
        return lanes

    @classmethod
    def _rolled_seeds(
        cls, env: CompileEnvironment, device_ir: DeviceIR, store: RolledTransposedStore
    ) -> list[Config]:
        """``ROLLED_SHAPE``'s seed for the transposed ``store`` of a looped
        row reduction, and its twin under ``cute_proven_bounds`` where the
        row's chunks leave a partial last one (the complete chunks then run
        apart and lose their bounds predicates, ``peel_partial_chunks``:
        620 instead of 642 us in GPTNeo's backward), and behind them
        ``ROLLED_PACKET_SHAPE``'s seed where it has one
        (``_rolled_packet_seed``); none for a symbolic count of rows.

        The rows of a thread are one thread's scalar lanes (``num_threads``
        1 on the tile, vector width 1, blocked: the jam takes the lane
        index as the tile's base plus the lane), the reduction's loop runs
        a chunk of one element per thread, and the later sweeps of a row
        read what its first sweep loaded from registers while the lanes'
        copies of the caches fit the jam's budget, as
        ``CuteReductionLaneJamHeuristic``'s seed does (past it the jam
        would keep the lanes rolled, so they reload from memory)."""
        spec = env.config_spec
        lanes = cls._rolled_lanes(env, device_ir, store)
        if lanes is None:
            return []
        loop = spec.reduction_loops[0]
        # The row's length at the example's shape (a chunk is a block size:
        # it holds at any other).
        row = loop.size_hint
        # One element per thread and trip; a row shorter than the CTA runs
        # in one masked trip.
        chunk = min(cls.ROLLED_SHAPE[1], next_power_of_2(row))
        if explicit_reduction_chunk(spec, loop, chunk) != chunk:
            # The loop does not take the chunk (a row of fewer than eight
            # elements is a persistent reduction): with no loop to jam the
            # rows into, the seed is a row per CTA.
            lanes = 1
        cached = max(1, _cached_sweep_values(device_ir, loop.block_id))
        trips = -(-row // chunk)
        reload = (
            "register"
            if lanes * cached * trips <= MAX_PRIVATE_CACHE_ELEMENTS
            else "gmem"
        )
        seed = Config.from_dict(
            {
                "block_sizes": _seq_config_list(
                    spec.block_sizes, {store.contiguous: lanes}
                ),
                "num_threads": _seq_config_list(
                    spec.num_threads, {store.contiguous: 1, store.reduced: chunk}
                ),
                "reduction_loops": [chunk],
                "cute_vector_widths": _seq_config_list(
                    spec.cute_vector_widths, {store.contiguous: 1, store.reduced: 1}
                ),
                "cute_lane_layouts": _seq_config_list(
                    spec.cute_lane_layouts, {store.contiguous: "blocked"}
                ),
                "cute_reduction_reloads": _seq_config_list(
                    spec.cute_reduction_reloads, {loop.block_id: reload}
                ),
                "cute_grid_lane_jam": True,
            }
        )
        seeds = [seed]
        if spec.cute_proven_bounds_enabled and row > chunk and row % chunk:
            seeds.append(Config.from_dict({**seed.config, "cute_proven_bounds": True}))
        packets = cls._rolled_packet_seed(env, device_ir, store, lanes)
        if packets is not None:
            seeds.append(packets)
        return seeds

    @classmethod
    def _rolled_packet_seed(
        cls,
        env: CompileEnvironment,
        device_ir: DeviceIR,
        store: RolledTransposedStore,
        packet: int,
    ) -> Config | None:
        """``ROLLED_PACKET_SHAPE``'s seed for the transposed ``store`` of a
        looped row reduction whose jam stores ``packet`` rows a packet
        (``_rolled_lanes``): two such packets a thread as lanes, and the
        rows themselves in packets of two elements a thread and trip, on
        strided lanes, two trips a chunk.  With ``cute_proven_bounds`` where
        the row's chunks leave a partial last one (as the first seed's twin:
        the lanes' bounds predicates are what the seed is slow by without
        it).  None where the jam stores no whole packet, where two packets
        are no lanes of it (the rows they have to divide, the tile's
        begin), where the reduced dim takes no vector of two elements, and
        for a row shorter than the seed's chunk, which has no complete chunk
        to run in two trips."""
        spec = env.config_spec
        tensor = store.tensor
        packets, width, threads, trips = cls.ROLLED_PACKET_SHAPE
        if (
            tensor.dtype not in _CUTE_VECTOR_UNROLL_CARRIER
            or packet != cls.ROLLED_SHAPE[0] // tensor.dtype.itemsize
        ):
            return None
        lanes = packets * packet
        rows = env.block_sizes[store.contiguous].numel
        if int(rows) % lanes or not root_tile_begins_at_multiple(
            env, device_ir, store.contiguous, lanes
        ):
            return None
        if (
            store.reduced not in spec.cute_vector_widths.valid_block_ids()
            or store.reduced not in spec.cute_lane_layouts.valid_block_ids()
            or width
            not in spec.cute_vector_widths.block_id_lookup(store.reduced)
            ._fragment(spec)
            .choices
        ):
            return None
        loop = spec.reduction_loops[0]
        row = loop.size_hint
        chunk = trips * width * threads
        if row < chunk or explicit_reduction_chunk(spec, loop, chunk) != chunk:
            return None
        cached = max(1, _cached_sweep_values(device_ir, loop.block_id))
        # A thread meets ``trips * width`` elements of each chunk of a lane.
        elements = lanes * cached * -(-row // chunk) * trips * width
        reload = "register" if elements <= MAX_PRIVATE_CACHE_ELEMENTS else "gmem"
        values: dict[str, object] = {
            "block_sizes": _seq_config_list(
                spec.block_sizes, {store.contiguous: lanes}
            ),
            "num_threads": _seq_config_list(
                spec.num_threads, {store.contiguous: 1, store.reduced: threads}
            ),
            "reduction_loops": [chunk],
            "cute_vector_widths": _seq_config_list(
                spec.cute_vector_widths, {store.contiguous: 1, store.reduced: width}
            ),
            "cute_lane_layouts": _seq_config_list(
                spec.cute_lane_layouts,
                {store.contiguous: "blocked", store.reduced: "strided"},
            ),
            "cute_reduction_reloads": _seq_config_list(
                spec.cute_reduction_reloads, {loop.block_id: reload}
            ),
            "cute_grid_lane_jam": True,
        }
        if spec.cute_proven_bounds_enabled and row % chunk:
            values["cute_proven_bounds"] = True
        return Config.from_dict(values)

    @classmethod
    def _gathered_stores(
        cls, env: CompileEnvironment, device_ir: DeviceIR
    ) -> list[GatheredTransposedStore]:
        """Gathered-load transposed stores whose blocks are tiled, threaded,
        vectorized, ordered by one loop, and eligible under ``_layout_holds``."""
        spec = env.config_spec
        tiled = (
            set(spec.block_sizes.valid_block_ids())
            & set(spec.num_threads.valid_block_ids())
            & set(spec.cute_vector_widths.valid_block_ids())
        )
        ordered = [set(item.block_ids) for item in spec.loop_orders]
        return [
            store
            for store in gathered_transposed_stores(env, device_ir)
            if (blocks := {store.other, store.contiguous, *store.batch}) <= tiled
            and blocks in ordered
            and cls._layout_holds(spec, blocks)
        ]

    # Store-staging shapes for gathered/windowed loads feeding a transposed
    # store (``_gathered_staged_store_seeds``):
    # ``(store_block, load_threads, load_bytes)``.
    GATHERED_STAGED_STORE_SHAPES = (
        (32, 4, 32),
        (32, 8, 32),
        (32, 8, 16),
        (16, 8, 32),
        (16, 16, 16),
    )

    # Linear 1D store-staging shapes (``cute_staged_store=True``) for gathered
    # loads contiguous along ``store.other`` feeding a narrow/odd-inner-dim
    # store (``2 <= store_extent < 16``, e.g. sliding-window unfolds with
    # kernel size 7 or 9): ``(want_load_block, want_store_threads,
    # want_load_bytes)``.  On a synthetic [32, 384, 256, 9] bf16 1D unfold on
    # H100, these shapes run in 33.6-34.8 us (95% of memcpy bandwidth), versus
    # 50.2 us for flattened scalar gathers (1.49x speedup) and 39.3 us for
    # stock Inductor (1.17x).
    GATHERED_LINEAR_STAGED_STORE_SHAPES = (
        (512, 1, 32),
        (512, 2, 32),
        (256, 2, 32),
        (256, 4, 32),
        (256, 1, 16),
        (256, 2, 16),
        (128, 4, 32),
        (128, 2, 16),
        (128, 4, 16),
        (64, 4, 16),
    )
    GATHERED_LINEAR_STAGED_STORE_MAX_SEEDS = 5

    @classmethod
    def _gathered_linear_staged_store_seeds(
        cls,
        env: CompileEnvironment,
        device_ir: DeviceIR,
        store: GatheredTransposedStore,
    ) -> list[Config]:
        """Seed 1D linear SMEM store staging (``cute_staged_store=True``) for
        gathered/windowed loads contiguous along ``store.other`` feeding a
        narrow/odd inner store dim (``2 <= store_extent < 16``) where 2D
        swizzled staging cannot fire, while ``cute_lane_gather_store_sites``
        exposes ``cute_staged_store`` and ``load_block * store_extent`` fills
        whole 16-byte coalesced store packets."""
        spec = env.config_spec
        host_function = device_ir.host_function
        store_dtype = store.tensor.dtype
        if (
            host_function is None
            or not spec.supports_config_key("cute_staged_store")
            or not spec.cute_lane_gather_store_sites
            or store_dtype not in _CUTE_VECTOR_DTYPES
        ):
            return []
        output, source = store.tensor, store.load_tensor
        if not base_aligned_for_seed(env, output, PACKET_BYTES):
            return []
        tensors = {id(output): output}
        if source in host_function.tensor_to_origin:
            tensors[id(source)] = source
        apart = tensor_pairs_with_proven_disjoint_storage(
            env, tensors, allow_unbound=True, views_of=device_ir
        )
        if output is source or (
            id(source) in tensors and frozenset((id(output), id(source))) not in apart
        ):
            return []
        store_dim = {block: dim for dim, block in enumerate(store.blocks)}
        extents = {
            block: cast("int", output.shape[dim]) for block, dim in store_dim.items()
        }
        if any(
            env.block_sizes[block].size != extent for block, extent in extents.items()
        ):
            return []
        store_itemsize = store_dtype.itemsize
        store_extent = extents[store.contiguous]
        load_extent = extents[store.other]
        if not (2 <= store_extent < 16):
            return []
        store_block = cls._block_size(
            spec, store.contiguous, 1 << (store_extent - 1).bit_length()
        )
        if store_block < store_extent:
            return []
        load_packets: dict[int, int] = {}
        for cand_bytes in (32, 16):
            pkt = cls._packet(
                env,
                device_ir,
                source,
                store.load_lane_dim,
                store.other,
                cand_bytes,
                store.load_masked,
                store.load_shifted,
            )
            if pkt is not None and pkt >= 2:
                load_packets[cand_bytes] = pkt
        if not load_packets:
            return []
        source_reach = sum(
            (sz - 1) * st
            for sz, st in zip(source.size(), source.stride(), strict=True)
            if isinstance(sz, int) and isinstance(st, int) and sz > 0
        )
        # Largest power-of-2 divisor of `load_extent` so each CTA covers a
        # complete unmasked slice `[load_block, store_extent]` without tail
        # holes in the 1D staged store buffer.
        max_aligned_load = load_extent & -load_extent
        blocks = {store.other, store.contiguous, *store.batch}
        orders: dict[int, list[int]] = {}
        for item in spec.loop_orders:
            if set(item.block_ids) == blocks:
                ordered_blocks = [*store.batch, store.contiguous, store.other]
                order = [item.block_ids.index(b) for b in ordered_blocks]
                if order != list(range(len(item.block_ids))):
                    orders[item.block_id] = order
        results: list[Config] = []
        for (
            want_load_block,
            want_store_threads,
            want_load_bytes,
        ) in cls.GATHERED_LINEAR_STAGED_STORE_SHAPES:
            load_packet = load_packets.get(want_load_bytes)
            if load_packet is None:
                continue
            target_load = min(want_load_block, max_aligned_load)
            load_block = cls._block_size(spec, store.other, target_load)
            if (
                load_block > load_extent
                or load_extent % load_block != 0
                or load_block % load_packet != 0
            ):
                continue
            load_threads = load_block // load_packet
            store_threads = min(store_block, want_store_threads)
            cta_threads = load_threads * store_threads
            if (
                load_threads < 1
                or cta_threads < 32
                or cta_threads > cls.SEED_CTA_THREADS
            ):
                continue
            sizes = cls._default_block_sizes(spec)
            sizes.update({store.contiguous: store_block, store.other: load_block})
            threads: dict[int, int] = {
                store.contiguous: store_threads,
                store.other: load_threads,
            }
            for block_id in store.batch:
                sizes[block_id] = max(
                    1, spec.block_sizes.block_id_lookup(block_id).min_size
                )
                threads[block_id] = 1
            counts = {block: -(-extents[block] // sizes[block]) for block in store_dim}
            if store.batch and not grid_admitted(math.prod(counts.values())):
                for block_id in store.batch:
                    sizes[block_id] = cls._block_size(spec, block_id, 1)
                counts = {
                    block: -(-extents[block] // sizes[block]) for block in store_dim
                }
            if not grid_admitted(math.prod(counts.values())):
                continue
            elements = functools.reduce(
                np.add.outer,
                [
                    np.arange(min(sizes[block], extents[block])) * output.stride(dim)
                    for block, dim in store_dim.items()
                ],
            )
            origins = [
                np.arange(counts[block]) * (sizes[block] * output.stride(dim))
                for block, dim in store_dim.items()
            ]
            output_reach = sum(
                (counts[block] * sizes[block] - 1) * output.stride(dim)
                for block, dim in store_dim.items()
            )
            if (
                span_layout(
                    elements.ravel(),
                    origins,
                    [output_reach, source_reach],
                    itemsize=store_itemsize,
                    smem_budget=static_smem_budget() // 2,
                )
                is None
            ):
                continue
            values: dict[str, object] = {
                "block_sizes": _seq_config_list(spec.block_sizes, sizes),
                "num_threads": _seq_config_list(spec.num_threads, threads),
                "cute_vector_widths": _seq_config_list(
                    spec.cute_vector_widths,
                    dict.fromkeys(blocks, 1) | {store.other: load_packet},
                ),
                "cute_lane_layouts": _seq_config_list(
                    spec.cute_lane_layouts, dict.fromkeys(blocks, "blocked")
                ),
                "cute_staged_store": True,
            }
            if orders:
                values["loop_orders"] = _seq_config_list(spec.loop_orders, orders)
            cfg = Config.from_dict(values)
            if cfg not in results:
                results.append(cfg)
                if len(results) >= cls.GATHERED_LINEAR_STAGED_STORE_MAX_SEEDS:
                    break
        return results

    @classmethod
    def _gathered_staged_store_seeds(
        cls,
        env: CompileEnvironment,
        device_ir: DeviceIR,
        store: GatheredTransposedStore,
    ) -> list[Config]:
        """Seed ``cute_staged_load=True`` 2D swizzled store staging for
        gathered/windowed loads contiguous along ``store.other`` feeding a
        transposed store contiguous along ``store.contiguous`` (e.g.
        channels-last max-pool writing channels-first), 1D linear
        ``cute_staged_store=True`` staging when the store's inner dim is narrow
        (``2 <= store_extent < 16``), or unstaged wide-store load-packet seeds
        when ``store_extent > 32`` and ``flush_width`` is ``None``."""
        spec = env.config_spec
        store_dtype = store.tensor.dtype
        if store_dtype not in _CUTE_VECTOR_DTYPES:
            return []
        store_extent = env.block_sizes[store.contiguous].size
        if isinstance(store_extent, int) and 2 <= store_extent < 16:
            return cls._gathered_linear_staged_store_seeds(env, device_ir, store)
        store_itemsize = store_dtype.itemsize
        # The kernels that pass here and have a batch dim are keyed on the SM count
        # (``register_facts``).
        if not isinstance(store_extent, int) or store_extent < 16:
            return []
        flush_width = cls._staged_store_flush_width(env, device_ir, store)
        if flush_width is None:
            return cls._gathered_wide_store_load_packet_seeds(env, device_ir, store)
        if (
            not spec.supports_config_key("cute_staged_load")
            or not spec.cute_transposed_load_sites
        ):
            return []
        load_packets: dict[int, int] = {}
        for cand_bytes in (32, 16):
            pkt = cls._packet(
                env,
                device_ir,
                store.load_tensor,
                store.load_lane_dim,
                store.other,
                cand_bytes,
                store.load_masked,
                store.load_shifted,
            )
            if pkt is not None and pkt >= 2:
                load_packets[cand_bytes] = pkt
        if not load_packets:
            return []
        blocks = {store.other, store.contiguous, *store.batch}
        orders: dict[int, list[int]] = {}
        for item in spec.loop_orders:
            if set(item.block_ids) == blocks:
                # Batch tiles outermost, store-contiguous tile next,
                # load-contiguous tile innermost so gathered loads vectorize
                # into 16B/32B packets (``stage_cta_loads`` then orders thread
                # axes and CTAs for coalesced loads and swizzles ``_cta_store``).
                ordered_blocks = [*store.batch, store.contiguous, store.other]
                order = [item.block_ids.index(b) for b in ordered_blocks]
                if order != list(range(len(item.block_ids))):
                    orders[item.block_id] = order
        results: list[Config] = []
        for (
            want_store_block,
            want_load_threads,
            want_load_bytes,
        ) in cls.GATHERED_STAGED_STORE_SHAPES:
            load_packet = load_packets.get(want_load_bytes)
            if load_packet is None or want_store_block > store_extent:
                continue
            store_block = cls._block_size(spec, store.contiguous, want_store_block)
            if store_block > store_extent or store_block % flush_width:
                continue
            load_block = cls._block_size(
                spec, store.other, want_load_threads * load_packet
            )
            if load_block % load_packet:
                continue
            planned = cls._staged_store_seed_values(
                spec, store, blocks, store_block, load_block, load_packet, orders
            )
            if planned is None:
                continue
            sizes, values = planned
            cfg = Config.from_dict(values)
            if cfg not in results:
                results.append(cfg)
            # When the single-batch SMEM image is small (<= 4 KiB, e.g. 64x16
            # bf16 = 2 KiB = one packet per thread), also seed multi-batch CTAs
            # that loop over 4 or 8 batch slices in one larger SMEM image with
            # a single barrier, avoiding tiny-CTA sync overhead while keeping
            # the grid >= 2 waves across SMs.
            single_smem = store_block * load_block * store_itemsize
            if store.batch and single_smem <= 4096:
                inner_batch = store.batch[-1]
                batch_spec = spec.block_sizes.block_id_lookup(inner_batch)
                batch_frag = batch_spec._fragment(spec)
                batch_extent = batch_spec.size_hint
                # 128 SMs without a device to ask
                min_grid = (_device_num_sm(env) or 128) * 2
                for want_batch in (4, 8):
                    if (
                        want_batch <= sizes[inner_batch]
                        or want_batch > batch_extent
                        or batch_extent % want_batch != 0
                        or not max(1, batch_spec.min_size)
                        <= want_batch
                        <= batch_frag.high
                        or single_smem * want_batch > static_smem_budget() // 2
                    ):
                        continue
                    mb_sizes = dict(sizes)
                    mb_sizes[inner_batch] = want_batch
                    mb_grid = math.prod(
                        -(-spec.block_sizes.block_id_lookup(b).size_hint // mb_sizes[b])
                        for b in blocks
                    )
                    if mb_grid < min_grid or not grid_admitted(mb_grid):
                        continue
                    mb_values = dict(values)
                    mb_values["block_sizes"] = _seq_config_list(
                        spec.block_sizes, mb_sizes
                    )
                    mb_cfg = Config.from_dict(mb_values)
                    if mb_cfg not in results:
                        results.append(mb_cfg)
        return results

    @classmethod
    def _wide_store_load_packet_seed(
        cls,
        spec: ConfigSpec,
        store: BatchedLayoutStore | GatheredTransposedStore,
        load_packet: int,
        *,
        budget_batch: bool,
        predicated: bool = False,
    ) -> Config | None:
        """Build one unstaged wide-store (64 store threads = 128B coalesced
        scalar stores) load-packet config for a transposed store whose
        contiguous store dim exceeds one warp (``> 32``) and takes no >=8B
        packet.  ``budget_batch=True`` sizes batch blocks up to the remaining
        CTA thread budget (batched layout stores); ``budget_batch=False`` keeps
        batch blocks at ``min_size`` so gathered CTAs do not straddle slice or
        branch boundaries."""
        load_block = cls._block_size(spec, store.other, 2 * load_packet)
        store_block = cls._block_size(spec, store.contiguous, 64)
        if load_block % load_packet or store_block < 64:
            return None
        load_threads = load_block // load_packet
        lane_threads = load_threads * store_block
        if load_threads < 1 or lane_threads > cls.WIDE_LOAD_CTA_THREADS:
            return None
        blocks = {store.other, store.contiguous, *store.batch}
        orders: dict[int, list[int]] = {}
        for item in spec.loop_orders:
            if set(item.block_ids) == blocks:
                lead = [
                    item.block_ids.index(store.contiguous),
                    item.block_ids.index(store.other),
                ]
                orders[item.block_id] = [
                    *lead,
                    *(i for i in range(len(item.block_ids)) if i not in lead),
                ]
        if not orders:
            return None
        sizes = cls._default_block_sizes(spec)
        sizes.update({store.contiguous: store_block, store.other: load_block})
        threads: dict[int, int] = {
            store.contiguous: store_block,
            store.other: load_threads,
        }
        if budget_batch:
            budget = max(1, cls.WIDE_LOAD_CTA_THREADS // lane_threads)
            for block_id in reversed(store.batch):
                item = spec.block_sizes.block_id_lookup(block_id)
                frag = item._fragment(spec)
                min_b = max(1, item.min_size)
                want_b = max(min_b, min(budget, frag.high, item.size_hint))
                b_size = 1 << (want_b.bit_length() - 1)
                sizes[block_id] = b_size
                threads[block_id] = max(1, min(b_size, budget))
                budget = max(1, budget // threads[block_id])
        else:
            for block_id in store.batch:
                sizes[block_id] = max(
                    1, spec.block_sizes.block_id_lookup(block_id).min_size
                )
                threads[block_id] = 1
        values: dict[str, object] = {
            "block_sizes": _seq_config_list(spec.block_sizes, sizes),
            "num_threads": _seq_config_list(spec.num_threads, threads),
            "cute_vector_widths": _seq_config_list(
                spec.cute_vector_widths,
                dict.fromkeys(blocks, 1) | {store.other: load_packet},
            ),
            "cute_lane_layouts": _seq_config_list(
                spec.cute_lane_layouts, dict.fromkeys(blocks, "blocked")
            ),
            "loop_orders": _seq_config_list(spec.loop_orders, orders),
        }
        if predicated:
            if guarded_lanes_offered(spec):
                values["cute_guarded_lanes"] = True
            if predicated_element_loads_offered(spec):
                values["cute_predicated_element_loads"] = True
        if spec.supports_config_key("cute_store_policy"):
            values["cute_store_policy"] = "default"
        return Config.from_dict(values)

    @classmethod
    def _gathered_wide_store_load_packet_seeds(
        cls,
        env: CompileEnvironment,
        device_ir: DeviceIR,
        store: GatheredTransposedStore,
    ) -> list[Config]:
        """Seed unstaged wide-store load-packet configs for a gathered
        transposed store whose contiguous store dim exceeds one warp
        (``store_extent > 32``) and takes no >=8B packet (e.g. odd 49-element
        spatial rows fed by 128-element contiguous loads).

        Placing 64 threads along ``store.contiguous`` (thread axis 0) coalesces
        the scalar stores into 128-byte runs while vectorizing the gathered
        loads along ``store.other`` into 16B/32B packets (e.g.
        ``cute.arch.load(in0.iterator + ..., ir.VectorType.get([8], Uint16))``)
        with unit batch blocks so CTAs do not straddle slice or branch
        boundaries; without this seed, ``_gathered_staged_store_seeds`` returns
        no config when ``flush_width`` is ``None`` and the search falls back to
        scalar uncoalesced loads.
        """
        spec = env.config_spec
        store_extent = env.block_sizes[store.contiguous].size
        if not isinstance(store_extent, int) or store_extent <= 32:
            return []
        has_masked_load = any(
            node.op == "call_function"
            and node.target is lang_mem_ops.load
            and len(node.args) >= 3
            and node.args[2] is not None
            and node.args[2] is not True
            for graph_info in device_ir.graphs
            for node in graph_info.graph.nodes
        )
        results: list[Config] = []
        for cand_bytes in (16, 32):
            load_packet = cls._packet(
                env,
                device_ir,
                store.load_tensor,
                store.load_lane_dim,
                store.other,
                cand_bytes,
                store.load_masked,
                store.load_shifted,
            )
            if load_packet is None or load_packet < 2:
                continue
            cfg = cls._wide_store_load_packet_seed(
                spec,
                store,
                load_packet,
                budget_batch=False,
                predicated=has_masked_load,
            )
            if cfg is not None and cfg not in results:
                results.append(cfg)
        return results

    @classmethod
    def _permuted_inner_stores(
        cls, env: CompileEnvironment, device_ir: DeviceIR
    ) -> list[PermutedInnerStore]:
        """4D+ same-inner-dim permuted stores whose blocks are tiled, threaded,
        vectorized, ordered by one loop, and eligible under ``_layout_holds``."""
        spec = env.config_spec
        tiled = (
            set(spec.block_sizes.valid_block_ids())
            & set(spec.num_threads.valid_block_ids())
            & set(spec.cute_vector_widths.valid_block_ids())
        )
        ordered = [set(item.block_ids) for item in spec.loop_orders]
        return [
            store
            for store in permuted_inner_stores(env, device_ir)
            if (blocks := {store.inner, store.store_mid, store.load_mid, *store.batch})
            <= tiled
            and blocks in ordered
            and cls._layout_holds(spec, blocks)
        ]

    # 2D mid-axis tile shapes ``(load_mid_block, store_mid_block)`` for 4D+
    # permuted same-inner-dim copies (``[B, H, S, D] <-> [B, S, H, D]``).
    PERMUTED_INNER_SHAPES = ((8, 8), (8, 4), (4, 8))

    @classmethod
    def _permuted_inner_seeds(
        cls,
        env: CompileEnvironment,
        device_ir: DeviceIR,
        store: PermutedInnerStore,
    ) -> list[Config]:
        """Seed 2D ``(load_mid, store_mid)`` tiles with unit batch and wide
        inner-dim packets so both load and store access contiguous multi-vector
        blocks instead of striding across outer batch gaps."""
        spec = env.config_spec
        if store.tensor.dtype not in _CUTE_VECTOR_DTYPES:
            return []
        inner_extent = env.block_sizes[store.inner].size
        lm_extent = env.block_sizes[store.load_mid].size
        sm_extent = env.block_sizes[store.store_mid].size
        if not (
            isinstance(inner_extent, int)
            and isinstance(lm_extent, int)
            and isinstance(sm_extent, int)
        ):
            return []
        packet: int | None = None
        for cand_bytes in (32, 16):
            pkt = cls._packet(
                env,
                device_ir,
                store.load_tensor,
                store.load_lane_dim,
                store.inner,
                cand_bytes,
                store.load_masked,
                store.load_shifted,
            )
            if (
                pkt is not None
                and pkt >= 2
                and _packet_layout_aligned(env, store.tensor, store.lane_dim, pkt)
            ):
                packet = pkt
                break
        if packet is None:
            return []
        inner_block = cls._block_size(spec, store.inner, min(inner_extent, 64))
        if inner_block < packet or inner_block % packet:
            return []
        inner_threads = max(1, inner_block // packet)
        blocks = {store.inner, store.store_mid, store.load_mid, *store.batch}
        orders: dict[int, list[int]] = {}
        for item in spec.loop_orders:
            if set(item.block_ids) == blocks:
                ordered_blocks = [
                    *store.batch,
                    store.inner,
                    store.load_mid,
                    store.store_mid,
                ]
                order = [item.block_ids.index(b) for b in ordered_blocks]
                if order != list(range(len(item.block_ids))):
                    orders[item.block_id] = order
        lm_cap = 1 << (max(1, lm_extent) - 1).bit_length()
        sm_cap = 1 << (max(1, sm_extent) - 1).bit_length()
        results: list[Config] = []
        for want_lm, want_sm in cls.PERMUTED_INNER_SHAPES:
            lm_block = cls._block_size(spec, store.load_mid, min(lm_cap, want_lm))
            sm_block = cls._block_size(spec, store.store_mid, min(sm_cap, want_sm))
            cta_threads = lm_block * sm_block * inner_threads
            if cta_threads < 32 or cta_threads > cls.SEED_CTA_THREADS:
                continue
            sizes = cls._default_block_sizes(spec)
            sizes.update(
                {
                    store.inner: inner_block,
                    store.load_mid: lm_block,
                    store.store_mid: sm_block,
                }
            )
            threads: dict[int, int] = {
                store.inner: inner_threads,
                store.load_mid: lm_block,
                store.store_mid: sm_block,
            }
            for block_id in store.batch:
                sizes[block_id] = max(
                    1, spec.block_sizes.block_id_lookup(block_id).min_size
                )
                threads[block_id] = 1
            values: dict[str, object] = {
                "block_sizes": _seq_config_list(spec.block_sizes, sizes),
                "num_threads": _seq_config_list(spec.num_threads, threads),
                "cute_vector_widths": _seq_config_list(
                    spec.cute_vector_widths,
                    dict.fromkeys(blocks, 1) | {store.inner: packet},
                ),
                "cute_lane_layouts": _seq_config_list(
                    spec.cute_lane_layouts, dict.fromkeys(blocks, "blocked")
                ),
            }
            if orders:
                values["loop_orders"] = _seq_config_list(spec.loop_orders, orders)
            cfg = Config.from_dict(values)
            if cfg not in results:
                results.append(cfg)
        return results

    @classmethod
    def _layout_holds(cls, spec: ConfigSpec, blocks: set[int]) -> bool:
        """Whether a config that gives the tiles ``blocks`` a seed's threads
        and packets renders that layout, by the kernel's structure: the
        admission of the seeds whose packets a proof admits (``_packet``),
        the batched ones and ``_load_packet_seed``'s.

        - The kernel is pointwise (``pointwise_facts``).  Beside a reduction
          of the tile's lanes such a config does not render.  The rule is
          wider than that on purpose: a kernel with an accumulator, a scan,
          an atomic or inline code is not pointwise either and was not
          measured (a tile-wide atomic beside the copy keeps the layouts).
        - ``blocks`` are the only blocks with threads.  A reduction dim or
          the untiled dim of ``y[tile, :]`` takes thread axis 0 (a batched
          seed's CTA grows to 1024 threads, and the two packet threads of
          ``LOAD_PACKET_SHAPE`` are left axis 1); beside another root
          loop's 16 threads the packets of a tile of two or four threads
          render as scalar lanes.
        - The kernel stores into no tensor it loads.  The code generator
          refuses a tensor loaded as packets and stored transposed in one
          lane loop, whichever load or store of the kernel that is; a
          store of the elements just loaded renders the layout and is
          declined with it on purpose, as no in-place kernel was measured.
        """
        return (
            bool(spec.pointwise_facts)
            and set(spec.num_threads.valid_block_ids()) == blocks
            and not cls._stores_into_a_loaded_tensor(spec)
        )

    @staticmethod
    def _stores_into_a_loaded_tensor(spec: ConfigSpec) -> bool:
        """Whether the kernel stores into a tensor it loads, by the names
        of the tensors its loads and stores access."""
        names: dict[str, set[str | None]] = {"load": set(), "store": set()}
        for fact in spec.memory_op_facts:
            names[fact.kind].add(fact.tensor_name)
        return not names["load"].isdisjoint(names["store"])

    @staticmethod
    def _block_size(spec: ConfigSpec, block_id: int, want: int) -> int:
        """The power of two nearest below ``want`` clamped to the sizes the
        search gives the block."""
        fragment = spec.block_sizes.block_id_lookup(block_id)._fragment(spec)
        value = max(fragment.low, min(fragment.high, want))
        return 1 << (value.bit_length() - 1)

    @staticmethod
    def _other_tile_first(spec: ConfigSpec, store: TransposedStore) -> list[object]:
        """The loop orders with the store's other tile first: thread axis 0
        runs along it (``_stores`` keeps the stores one loop order covers)."""
        blocks = {store.other, store.contiguous}
        orders = {}
        for item in spec.loop_orders:
            if set(item.block_ids) == blocks:
                first = item.block_ids.index(store.other)
                orders[item.block_id] = [first, 1 - first]
        return _seq_config_list(spec.loop_orders, orders)

    @staticmethod
    def _default_block_sizes(spec: ConfigSpec) -> dict[int, int]:
        """The default size of every block the config tiles."""
        return {
            block_id: cast(
                "int",
                spec.block_sizes.block_id_lookup(block_id)._fragment(spec).default(),
            )
            for block_id in spec.block_sizes.valid_block_ids()
        }

    @classmethod
    def _batched_seed(
        cls,
        env: CompileEnvironment,
        device_ir: DeviceIR,
        store: BatchedLayoutStore,
        stored: bool,
        packet_threads: int,
        packet_bytes: int,
        element_threads: int,
    ) -> Config | None:
        """The seed of one of ``BATCHED_STORE_SHAPES`` (``stored``: the
        packets are the store's) or ``BATCHED_LOAD_SHAPES`` (the load's), or
        None where the lowering would not take its packets as packets
        (``_packet``).  A tile shorter than the packet, or one whose
        smallest block needs more threads than the CTA has, gets no seed
        either, and neither does a batch tile whose smallest block needs
        more threads than the packet and element tiles leave the CTA: its
        lanes would run in a loop of their own, and the packets with them."""
        spec = env.config_spec
        if stored:
            packet_tile, element_tile = store.contiguous, store.other
            tensor, lane_dim = store.tensor, store.lane_dim
            masked = store.masked
            shifted = store.shifted
        else:
            packet_tile, element_tile = store.other, store.contiguous
            tensor, lane_dim = store.load_tensor, store.load_lane_dim
            masked = store.load_masked
            shifted = store.load_shifted
        packet = cls._packet(
            env, device_ir, tensor, lane_dim, packet_tile, packet_bytes, masked, shifted
        )
        if packet is None or (
            stored
            and store.flat_row_shift_gcd is not None
            and store.flat_row_shift_gcd % packet != 0
        ):
            return None
        # A larger smallest block takes more threads: every thread keeps one
        # packet of the one tile and one element of the other.
        rows = cls._block_size(spec, packet_tile, packet_threads * packet)
        columns = cls._block_size(spec, element_tile, element_threads)
        lane_threads = rows // packet * columns
        if rows % packet or lane_threads > cls.SEED_CTA_THREADS:
            return None
        # A size for every block: a block size has no default for
        # ``_seq_config_list`` to fill in.
        sizes = cls._default_block_sizes(spec)
        sizes.update({element_tile: columns, packet_tile: rows})
        threads = {element_tile: columns, packet_tile: rows // packet}
        budget = cls.SEED_CTA_THREADS // lane_threads
        for block_id in store.batch:
            # The smallest block the search gives a batch tile, a thread per
            # element.  With fewer threads than elements the tile's lanes
            # run in a loop inside the vector loop, where the lowering loads
            # and stores them one by one.
            sizes[block_id] = cls._block_size(spec, block_id, 1)
            if sizes[block_id] > budget:
                return None
            threads[block_id] = sizes[block_id]
            budget //= sizes[block_id]
        blocks = {store.other, store.contiguous, *store.batch}
        orders = {}
        for item in spec.loop_orders:
            if set(item.block_ids) == blocks:
                # Thread axis 0 runs along the store's contiguous tile, axis 1
                # along the load's, the batch tiles after them.
                lead = [
                    item.block_ids.index(store.contiguous),
                    item.block_ids.index(store.other),
                ]
                orders[item.block_id] = [
                    *lead,
                    *(i for i in range(len(item.block_ids)) if i not in lead),
                ]
        values: dict[str, object] = {
            "block_sizes": _seq_config_list(spec.block_sizes, sizes),
            "num_threads": _seq_config_list(spec.num_threads, threads),
            "cute_vector_widths": _seq_config_list(
                spec.cute_vector_widths,
                dict.fromkeys(blocks, 1) | {packet_tile: packet},
            ),
            "cute_lane_layouts": _seq_config_list(
                spec.cute_lane_layouts, dict.fromkeys(blocks, "blocked")
            ),
            "loop_orders": _seq_config_list(spec.loop_orders, orders),
        }
        if spec.supports_config_key("cute_store_policy"):
            values["cute_store_policy"] = "default"
        seed = Config.from_dict(values)
        return seed if stored else cls._loads_first(spec, seed, packet_tile, packet)

    # The most values that a thread holds, beside one packet, for ``_loads_first``. On a
    # B200 the fastest seed of a sum of up to 8 bf16 tensors gained (7 * 16 values), and
    # that of 9 lost. (Of 6 and of 8 tensors one of two tiles was slower.)
    MAX_LOADS_FIRST = 112

    @classmethod
    def _loads_first(
        cls, spec: ConfigSpec, seed: Config, tile: int, packet: int, lanes: int = 1
    ) -> Config:
        """``seed``, whose threads take ``lanes`` packets of ``packet`` elements along
        ``tile``, with all loads of a thread ahead of its first store.  In

            out[z, y, x] = a[z, y, x] + b[z, y, x]  # a is stored as [z, x, y]

        a thread with the packet ``a[z, y : y + 16, x]`` loads 16 values of ``b``, each
        behind the store of the y before it.  ``cute_lane_unroll`` issues all 17 loads
        first.  (Of several packets it takes two at a time.  For one packet any factor
        above 1 does the same.)

        Beside a load like ``b`` every load counts but the packet: a tensor that is
        stored like ``a`` may not start at a multiple of it, and ``c[z, ids[y], x]`` is
        another value for each y.

        The seed opens no knob (``cute_loads_first_seeds``): a kernel has it at the
        extents that a packet fits, and ``autotune_multi`` needs one search space for all
        of them.  A search keeps the setting where it changes other ones, and can go back
        to 1."""
        reads = [
            _reads_packets(fact, tile)
            for fact in spec.memory_op_facts
            if fact.kind == "load"
        ]
        unroll = _CUTE_LANE_UNROLL_CHOICES[1]
        held = (len(reads) - 1) * packet * min(lanes, unroll)
        if None not in reads or held > cls.MAX_LOADS_FIRST:
            return seed
        # Not for a thread that has several elements of another tile, too, as it would
        # hold the values for all of them. It has them under a smallest block above its
        # threads, and in a fourth tile with threads: a launch has three axes for them.
        axes = 0
        for block_id in spec.num_threads.valid_block_ids():
            size = spec.block_sizes.config_get(seed.block_sizes, block_id)
            threads = spec.num_threads.config_get(seed.num_threads, block_id)
            assert size is not None and threads is not None
            axes += threads > 1
            if block_id != tile and 0 < threads < size:
                return seed
        if axes > len(MAX_THREAD_BLOCK_DIMS):
            return seed
        seed = Config.from_dict({**seed.config, "cute_lane_unroll": unroll})
        spec.cute_loads_first_seeds.append(seed)
        return seed

    # Register-transpose packet budget (bytes per thread across the hoisted
    # V_store x V_load micro-tile) and target CTA thread counts for 2D vector
    # configs lowered by ``hoist_transposed_vector_loads``.
    REGISTER_TRANSPOSE_MAX_BYTES = 256
    REGISTER_TRANSPOSE_CTA_THREADS = (32, 64)
    REGISTER_TRANSPOSE_MAX_STORE_THREADS = 16
    WIDE_LOAD_CTA_THREADS = 256

    @classmethod
    def _register_transpose_seeds(
        cls,
        env: CompileEnvironment,
        device_ir: DeviceIR,
        store: BatchedLayoutStore,
        traced: bool = False,
    ) -> list[Config]:
        """Seed 2D register-tile transposes (both load and store axes vectorized)
        when both contiguous dims take aligned packets without shared memory,
        or a 64-thread wide-store load-packet seed when the store dim is > 32
        and takes no >=8B packet (e.g. odd 49-element spatial rows).

        ``hoist_transposed_vector_loads`` hoists ``V_store`` wide loads of width
        ``V_load`` along the outer load-contiguous tile (thread axis 0) and
        packs ``V_load`` vector stores of width ``V_store`` along the inner
        store-contiguous tile (thread axis 1).  Sizing ``load_threads`` to 64B
        (2 threads of 32B loads) leaves 16 store threads in the same 32-thread
        warp, coalescing both 64B load sectors and 128B full-line stores with
        zero SMEM and zero barriers (6.91 vs 8.16 us for Triton on GB300).

        ``traced``: where every launch has the tensors at the addresses of the trace
        (``addresses_are_traced``) and all of them are alike (``_alike``), integers take
        these packets too, and loads whose rows are whole packets of 8 bytes only.  Such
        loads get two more shapes,

            8 loads by 2 stores of the widest packet, on 32 threads,
            4 loads by 4 stores of 8 bytes, on 64 threads,

        and a kernel that loads several tensors of one item size in wider packets gets
        the second one with loads of 16 bytes, on 32 threads.  The wide-store seed is
        not among these.
        """
        spec = env.config_spec
        if traced and not all(
            cls._alike(env, device_ir, store, kind) for kind in ("load", "store")
        ):
            return []
        dtypes: Container[torch.dtype] = (
            _CUTE_VECTOR_UNROLL_DTYPES if traced else _CUTE_VECTOR_DTYPES
        )
        load_packet: int | None = None
        load_bytes = 0
        for candidate_bytes in (32, 16, 8) if traced else (32, 16):
            pkt = cls._packet(
                env,
                device_ir,
                store.load_tensor,
                store.load_lane_dim,
                store.other,
                candidate_bytes,
                store.load_masked,
                store.load_shifted,
                dtypes,
            )
            if pkt is not None and pkt >= 2:
                load_packet = pkt
                load_bytes = candidate_bytes
                break
        if load_packet is None:
            return []
        store_packet: int | None = None
        for candidate_bytes in (16, 8):
            pkt = cls._packet(
                env,
                device_ir,
                store.tensor,
                store.lane_dim,
                store.contiguous,
                candidate_bytes,
                store.masked,
                store.shifted,
                dtypes,
            )
            if (
                pkt is not None
                and pkt >= 2
                and (
                    store.flat_row_shift_gcd is None
                    or store.flat_row_shift_gcd % pkt == 0
                )
            ):
                store_packet = pkt
                break
        if store_packet is None:
            # Store takes no >=8B packet (e.g. odd 49-element rows): when its
            # contiguous tile exceeds one warp (32), plant a 256-thread-capped
            # wide-store (64 threads = 128B scalar stores) load-packet seed
            # with batch block capped to thread budget (no serial batch loop).
            # (Not for the packets that ``traced`` adds: copies of integers and of
            # 60 bf16 along y ran at 0.68x to 1.07x the best tile through shared memory.)
            store_extent = spec.block_sizes.block_id_lookup(store.contiguous).size_hint
            if store_extent <= 32 or traced:
                return []
            cfg = cls._wide_store_load_packet_seed(
                spec, store, load_packet, budget_batch=True
            )
            if cfg is None:
                return []
            return [cls._loads_first(spec, cfg, store.other, load_packet)]
        if load_packet * store_packet * store.load_tensor.dtype.itemsize > (
            cls.REGISTER_TRANSPOSE_MAX_BYTES
        ):
            return []

        blocks = {store.other, store.contiguous, *store.batch}
        orders = {}
        for item in spec.loop_orders:
            if set(item.block_ids) == blocks:
                # Load's contiguous tile outermost (thread axis 0 / outer V-loop),
                # store's contiguous tile next (thread axis 1 / inner V-loop),
                # batch tiles after.
                lead = [
                    item.block_ids.index(store.other),
                    item.block_ids.index(store.contiguous),
                ]
                orders[item.block_id] = [
                    *lead,
                    *(i for i in range(len(item.block_ids)) if i not in lead),
                ]
        if not orders:
            return []

        results: list[Config] = []

        def _append_reg2d_seed(
            cand_load_packet: int,
            cand_load_bytes: int,
            load_line_bytes: int,
            target_threads: int,
            store_packet: int = store_packet,
            most_store_threads: int = cls.REGISTER_TRANSPOSE_MAX_STORE_THREADS,
        ) -> None:
            want_load_threads = max(1, load_line_bytes // cand_load_bytes)
            load_block = cls._block_size(
                spec, store.other, want_load_threads * cand_load_packet
            )
            if load_block % cand_load_packet:
                return
            load_threads = load_block // cand_load_packet
            if load_threads < 1:
                return
            want_store_threads = max(
                1,
                min(target_threads // load_threads, most_store_threads),
            )
            store_block = cls._block_size(
                spec, store.contiguous, want_store_threads * store_packet
            )
            if store_block % store_packet:
                return
            store_threads = store_block // store_packet
            lane_threads = load_threads * store_threads
            if lane_threads < 1 or lane_threads > cls.SEED_CTA_THREADS:
                return
            sizes = cls._default_block_sizes(spec)
            sizes.update({store.other: load_block, store.contiguous: store_block})
            threads = {store.other: load_threads, store.contiguous: store_threads}
            # Put any remaining threads of the target CTA budget on batch tiles
            # (e.g. 4D [16, 16, 512, 64] where load_threads=1, store_threads=8),
            # and keep unthreaded pure batch tiles at their natural minimum
            # (typically 1) so 2D register transposes avoid serial batch loops.
            budget = max(1, target_threads // lane_threads)
            for block_id in reversed(store.batch):
                item = spec.block_sizes.block_id_lookup(block_id)
                frag = item._fragment(spec)
                min_b = max(1, item.min_size)
                if budget <= 1:
                    b_size = min_b
                else:
                    want_batch = max(min_b, min(budget, frag.high, item.size_hint))
                    b_size = 1 << (want_batch.bit_length() - 1)
                sizes[block_id] = b_size
                b_threads = min(b_size, budget)
                threads[block_id] = max(1, b_threads)
                budget = max(1, budget // threads[block_id])
            if math.prod(threads.values()) > cls.SEED_CTA_THREADS:
                return
            values: dict[str, object] = {
                "block_sizes": _seq_config_list(spec.block_sizes, sizes),
                "num_threads": _seq_config_list(spec.num_threads, threads),
                "cute_vector_widths": _seq_config_list(
                    spec.cute_vector_widths,
                    dict.fromkeys(blocks, 1)
                    | {store.other: cand_load_packet, store.contiguous: store_packet},
                ),
                "cute_lane_layouts": _seq_config_list(
                    spec.cute_lane_layouts, dict.fromkeys(blocks, "blocked")
                ),
                "loop_orders": _seq_config_list(spec.loop_orders, orders),
            }
            if spec.supports_config_key("cute_store_policy"):
                values["cute_store_policy"] = "default"
            cfg = Config.from_dict(values)
            if cfg not in results:
                results.append(cfg)

        for target_threads in cls.REGISTER_TRANSPOSE_CTA_THREADS:
            _append_reg2d_seed(load_packet, load_bytes, 64, target_threads)
        # On SM100+ (32B loads), the 64B-load seed above uses ``nt=[1, 2, 16]``
        # (``[1, 32, 128]``, 2 x 32B loads per warp).  Also plant:
        # 1) a full 128-byte load cache-line 1-warp shape (``[1, 64, 64]``,
        #    ``nt=[1, 4, 8]``, ``vec=[1, 16, 8]`` -> 4 x 32B loads x 8 x 16B
        #    stores), and
        # 2) a half-register 16-byte load 1-warp shape (``[1, 32, 64]``,
        #    ``nt=[1, 4, 8]``, ``vec=[1, 8, 8]`` -> ``_reg2d_vec`` holds 8 x 8
        #    bf16 instead of 16 x 8, halving live transpose registers to raise
        #    occupancy on large batched transposes).
        if load_bytes == 32:
            _append_reg2d_seed(load_packet, load_bytes, 128, 32)
            half_pkt = cls._packet(
                env,
                device_ir,
                store.load_tensor,
                store.load_lane_dim,
                store.other,
                16,
                store.load_masked,
                store.load_shifted,
                dtypes,
            )
            if half_pkt is not None and half_pkt >= 2:
                _append_reg2d_seed(half_pkt, 16, 64, 32)
        if not traced:
            return results
        size = store.tensor.dtype.itemsize
        accesses = host_tensor_accesses(device_ir)
        assert accesses is not None  # (``addresses_are_traced``)
        if load_bytes == 8:
            widest = cls._packet(
                env,
                device_ir,
                store.tensor,
                store.lane_dim,
                store.contiguous,
                32,
                store.masked,
                store.shifted,
                dtypes,
            )
            if widest is None or (store.flat_row_shift_gcd or 0) % widest:
                widest = store_packet
            _append_reg2d_seed(
                load_packet, 8, 64, 32, store_packet=widest, most_store_threads=2
            )
        sizes = {tensor.dtype.itemsize for tensor in accesses.tensors.values()}
        if load_bytes == 8 or (len(accesses.loaded) > 1 and len(sizes) == 1):
            # Every load holds its own packets in registers.
            packet = min(load_packet, 16 // store.load_tensor.dtype.itemsize)
            packet_bytes = packet * store.load_tensor.dtype.itemsize
            _append_reg2d_seed(
                packet,
                packet_bytes,
                4 * packet_bytes,
                64 if load_bytes == 8 else 32,
                store_packet=8 // size,
                most_store_threads=4,
            )
        return results

    @classmethod
    def _staged_layout(
        cls, env: CompileEnvironment, device_ir: DeviceIR
    ) -> _StagedLayout | None:
        """The tile of the staged seed, or None where its config would not
        render the layout it names.  The search surface offers the knobs
        without reading a stride; the seed, which is no part of the search
        space, is planted where the tensors bound here are laid out along
        different tiles.

        The staged store decides on a generated body (``stage_cta_stores``),
        which no seed has.  What its proof needs of the caller's tensors is
        asked here of the proof's own functions; what it needs of the body
        is settled by what the kernel may do; the rest is this layout's own.

        Of the tensors, by the lowering's functions:

        - the element size has packets: the class the knob is offered on
          (``cute_staged_batched_store_sites``, by the proof's own table);
        - each stored tensor's base is on a packet and it is proven to share no
          element with the loaded tensor or another stored one
          (``base_aligned_for_seed``, ``tensor_pairs_with_proven_disjoint_storage``:
          the proofs the pass reads, as a seed can ask them).  Several count only if
          the kernel allocates them, or the binding's proof holds for every call
          (``stores_keep_apart_in_every_call``);
        - the grid has no more blocks than the proof evaluates
          (``staged_stores.grid_admitted``, which the pass asks too);
        - the layout: ``staged_stores.span_layout``, which the proof calls
          with what it reads off the body and this function with what the
          tensors' strides give for its block.  It holds the elements one
          block stores into a tensor to one span written once, in whole
          packets and, with the images of the other stores, within the budget
          (half of it here, which leaves room for the images' gaps), every
          block's span to a packet boundary (the
          strides outside the span) and every index a thread forms in
          either tensor, a masked lane's too, to 32 bits;
        - the load takes 16-byte packets as the lowering takes them
          (``_packet``: static multiples, an aligned base and aligned
          strides, no mask computed from its contiguous tile and no shifted
          subscript there; a mask over the store's tile is one value per
          packet, and the sunk V-loop loads such a packet predicated).

        Of the body, which exists only once a config is rendered:

        - what the kernel calls.  The kernel moves values and computes none
          (``moves_values``), so its body holds loads, stores, operators,
          conversions and selections, which the proof's effects premise
          takes.  A kernel that computes may call what the proof does not
          know (gelu does): it gets no seed, and its floors stay;
        - how the lowering writes this config: the lanes as loops of literal
          trips, a store's index as the tiles' origins plus a number of the
          thread, a mask as comparisons of those.  That is the lowering's
          own rendering and cannot be asked before it runs; the tests
          render the seed over the layouts and dtypes it is planted for.
          A config whose render fell short of it would be the code of the
          knob off (the same values and elements, timed like any direct
          candidate), with a floor the seed lowered left down.

        The layout's own conditions:

        - a pure layout change: batched layout stores
          (``batched_layout_stores``: each tensor with one dim of stride 1,
          on different tiles), the kernel's only stores, all contiguous along
          one tile, and one load, the one that disagrees with them, over the
          tiles of one loop that are the only blocks with threads
          (``_batched_stores``);
        - every block stages: every tile covers its dim of each stored
          tensor (no window of a dim, no shifted subscript), no store has
          an ``extra_mask`` (a hole in the span), and the blocks of the
          load's tile and of the batch tile that continues its rows divide
          their extents (a partial block keeps its direct stores);
        - the store's tile has more than two elements: a thread takes
          ``STAGED_LANES`` of them, and the two packets of a tile of two
          are adjacent in the output, a row vector the lowering stores
          directly;
        - a row of packet threads reads at least half a cache line side by
          side, by itself or with the threads of the continuing batch tile;
        - the block has at most ``SEED_CTA_THREADS`` threads and on each
          thread axis at most CUDA's limit (``MAX_THREAD_BLOCK_DIMS``: 64 on
          the third, the store's tile's behind a continuing batch tile);
        - every tile's block is one the search gives it, or one it gives
          with the occupancy floor lowered (``floored``: the floor is still
          the one ``raise_grid_block_minimums`` raised, not one another
          surface raised before it or has raised since) while the seed's
          grid stays within the budget that floor keeps.
        """
        spec = env.config_spec
        host_function = device_ir.host_function
        if not spec.cute_staged_batched_store_sites or host_function is None:
            return None
        stores = cls._batched_stores(env, device_ir)
        accesses = [fact.kind for fact in spec.memory_op_facts]
        if (
            not stores
            or sorted(accesses) != ["load", *["store"] * len(stores)]
            or len({store.contiguous for store in stores}) != 1
            or not moves_values(device_ir)
        ):
            return None
        store = stores[0]
        source = store.load_tensor
        with host_function:
            packet = cls._packet(
                env,
                device_ir,
                source,
                store.load_lane_dim,
                store.other,
                PACKET_BYTES,
                store.load_masked,
                store.load_shifted,
            )
            if (
                packet is None
                or not all(
                    base_aligned_for_seed(env, each.tensor, PACKET_BYTES)
                    for each in stores
                )
                or not stores_keep_apart_in_every_call(
                    env, [each.tensor for each in stores]
                )
            ):
                return None
            # The staged stores wait for the end of the block, so they decline
            # unless all tensors are proven apart from each other.
            tensors = {id(each.tensor): each.tensor for each in stores}
            if source in host_function.tensor_to_origin:
                tensors[id(source)] = source
            apart = tensor_pairs_with_proven_disjoint_storage(
                env, tensors, allow_unbound=True, views_of=device_ir
            )
            if len({id(source), *(id(each.tensor) for each in stores)}) <= len(
                stores
            ) or any(
                frozenset(pair) not in apart
                for pair in itertools.combinations(tensors, 2)
            ):
                return None
        load_dim = {block: dim for dim, block in enumerate(store.load_blocks)}
        extents = {
            block: cast("int", store.tensor.shape[dim])
            for dim, block in enumerate(store.blocks)
        }
        # Every tile covers its dim of the stored tensors from the first
        # element on: the extents below are the tiles', and a window of a
        # dim is no span of the storage.  Nor is a block's part of a store
        # under an ``extra_mask``: what the mask leaves out is a hole in
        # the span, and the block keeps its direct stores.
        if any(
            each.shifted
            or each.masked
            or any(
                env.block_sizes[block].size != each.tensor.shape[dim]
                for dim, block in enumerate(each.blocks)
            )
            for each in stores
        ):
            return None
        # A row of packet threads reads ``STAGED_LINE_BYTES`` side by side:
        # along the load's tile, in blocks that divide its extent (every
        # block stages; ``_packet`` holds it to whole packets), and, where
        # they hold a whole row of the loaded tensor, along the batch tile
        # whose stride there is that row, in blocks that divide that one's.
        row = extents[store.other]
        line = cls.STAGED_LINE_BYTES // PACKET_BYTES
        packet_threads = next(
            count
            for count in (line, line // 2, line // 4, 1)
            if row % (count * packet) == 0
        )
        sizes = dict.fromkeys(store.blocks, 1)
        threads = dict.fromkeys(store.blocks, 1)
        sizes[store.other] = threads[store.other] = packet_threads
        sizes[store.other] *= packet
        lead = [store.other]
        side_by_side = packet_threads
        continuing = next(
            (block for block in store.batch if source.stride(load_dim[block]) == row),
            None,
        )
        if continuing is not None and packet_threads * packet == row:
            rows = math.gcd(line // packet_threads, extents[continuing])
            if rows > 1:
                sizes[continuing] = threads[continuing] = rows
                lead.append(continuing)
                side_by_side *= rows
        if 2 * side_by_side < line:
            # Less than half a line side by side: the loads are the direct
            # seeds' one sector per thread again.
            return None
        # The store's tile whole: the smallest block its extent fits, a
        # thread for every ``STAGED_LANES`` elements.  A tile of two
        # elements has no such thread: the two packets its one thread would
        # hold are adjacent in the output, the lowering stores them as one
        # row vector, and the block stages nothing.
        whole = 1 << (extents[store.contiguous] - 1).bit_length()
        if whole < cls.STAGED_LANES:
            return None
        sizes[store.contiguous] = whole
        threads[store.contiguous] = whole // cls.STAGED_LANES
        lead.append(store.contiguous)
        # The block's threads: at most the seeds' count, and on every thread
        # axis (``lead`` in order) at most what CUDA gives it, 64 on the
        # third, where the store's tile sits behind a continuing batch tile.
        if math.prod(threads.values()) > cls.SEED_CTA_THREADS or any(
            threads[block] > limit
            for block, limit in zip(lead, MAX_THREAD_BLOCK_DIMS, strict=False)
        ):
            return None
        # The staged store's premises on the layout are its proof's own
        # function, ``span_layout``, asked of the block this tile gives:
        # the element offsets a block stores, what the blocks of each tile
        # add to them, and the largest index a thread forms in the stored
        # and in the loaded tensor (every tile's blocks whole: the proof
        # runs the masked lanes of a partial tile too), each by the tensor's
        # own strides.  The seed asks for half the shared-memory budget for
        # all images, which leaves room for their gaps (``_bank_spread``).
        counts = {block: -(-extents[block] // size) for block, size in sizes.items()}
        programs = math.prod(counts.values())
        if not grid_admitted(programs):
            return None

        def reach(tensor: torch.Tensor, tile_dims: Mapping[int, int]) -> int:
            return sum(
                (counts[block] * sizes[block] - 1) * tensor.stride(dim)
                for block, dim in tile_dims.items()
            )

        budget = static_smem_budget() // 2
        for each in stores:
            output = each.tensor
            store_dim = {block: dim for dim, block in enumerate(each.blocks)}
            elements = functools.reduce(
                np.add.outer,
                [
                    np.arange(min(sizes[block], extents[block])) * output.stride(dim)
                    for block, dim in store_dim.items()
                ],
            )
            span = span_layout(
                elements.ravel(),
                [
                    np.arange(counts[block]) * (sizes[block] * output.stride(dim))
                    for block, dim in store_dim.items()
                ],
                [reach(output, store_dim), reach(source, load_dim)],
                itemsize=output.dtype.itemsize,
                smem_budget=budget,
            )
            if span is None:
                return None
            budget -= span[1] * output.dtype.itemsize
        # Every block a size the search gives its tile, or one it gives
        # once the occupancy floor is lowered to the floor it raised
        # (``drop_occupancy_floor`` lowers a floor nobody has raised since).
        floored = []
        for block, size in sizes.items():
            item = spec.block_sizes.block_id_lookup(block)
            fragment = item._fragment(spec)
            if fragment.low <= size <= fragment.high:
                continue
            floor = item.occupancy_floor
            if (
                floor is None
                or item.autotuner_min != floor[1]
                or not max(item.min_size, floor[0]) <= size <= fragment.high
            ):
                return None
            floored.append(block)
        # Under a floor the seed lowers, the grid keeps the programs that
        # floor keeps.
        if (
            floored
            and programs > spec.grid_compute_units() * GRID_PROGRAMS_PER_COMPUTE_UNIT
        ):
            return None
        return _StagedLayout(store, packet, sizes, threads, tuple(lead), tuple(floored))

    @classmethod
    def _staged_seed(cls, env: CompileEnvironment, layout: _StagedLayout) -> Config:
        """The seed of a batched layout change whose stores the block stages,
        for the tile ``_staged_layout`` found.  It names tiles, threads, the
        packets of the load's tile, strided lanes of the store's tile (a
        thread's elements are the block's threads apart, so the packets a
        warp loads for one lane are consecutive rows), the loop order,
        ``cute_vloop_sink`` and ``cute_staged_store``; no store policy, which
        the staged flush does not take.  A tile of ``layout.floored`` is
        still under its occupancy floor when the seed is planted;
        ``lower_staged_floors`` lowers it once every seed is sized."""
        spec = env.config_spec
        store = layout.store
        blocks = set(store.blocks)
        orders = {}
        for item in spec.loop_orders:
            if set(item.block_ids) == blocks:
                lead = [item.block_ids.index(block) for block in layout.lead]
                orders[item.block_id] = [
                    *lead,
                    *(i for i in range(len(item.block_ids)) if i not in lead),
                ]
        values: dict[str, object] = {
            "block_sizes": _seq_config_list(
                spec.block_sizes, cls._default_block_sizes(spec) | layout.sizes
            ),
            "num_threads": _seq_config_list(spec.num_threads, layout.threads),
            "cute_vector_widths": _seq_config_list(
                spec.cute_vector_widths,
                dict.fromkeys(blocks, 1) | {store.other: layout.packet},
            ),
            "cute_lane_layouts": _seq_config_list(
                spec.cute_lane_layouts,
                dict.fromkeys(blocks, "blocked") | {store.contiguous: "strided"},
            ),
            "loop_orders": _seq_config_list(spec.loop_orders, orders),
            "cute_vloop_sink": True,
            "cute_staged_store": True,
        }
        return Config.from_dict(values)

    @staticmethod
    def _packet(
        env: CompileEnvironment,
        device_ir: DeviceIR,
        tensor: torch.Tensor,
        lane_dim: int,
        packet_tile: int,
        packet_bytes: int,
        masked: bool,
        shifted: bool,
        dtypes: Container[torch.dtype] = _CUTE_VECTOR_DTYPES,
    ) -> int | None:
        """The elements of a ``packet_bytes`` packet of ``tensor`` along
        ``lane_dim``, the dim the tile ``packet_tile`` indexes, or None where
        the lowering would not take the tile's lanes as packets there, for
        a load or store with or without an ``extra_mask`` (``masked``) or a
        tile's index plus a scalar as a subscript (``shifted``).

        A tile's lanes become one packet per thread
        (``memory_ops._cute_vector_load_ctx``) for a bf16, fp16 or fp32
        tensor (``dtypes``, ``_CUTE_VECTOR_DTYPES`` by default: the seeds ask
        the same of a load as of a store), no wider than the target's
        widest (``widest_packet_bytes``: 32 bytes from SM100 on), at a
        vector width the config spec admits, when the tile is a root
        loop's, begins at a static multiple of the packet
        (``root_tile_begins_at_multiple``) and has a static multiple of it
        as its extent (no packet straddles the tensor's edge), and the
        tensor's base and the strides of its other dims are multiples of
        the packet (``_packet_layout_aligned``, the seed-time reading of
        the lowering's proof): the 289-element rows of a ``[N, C, 17 * 17]``
        buffer take no packets, the tiles of ``hl.tile([0, 8, 0], ...)``
        take 16-byte ones only, and a kernel of dynamic shapes takes none.
        A store with an ``extra_mask`` stays scalar, and a load with one
        keeps its packet only where the mask is uniform over it
        (``memory_ops._cute_lane_uniform_mask``): neither gets packets of
        its own.  ``transposed_accesses``, ``gathered_transposed_stores``,
        ``permuted_inner_stores`` and, for an N-D store,
        ``batched_layout_stores`` prove one case for a seed and do not report
        it as masked: the mask
        of a load that reads nothing of the tile on the load's contiguous
        dim (the padded columns of a transposed table, masked along the
        other tile).  (The seed
        for rows masked along their contiguous axis proves its masks uniform
        over a packet itself,
        ``cute_masked_row_packets._masks_whole_packets``, and asks here for
        the packet of the load without one.)  The same for a subscript
        that adds a scalar to a tile's index (``tile_c.index + 3``): N-D stores
        with one on any dim keep their lanes scalar (1-D flat-row shifted
        stores carry ``shifted=False`` and check ``flat_row_shift_gcd``
        separately), while a load with one on its contiguous dim keeps the
        packets the scalar leaves aligned.
        """
        spec = env.config_spec
        packet = packet_bytes // tensor.dtype.itemsize
        widths = spec.cute_vector_widths.block_id_lookup(packet_tile)
        if (
            masked
            or shifted
            or tensor.dtype not in dtypes
            or packet_bytes > widest_packet_bytes(spec.target_device_capability)
            or packet not in cast("tuple[int, ...]", widths._fragment(spec).choices)
            or not root_tile_begins_at_multiple(env, device_ir, packet_tile, packet)
            or not env.block_sizes[packet_tile].known_multiple(packet)
            or not _packet_layout_aligned(env, tensor, lane_dim, packet)
        ):
            return None
        return packet

    @classmethod
    def _load_packet_seed(
        cls, env: CompileEnvironment, device_ir: DeviceIR, store: TransposedStore
    ) -> Config | None:
        """The seed of ``LOAD_PACKET_SHAPE`` for the transposed ``store``, or
        None where its config would not render the layout it names:

        - the store transposes a load in a graph where the lowering takes
          packets (``transposed_accesses``: a store that only another store
          witnesses has none), and every such load takes the packets, of
          one width, as the lowering takes them (``_packet``: a load under
          a mask computed from its contiguous tile, one shifted along its
          contiguous dim, an int32 or fp64 one, a row no packet divides and
          a kernel of dynamic shapes get none; a mask over the store's
          contiguous tile alone is one value per packet and keeps them);
        - every store of the tile the other way round takes the loads'
          lanes as one packet of its own dtype (16 bytes of bf16 beside an
          fp32 load), by the same proof;
        - the kernel renders the layout (``_layout_holds``): pointwise, the
          two tiles the only blocks with threads, no store into a tensor it
          loads;
        - the search gives the tiles blocks as large as the seed's.  A
          larger smallest block (``_block_size``) takes more packets per
          thread along the load's tile and more threads along the store's,
          while they fit a CTA of ``SEED_CTA_THREADS``; a tile whose
          largest block is smaller than the seed's (an extent of half the
          seed's tile or less) gets no seed.

        The seed names tiles, threads, vector widths, lane layouts and the
        loop order, and beside other loads the lane unroll (``_loads_first``).
        It opens no knob of the search."""
        spec = env.config_spec
        if not cls._layout_holds(spec, {store.other, store.contiguous}):
            return None
        packet_threads, packet_bytes, lanes, element_threads = cls.LOAD_PACKET_SHAPE
        accesses = transposed_accesses(env, device_ir, store)
        packets = {
            cls._packet(
                env,
                device_ir,
                load.tensor,
                load.lane_dim,
                store.other,
                packet_bytes,
                load.masked,
                load.shifted,
            )
            for load in accesses
            if not load.stored
        }
        # No load, a load that takes no packets, or loads of two widths.
        if len(packets) != 1 or None in packets:
            return None
        (packet,) = cast("set[int]", packets)
        # A store of the tile the other way round takes the loads' lanes as
        # one packet of its own dtype.
        if any(
            cls._packet(
                env,
                device_ir,
                stored.tensor,
                stored.lane_dim,
                store.other,
                packet * stored.tensor.dtype.itemsize,
                stored.masked,
                stored.shifted,
            )
            != packet
            for stored in accesses
            if stored.stored
        ):
            return None
        # A larger smallest block takes more: more packets per thread along
        # the load's tile, more threads along the store's.
        want = packet_threads * lanes * packet
        columns = cls._block_size(spec, store.other, want)
        rows = cls._block_size(spec, store.contiguous, element_threads)
        if (
            columns < want
            or rows < element_threads
            or packet_threads * rows > cls.SEED_CTA_THREADS
        ):
            return None
        # A size for every block, as in ``_batched_seed``.
        sizes = cls._default_block_sizes(spec)
        sizes.update({store.other: columns, store.contiguous: rows})
        seed = Config.from_dict(
            {
                "block_sizes": _seq_config_list(spec.block_sizes, sizes),
                "num_threads": _seq_config_list(
                    spec.num_threads,
                    {store.other: packet_threads, store.contiguous: rows},
                ),
                "cute_vector_widths": _seq_config_list(
                    spec.cute_vector_widths,
                    {store.other: packet, store.contiguous: 1},
                ),
                # Strided: the two threads' packets alternate along the tile.
                "cute_lane_layouts": _seq_config_list(
                    spec.cute_lane_layouts,
                    {store.other: "strided", store.contiguous: "blocked"},
                ),
                # Thread axis 0 runs along the load's contiguous tile.
                "loop_orders": cls._other_tile_first(spec, store),
            }
        )
        return cls._loads_first(spec, seed, store.other, packet, lanes)

    @classmethod
    def _seed(
        cls,
        env: CompileEnvironment,
        store: TransposedStore,
        want_columns: int,
        row_bytes: int,
    ) -> Config:
        spec = env.config_spec
        blocks = {store.other, store.contiguous}
        rows = cls._block_size(spec, store.contiguous, row_bytes // store.itemsize)
        columns = cls._block_size(spec, store.other, want_columns)
        # The kernel's other tiles (another loop's) keep their defaults.
        sizes = cls._default_block_sizes(spec)
        sizes.update({store.other: columns, store.contiguous: rows})
        lane_threads = min(columns, cls.SEED_LANE_THREADS)
        row_threads = min(rows, cls.SEED_ROW_THREADS)
        # The widest vector the config spec admits: a 1-byte dtype gets 16
        # elements, half a sector, as no width reaches 32.
        want = min(rows // row_threads, cls.SEED_PACKET_BYTES // store.itemsize)
        widths = spec.cute_vector_widths.block_id_lookup(store.contiguous)
        choices = cast("tuple[int, ...]", widths._fragment(spec).choices)
        packet = max(width for width in choices if width <= want)
        values: dict[str, object] = {
            "block_sizes": _seq_config_list(spec.block_sizes, sizes),
            "num_threads": _seq_config_list(
                spec.num_threads,
                {store.other: lane_threads, store.contiguous: row_threads},
            ),
            "cute_vector_widths": _seq_config_list(
                spec.cute_vector_widths, {store.other: 1, store.contiguous: packet}
            ),
            # Every column lane's loads first, each vector loop's scalar loads
            # split from its stores; a wider tile than the seeds ask for (a
            # registered block size) takes the largest factor there is, and
            # one column lane per thread has nothing to unroll.
            "cute_lane_unroll": min(
                _CUTE_LANE_UNROLL_CHOICES[-1], max(1, columns // lane_threads)
            ),
        }
        # Every tile with a vector-width slot has a lane-layout slot.
        values["cute_lane_layouts"] = _seq_config_list(
            spec.cute_lane_layouts, dict.fromkeys(blocks, "strided")
        )
        values["loop_orders"] = cls._other_tile_first(spec, store)
        return Config.from_dict(values)
