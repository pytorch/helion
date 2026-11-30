from __future__ import annotations

from typing import TYPE_CHECKING
from typing import cast

import sympy
import torch

from ....._utils import next_power_of_2
from .....autotuner.config_fragment import NumThreadsFragment
from .....language.memory_ops import load as language_load
from .....runtime.config import Config
from ....autotuner_heuristics.common import dedupe_configs
from ....autotuner_heuristics.registry import AutotunerHeuristic
from ....compile_environment import _symint_sympy_expr
from ....compile_environment import shape_env_var_hints
from ....loop_dependency_checker import memory_write_target
from ...emitters.lane_packets import _CUTE_VECTOR_UNROLL_DTYPES
from ...emitters.lane_packets import _FLAT_GATHER_SINK_MAX_BYTES
from ...flat_gather_lane import base_aligned_for_seed
from ...memory_ops import cute_first_unit_stride_dim
from ...memory_ops import cute_vector_strides_aligned
from ...thread_budget import MAX_THREADS_PER_BLOCK
from .cute import CuteStridedReductionHeuristic
from .cute import _device_num_sm
from .cute import _load_operands
from .cute import _seq_config_list

if TYPE_CHECKING:
    from .....autotuner.config_spec import ReductionLoopSpec
    from ....autotuner_heuristics.registry import CompilerHeuristicSpecializationFact
    from ....compile_environment import CompileEnvironment
    from ....device_ir import DeviceIR


def _reads_own_base(env: CompileEnvironment, tensor: torch.Tensor) -> bool:
    """Whether codegen's base proof (``cute_tensor_base_is_aligned``) reads
    the base of ``tensor`` from no other tensor: a kernel argument is its own
    owner there, and a tensor the kernel allocates has none.

    A view that the wrapper takes of an argument is placed by the argument's
    stand-in in the trace, which is at the start of its storage, so a view
    at an absolute storage offset of an argument that is itself an offset
    view can be proven aligned where it is not (``KNOWN_GAPS.md``,
    cute-packet-base-proof-places-views-on-the-stand-in), and the trace does
    not tell that view from a slice of the argument.  Codegen may take the
    loads and stores of such a view as packets; a seed counts on none.  It
    is a config the search times, the lead seed right after the default, and
    a packet at a base that is not aligned faults."""
    owner = env.tensor_alignment_owner(tensor)
    return owner is None or owner[0] == env.tensor_input_source(tensor)


def _hinted_size(env: CompileEnvironment, size: int | torch.SymInt) -> int | None:
    """``size`` at the hints of its symbols, which is what codegen's guard on
    a symbolic size compares with 1 (``resolve_broadcast_dim``), or None
    where a symbol has no hint or they give no integer.  (``size_hint`` reads
    8192 for an expression in a symbol that the shape environment does not
    back, such as an ``int`` argument less one.)

    That guard keys the binding where the symbol is a tensor's size.  A
    plain number argument is keyed by its type alone (``KNOWN_GAPS.md``,
    dispatch-does-not-key-guarded-values): a call with another number gets
    this binding and the code of whichever config it runs, generated for
    this size, whatever the seeds were."""
    if isinstance(size, int):
        return size
    expr = _symint_sympy_expr(size)
    symbols = expr.free_symbols
    hints = {
        symbol: hint
        for symbol, hint in shape_env_var_hints(env.shape_env).items()
        if symbol in symbols
    }
    if len(hints) != len(symbols):
        return None
    value = expr.xreplace(hints)
    return int(value) if isinstance(value, sympy.Integer) else None


class CuteColumnPerSmHeuristic(AutotunerHeuristic):
    """Seed about one CTA per SM for a narrow column sum.

    A column sum is ``out[tile] = x[:, tile].sum(0)``: the kernel's one tile
    on the input's stride-1 dim, its one rolled reduction along a strided
    dim.  For 768 columns the other seeds launch 6 to 24 CTAs (tiles of 32
    to 128 columns), 48 (the narrower register tile that
    ``CuteRegisterTileHeuristic`` gives a short grid, on a sum of rows it
    holds in registers), 192 (the narrow tile of
    ``CuteStridedReductionHeuristic``, which aims at four CTAs per SM) or
    768 (a column per CTA).  On B200 the best known configs of such kernels
    launch about one CTA per SM and give that CTA the threads: 768 fp32
    columns over 10960 rows ran in 1.09 to 1.12 of the best known config at
    96 CTAs of 1024 threads, 1.33 at 48 CTAs and 1.70 to 1.77 at 192 CTAs of
    512 or 1024 threads, where the best existing seed read 1.65.  That is
    an observation and where the seeds start, not a law: on sums of a few
    microseconds two CTAs per SM mostly cost 5 to 30% and half a CTA per SM
    little.  The explanation it was found with, that CTAs of a few columns
    request the L2 lines their neighbors request, was not confirmed on
    held-out kernels: two CTAs per SM cost less there than it predicts, and
    256 CTAs beat 128 on 1024 columns over 512 rows with 16-byte packets.

    The seeds, appended after every other seed
    (``postprocess_seed_configs``), the first of them the compiler's pick
    (``ConfigSpec.autotuner_lead_seeds``):

    - columns per CTA: the columns over the SM count, rounded up to a power
      of two (one column where there are fewer columns than SMs);
    - a reduction thread for every ``ROWS_PER_THREAD`` rows, as many as the
      CTA's threads allow, each walking its rows of a chunk with every load
      issued first (``cute_lane_unroll``);
    - the CTA's columns as packets of ``PACKET_BYTES`` on the low thread axis
      (``cute_vloop_sink``), the narrower packet first: 8 bytes beat 16 by
      13 to 29% over 512 and 2048 rows and lost by 3 to 12% over 198 and
      36000.  A packet is narrowed to the width at which codegen sinks
      every load of the tile's columns, the slab's and any other
      (``_packets``, ``_sinks``);
    - ahead of them, for a reduction of at most ``THREAD_PER_COLUMN_ROWS``
      rows, a thread per column with no packet: a warp then still reads
      adjacent columns, and that layout beat the packets by 4 to 10% over
      128 rows and tied over 64.  Over 512 and more rows it read 1.9 to 2.9
      times the best known config and is left out (one column per CTA has
      no other layout and keeps it).

    Measured on B200 on the 14 better-benchmark kernels this seeds (fp32
    column sums of 32 to 1024 columns and 64 to 36000 rows), as the time of
    the config ``HeuristicSearch`` returns over that of the full search's
    config, both read in one process: a geomean of 1.135 without these
    seeds and 1.032 with them at 10 timed configs, 1.074 and 1.010 at 100.
    Two kernels carry the gain at 100 configs (768 columns over 10960 rows:
    1.52 to 0.97; over 2048 rows: 1.39 to 1.02), where that search does not
    reach one CTA per SM from the other seeds; at 10 configs ten of the 14
    gain 3% or more.  The first seed alone reads 1.06.  Every reading here
    is of the seed lists before other seeds reached such sums as well: the
    register tile's short-grid tile above, the persistent rows of
    ``CuteUnrolledMaskedRowHeuristic``, and the half-packet twin of
    ``CuteStridedReductionHeuristic``'s narrow seed.  The twin is for a sum
    of more than 8192 rows that takes 16-byte packets (its column count and
    its other strides multiples of four elements) and whose tiles of one
    such packet launch fewer CTAs than half the SMs (up to 292 fp32 columns
    on 148 SMs): two columns a CTA as one 8-byte packet under 1024
    reduction threads, in 8192-row chunks unrolled 8 deep.  Where such a sum
    has more columns than SMs, that is the tile, the threads and the packet
    of this family's seed, which walks 16384-row chunks unrolled 16 deep;
    where it has no more, this family seeds one column a CTA.  None was
    timed beside these seeds, which stay behind them and stay the
    compiler's pick.

    Only for the structure that was measured (``_match``, ``_plan``):

    - one grid loop of one tile, and the matched load the kernel's only
      access that spans a dim.  A second grid loop on the tile's registered
      block size was not measured, and one of another extent leaves the
      tile no extent to size it from.  A body that also stores the slab
      keeps its seeds, which sink the tile under the store (a padded copy
      beside the sum: 1.08 of the best known config for the best of them,
      1.15 for this layout).  A second slab operand (the fp64 partials of
      a BatchNorm combine) was not improved, and a second grid axis was
      not measured.
    - every other load, store and atomic on the tile's columns alone.  The
      sink pass has no packet form for a gather or scatter beside the sum
      and leaves the tile's vector loop around the body: the packet seeds
      would run as the strided layout they are meant to replace.
    - no load under an ``extra_mask``, the slab's or another.  The sink
      pass takes such a load as a packet only where the mask is one value
      for the packet's lanes, which this gate does not prove; under a mask
      that differs between them the load stays scalar, with the same
      result.  (A store under one sinks.)
    - no argmin or argmax.  Those combine within one warp, so their chunk
      is a warp's rows at most, and codegen refuses them the layout with
      the packets on the low thread axis.  The gate asks nothing else of
      the reduction: an amax, amin, prod, mean or var of the columns gets
      the seeds and renders their layout.  Only sums were measured.
    - an fp32 input.  Whether a 16-bit input's packets follow the bytes or
      the elements of the fp32 ones was not measured.
    - a tile narrower than an L2 line at one CTA per SM (``LINE_BYTES``: 16
      fp32 columns, so up to 2368 columns on 148 SMs).  The 14 kernels have
      1 to 8 columns a CTA; 16 were not timed.  A tile of one line (3072
      columns over 64 rows, 32 a CTA) read 1.03 of the best known config
      with a thread per column, where the seeds timed beside it read 1.21
      and the recorded 10-config search 1.08: one reading, outside a search,
      of a 2 us kernel.  Wider tiles gained nothing: at 64 columns a CTA
      (8192 columns over 16 rows) the best layout here read 1.04 and the
      best existing seed 1.03, at 256 (32000 columns over 16384 rows) 1.03
      and 1.01.  A seed appended there is not free either: the search
      times the seeds that differ most first, which such a tile is, in
      place of the ones that win.
    - static extents: the tile is sized from them.

    A tile that does not divide the columns loads its packets under the
    tile's mask, through the predicated packet load that a chunk which does
    not divide the rows uses (measured: 198, 10960 and 36000 rows); the
    tile's own mask was not timed.
    """

    name = "cute_column_per_sm"
    backend = "cute"
    # The tile is the columns over the SM count, which also decides
    # whether a seed is planted (``register_facts``).
    CACHE_SPECIALIZATION_FACTS = frozenset({"device_num_sm"})

    ROWS_PER_THREAD = 16
    PACKET_BYTES = (8, 16)
    THREAD_PER_COLUMN_ROWS = 128
    # An L2 line.  Wider tiles (at one CTA per SM) keep the existing seeds.
    LINE_BYTES = CuteStridedReductionHeuristic.STREAM_LINE_BYTES

    @classmethod
    def _match(
        cls, env: CompileEnvironment, device_ir: DeviceIR
    ) -> (
        tuple[
            int,
            int,
            torch.Tensor,
            list[tuple[torch.Tensor, int]],
            list[torch.Tensor | None],
        ]
        | None
    ):
        """``CuteStridedReductionHeuristic.strided_reduction`` of an fp32
        input by a kernel with one grid loop of one tile and static extents,
        whose reduction is no argmin or argmax, whose loads have no
        ``extra_mask`` and whose matched load is its only memory access with
        a slice in its subscript: every other index of a load, store or
        atomic is the tile or an integer, so each of them addresses the
        tile's columns alone.  With the match, the loads the tile indexes
        (the matched one among them): each one's tensor and the dim of it
        that the tile indexes; and the tensors that the stores and atomics
        the tile indexes write (None for a stack tensor's, which is whatever
        memory its device pointers name)."""
        # Imported here: device_ir imports the backends while it is initialized.
        from ....device_ir import ReductionLoopGraphInfo

        spec = env.config_spec
        match = CuteStridedReductionHeuristic.strided_reduction(env, device_ir)
        if match is None:
            return None
        tile_block_id, reduction_block_id, source = match
        # One tile: the matched tile is the only axis of the kernel's one
        # loop, counting an axis with a fixed block size (which has no entry
        # in ``block_sizes``).  Grid loops on one registered block size are
        # one path and one block size, so the roots are counted too.
        if (
            len(device_ir.root_ids) != 1
            or len(spec.block_sizes) != 1
            or spec.cute_tile_loop_paths != (((tile_block_id,),),)
        ):
            return None
        # A block size has no size (and ``numel`` asserts one) where loops
        # of different extents share it or its extent is data-dependent.
        blocks = [
            env.block_sizes[block_id]
            for block_id in (tile_block_id, reduction_block_id)
        ]
        if source.dtype is not torch.float32 or not all(
            isinstance(block.size, (int, torch.SymInt))
            and isinstance(block.numel, (int, sympy.Integer))
            for block in blocks
        ):
            return None
        # An argmin or argmax combines its lanes within one warp: its chunk
        # is capped at a warp's rows, and codegen refuses it the tile-first
        # layout the packets are laid out in (``VloopSinkLayoutRefused``).
        if reduction_block_id in spec.cute_indexed_reduction_block_ids:
            return None
        tile_symbol = _symint_sympy_expr(env.block_sizes[tile_block_id].var)
        slabs = []
        tile_loads: list[tuple[torch.Tensor, int]] = []
        tile_stores: list[torch.Tensor | None] = []
        for info in device_ir.graphs:
            if isinstance(info, ReductionLoopGraphInfo):
                # The rolled form of the grid body's statements.
                continue
            for node in info.graph.nodes:
                if node.op != "call_function" or not (
                    node.target is language_load
                    or memory_write_target(node) is not None
                ):
                    continue
                subscript = node.args[1] if len(node.args) > 1 else None
                if not isinstance(subscript, (list, tuple)):
                    return None
                # A load under an ``extra_mask`` sinks only where the mask
                # is one value for a packet's lanes, which is not proven
                # here.  Under any other the load stays scalar, and with it
                # the tile's vector loop around the body.
                is_load = node.target is language_load
                if is_load and len(node.args) > 2 and node.args[2] is not None:
                    return None
                # Besides a slice, an index is the tile or an integer.  With
                # any other (the tensor index of a gather or scatter beside
                # the sum) the sink pass leaves the tile's vector loop
                # around the body, which is outside the forms it proves.
                # Each of the three takes one dim of the tensor.
                sliced = False
                tile_dims = []
                for dim, index in enumerate(subscript):
                    value = (
                        index.meta.get("val")
                        if isinstance(index, torch.fx.Node)
                        else index
                    )
                    if isinstance(value, slice):
                        sliced = True
                    elif isinstance(value, torch.SymInt):
                        if _symint_sympy_expr(value) != tile_symbol:
                            return None
                        tile_dims.append(dim)
                    elif type(value) is not int:
                        return None
                if sliced:
                    slabs.append(node)
                if is_load and tile_dims:
                    tensor, _ = _load_operands(node)
                    if tensor is None or len(tile_dims) != 1:
                        return None
                    tile_loads.append((tensor, tile_dims[0]))
                elif tile_dims:
                    # The target is a store's first operand, as the tensor
                    # is a load's.
                    tile_stores.append(_load_operands(node)[0])
        if len(slabs) != 1 or slabs[0].target is not language_load:
            return None
        return (*match, tile_loads, tile_stores)

    @classmethod
    def _plan(
        cls, env: CompileEnvironment, device_ir: DeviceIR
    ) -> (
        tuple[
            int,
            int,
            torch.Tensor,
            list[tuple[torch.Tensor, int]],
            list[torch.Tensor | None],
            int,
        ]
        | None
    ):
        """The match and the columns per CTA that give each SM about one
        CTA, where they are narrower than an L2 line and a block size the
        tile takes."""
        match = cls._match(env, device_ir)
        if match is None:
            return None
        num_sm = _device_num_sm(env)
        if num_sm is None or num_sm <= 0:
            return None
        spec = env.config_spec
        tile_block_id, _reduction_block_id, source, _tile_loads, _tile_stores = match
        extent = int(env.block_sizes[tile_block_id].numel)
        columns = next_power_of_2(-(-extent // num_sm))
        fragment = spec.block_sizes.block_id_lookup(tile_block_id)._fragment(spec)
        if not (
            columns * source.dtype.itemsize < cls.LINE_BYTES
            and fragment.low <= columns <= fragment.high
        ):
            return None
        return (*match, columns)

    @staticmethod
    def _sinks(
        env: CompileEnvironment, tensor: torch.Tensor, tile_dim: int, packet: int
    ) -> bool:
        """Whether codegen takes a load of ``tensor`` that the tile indexes
        at ``tile_dim`` as packets of ``packet`` elements, by what it asks
        of a tile access before it records one for the sink pass
        (``_cute_sinkable_tile_wrapper``), and proves the load's base where
        it is: a dtype with a packet load; the tile on the tensor's first
        dim of unit stride, which is codegen's own pick
        (``cute_first_unit_stride_dim``; ``x[:, 0, tile]`` of strides
        ``(columns, 1, 1)`` is not on it), and that dim of more than one
        element (the tile's index into a dim of one is rendered as 0, which
        is no packet's; codegen's guard compares a symbolic size with 1 at
        the hints of its symbols, so such a size counts at them,
        ``_hinted_size``); every other stride a multiple of the packet
        (``cute_vector_strides_aligned``: a static dim of one element is
        exempt, and a second dim of unit stride is not, since a fixed index
        into it moves the loads by one element); and a base pointer that is
        a multiple of the packet's bytes (a view that starts at an odd
        column of fp32 rows takes no packet; every binding is keyed on that
        pointer's residue,
        ``register_persistent_vec_alignment_specializations``), the base of
        a kernel argument or of a tensor the kernel allocates
        (``_reads_own_base``: no packet at a view that the wrapper takes of
        an argument, where the proof can be wrong).

        That goes for each load of the tile's columns, not for the slab's
        alone: rendered on CPU, a second operand that is no packet (fp64, at
        an odd base, or the tile on a dim of stride 2), multiplied into the
        sums, kept the tile's vector loop around the whole body.  (Behind a
        cast that converts it, it did not, and neither did an operand of
        one element, which is loaded once at index 0; this rule does not
        tell those apart and takes none of them.)"""
        packet_bytes = packet * tensor.dtype.itemsize
        elements = _hinted_size(env, tensor.shape[tile_dim])
        return (
            tensor.dtype in _CUTE_VECTOR_UNROLL_DTYPES
            and packet_bytes <= _FLAT_GATHER_SINK_MAX_BYTES
            and tile_dim == cute_first_unit_stride_dim(tensor)
            and elements is not None
            and elements != 1
            and cute_vector_strides_aligned(env, tensor, tile_dim, packet)
            and _reads_own_base(env, tensor)
            and base_aligned_for_seed(env, tensor, packet_bytes)
        )

    @classmethod
    def _packets(
        cls,
        env: CompileEnvironment,
        tile_block_id: int,
        source: torch.Tensor,
        tile_loads: list[tuple[torch.Tensor, int]],
        tile_stores: list[torch.Tensor | None],
        columns: int,
        rows: int,
    ) -> list[int]:
        """Elements per tile thread, in seed order: one where a thread per
        column is seeded, then ``PACKET_BYTES`` of ``source``, each narrowed
        to the CTA's columns and to the widest power of two that divides the
        tile's extent and that codegen sinks every one of ``tile_loads`` at
        (``_sinks``).  No packet where one of ``tile_stores`` is a tensor
        whose base the proof reads from another's (``_reads_own_base``), or
        a stack tensor's memory: codegen packs a store of the tile's columns
        by the proof it loads their packets by.  A store that it does not
        pack stays scalar under the sunk loop, so a store's target is asked
        nothing else."""
        packets = []
        if rows <= cls.THREAD_PER_COLUMN_ROWS or columns == 1:
            packets.append(1)
        if not all(
            target is not None and _reads_own_base(env, target)
            for target in tile_stores
        ):
            return packets
        extent = env.block_sizes[tile_block_id].numel
        itemsize = source.dtype.itemsize
        for packet_bytes in cls.PACKET_BYTES:
            packet = min(packet_bytes // itemsize, columns)
            while packet >= 2 and not (
                env.specialized_multiple(extent, packet)
                and all(
                    cls._sinks(env, tensor, tile_dim, packet)
                    for tensor, tile_dim in tile_loads
                )
            ):
                packet //= 2
            if packet >= 2 and packet not in packets:
                packets.append(packet)
        return packets

    @classmethod
    def register_facts(
        cls, env: CompileEnvironment, device_ir: DeviceIR
    ) -> frozenset[CompilerHeuristicSpecializationFact]:
        """The SM count, for every kernel of the structure (``_match``),
        with or without a seed: the tile is the columns over the count,
        so the count decides whether it is narrower than a line, and a
        binding that got no seed on one device would serve another on
        which the family seeds.  None with the heuristics disabled,
        which seed nothing."""
        if (
            env.settings.disable_autotuner_heuristics
            or cls._match(env, device_ir) is None
        ):
            return frozenset()
        return cls.CACHE_SPECIALIZATION_FACTS

    @classmethod
    def is_eligible(cls, env: CompileEnvironment, device_ir: DeviceIR) -> bool:
        return bool(cls.get_seed_configs(env, device_ir))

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
        plan = cls._plan(env, device_ir)
        if plan is None:
            return []
        tile_block_id, reduction_block_id, source, tile_loads, tile_stores, columns = (
            plan
        )
        spec = env.config_spec
        rl_spec = cast("ReductionLoopSpec", spec.reduction_loops[0])
        chunk_fragment = rl_spec._flat_fragment(spec)
        rows = int(env.block_sizes[reduction_block_id].numel)
        most_threads: dict[int, int] = {}
        for block_id in (tile_block_id, reduction_block_id):
            fragment = spec.num_threads.block_id_lookup(block_id)._fragment(spec)
            if not isinstance(fragment, NumThreadsFragment):
                # Thread counts the search surface pins take no seed.
                return []
            most_threads[block_id] = min(MAX_THREADS_PER_BLOCK, fragment.high)
        host_function = device_ir.host_function
        assert host_function is not None
        # The base pointer's proof looks a tensor that is no kernel argument
        # up in the host function, which codegen has current and the seed
        # hooks do not.
        with host_function:
            packets = cls._packets(
                env, tile_block_id, source, tile_loads, tile_stores, columns, rows
            )
        seeds: list[Config] = []
        for packet in packets:
            tile_threads = columns // packet
            if tile_threads > most_threads[tile_block_id]:
                continue
            reduction_threads = min(
                next_power_of_2(-(-rows // cls.ROWS_PER_THREAD)),
                MAX_THREADS_PER_BLOCK // tile_threads,
                most_threads[reduction_block_id],
            )
            # The rows a thread walks per chunk, all of their loads issued
            # before the first add.  A reduction of fewer rows than its
            # threads walk runs in one pass of a chunk clamped to its power
            # of two, the full-extent chunk.
            lanes = min(
                cls.ROWS_PER_THREAD, next_power_of_2(-(-rows // reduction_threads))
            )
            chunk = reduction_threads * lanes
            if not (
                chunk_fragment.low <= chunk <= chunk_fragment.high
                and (chunk < rows or chunk == rl_spec._full_extent_chunk())
            ):
                continue
            seeds.append(
                Config.from_dict(
                    {
                        "block_sizes": _seq_config_list(
                            spec.block_sizes, {tile_block_id: columns}
                        ),
                        "num_threads": _seq_config_list(
                            spec.num_threads,
                            {
                                tile_block_id: tile_threads,
                                reduction_block_id: reduction_threads,
                            },
                        ),
                        "cute_vector_widths": _seq_config_list(
                            spec.cute_vector_widths,
                            {tile_block_id: packet, reduction_block_id: 1},
                        ),
                        "reduction_loops": [chunk],
                        "cute_vloop_sink": packet > 1,
                        "cute_lane_unroll": lanes,
                    }
                )
            )
        return dedupe_configs(seeds)
