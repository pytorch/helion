from __future__ import annotations

import math
from typing import TYPE_CHECKING
from typing import cast

import sympy
import torch

from .....autotuner.config_fragment import EnumFragment
from .....language.memory_ops import load as language_load
from .....runtime.config import Config
from ....autotuner_heuristics.common import dedupe_configs
from ....autotuner_heuristics.registry import AutotunerHeuristic
from ....compile_environment import _symint_sympy_expr
from ....loop_dependency_checker import memory_write_target
from ...emitters.lane_packets import _CUTE_VECTOR_UNROLL_DTYPES
from .cute import CuteStridedReductionHeuristic
from .cute import _device_num_sm
from .cute import _load_operands
from .cute import _seed_memory_op_facts
from .cute_column_per_sm import _reads_own_base
from .cute_launch_bounds import MIN_BLOCKS_KEY

if TYPE_CHECKING:
    from ....compile_environment import CompileEnvironment
    from ....device_ir import DeviceIR


class CuteStridedLaunchBoundHeuristic(AutotunerHeuristic):
    """Twins of the first strided-reduction seeds under the launch bound that
    keeps their grid resident (``cute_min_blocks_per_mp``).

    The seeds of ``CuteStridedReductionHeuristic`` unroll each reduction
    thread's rows so that every load is issued before the first add
    (``cute_lane_unroll``), and the PTX has them in that order.  Without a
    launch bound ptxas undoes part of it: it holds the registers near what
    full occupancy leaves a thread (32 to 35 for the seeds of an fp32 sum,
    where an SM's 65536 over its 2048 threads is 32), and moves the uses of
    the first loads ahead of the later ones, so a thread waits on a few
    loads at a time (about four of a seed's eight packets).
    ``.minnctapersm N`` is its register budget, ``65536 / (threads per CTA *
    N)``: under one it can take registers up to the budget to issue the
    loads of a straight-line block ahead of their uses, and the register
    count it ends at is what bounds the CTAs an SM holds.  A bf16 Welford
    partial sum (four reduction threads of 32 rows each, 128 threads a CTA,
    no cache hints) assembles to the same 472 instructions with 9 loads in
    flight at 32 registers unbounded, 33 at 90 registers under a bound of 1
    to 4, and 32 at 64 registers under a bound of 8, where it read 4.48 us
    against 6.13 unbounded on B200.

    What a bound does to a kernel can be read off the two cubins, and that
    predicts the timing.  Of 605 pairs of configs that full searches of 23
    better-benchmark strided reductions timed with and without a bound
    (one process a kernel, B200, L2 flushed before every call), the bound
    left the code as it was in 115 (time ratio 0.999), kept the loads in
    flight and the waves in 209 (0.994), put 1.5 times the loads or more in
    flight in 249, and spilled in 18 (1.76).  The deeper loads read 0.904
    where the grid stayed in as many waves (94 pairs, 78% of them 3% or more
    faster) and 0.980 where the registers cost it a wave (155 pairs); a wave
    more without them read 1.33 (14 pairs).

    So the bound is seeded where the wave count is known to stay: the
    smallest count the search offers that holds the whole grid, the CTAs
    over the SM count, which is also the largest register budget that does.
    Twins of the first two seeds it applies to, appended after every other
    seed (``postprocess_seed_configs``), both the compiler's pick
    (``ConfigSpec.autotuner_lead_seeds``); the seeds themselves stay.  On
    B200 the twins read 0.75 to 0.93 of their seeds (the bf16 column partial
    sums of better-benchmark, [16, 256, 8192], [64, 128, 1024] and twice
    [128, 128, 768]: seven seeds, each beside its twin in one process), and
    the first twin 0.93 to 1.08 of the config a full search chose, where
    the best seed timed beside it read 1.03 to 1.19.  In the processes that
    read the searches' configs again, the first twin read 0.79 to 0.89 of
    its seed on two of the kernels and 0.95 and 0.99 on a third (the 3.5 us
    [128, 128, 768] sum, in one of its two jobs).

    As the time of the config ``HeuristicSearch`` returns over that of the
    full search's config, both read in one process, those four kernels read
    a geomean of 1.075 without the twins and 1.022 with them at 10 timed
    configs, 1.078 and 0.987 at 100.  Two of them carry it, and the bound
    accounts for one.  On [16, 256, 8192] the search without the twins ends
    on a seed under its own move to a bound of 2 (1.03 and 1.05 in two
    processes) and with them on the first twin (0.97 and 0.98; 1.11 to 0.96
    at 100).  On [128, 128, 768] in one of its jobs the search without the
    twins returns a seed that reads 1.37 and 1.40, behind the seed the first
    twin bounds (1.17 and 1.22), and with them that twin (1.16 and 1.17;
    1.37 to 1.08 at 100): most of that is the search's choice among the
    seeds it had, 1 to 5% the bound.  On the other two the search's own
    move to a bound of 2 already reached a bounded seed, and they stay
    within 2%.

    Partial sums of int32 and int16 gain as those of floats do: over six
    shapes on a B200, with and without a store of the slab, 40 twins ran
    1.12 times as fast as their seeds (geometric mean, 0.88 to 2.60), and
    1.10 times (0.89 to 2.14) in fp32 and bf16.

    Only where that was measured and the registers are known to be there:

    - a grid axis beside the tile.  With the tile as its one axis a narrow
      fp32 column sum has the seeds of ``CuteColumnPerSmHeuristic``, and
      the full searches' pairs of four such kernels gained nothing from
      deeper loads (0.99 to 1.08, 14 pairs).
    - one grid loop.  Two loops on the same registered block sizes are one
      tile-loop path, and their launch is the sum of their grids, which the
      count below would take for one of them.
    - a grid that one wave holds at a count the search offers, up to
      ``MAX_BOUND`` (the counts the twins were measured at), at
      ``BOUND_THREADS`` threads an SM or fewer: a budget of 64 registers,
      twice what these seeds take unbounded.  Past it the bound has little to
      give, and a count under the registers a thread needs is paid in
      spills (a kernel of 125 registers a thread bounded to 64: 333 spill
      instructions, 2.6 times the time).  A grid of more CTAs than that
      keeps the search's own move: there the registers cost waves, and what
      the deeper loads return varied from 0.71 to 1.12 by kernel.  The grid
      and the threads are those of the config that runs: normalization
      raises a seed's block size to a registered minimum, and the grid that
      launches is as much smaller.
    - every load on every grid axis, and none through an expanded dim (a
      stride of zero).  A per-column operand (the statistics of a BatchNorm
      beside the slab) is held in registers across the row loop, a packet's
      lanes of it per thread, and the kernel measured with four of them is
      the one that spills above.  One expanded along the splits is the same
      operand.  An operand of a value per split and column passes; none was
      timed.
    - no atomic.  Its target is not among the loads and stores that the
      value condition below reads, and no kernel with one was timed.
    - no argmin or argmax.  Codegen refuses an indexed reduction the sunk
      layout these seeds ask for (``VloopSinkLayoutRefused``), and what it
      renders has its loads ahead without a bound: on CPU the twins of a
      bf16 argmax assembled to their seeds' code at [16, 256, 8192] and
      kept their seeds' 16 loads in flight at [64, 128, 768] and
      [128, 128, 768].
    - values of ``VALUE_BYTES`` bytes at most, loaded and stored.  This is
      a proxy for the one kernel that lost, not a limit derived from the
      registers.  The Welford partials above (two fp64 sums about a pivot
      row, stored in fp64) take 80 and 74 registers a thread unbounded at
      the first two seeds, past the 64 this gate grants, and those are not
      that kernel's seeds: their first twin read 0.74 of its seed and
      still 1.4 times the kernel's best seed (4-byte packets, 512 threads a
      CTA), and as lead seeds the twins cost a 10-config search the move
      that finds its config (1.33 against 1.14 of the full search's config,
      in two searches).  The dtypes of its loads and stores are what tells
      that kernel from the measured ones.  A sum taken in fp64 and stored
      in fp32 passes (on CPU 40 to 52 registers unbounded, 64 to 146 under
      the bound, no spills), and so does a kernel of several 4-byte sums:
      neither was timed.
    - the loads of the measured seeds ahead of a thread's first add:
      ``UNROLL`` rows of ``PACKET_BYTES`` each, 32 registers, where ptxas
      keeps about four such packets in flight unbounded.  A shorter unroll
      (a reduction of fewer rows than a seed's threads walk in ``UNROLL``)
      has nothing to gain.  A narrower packet (rows of a 16-bit input that
      are only 4-byte aligned) was not timed: on CPU three such seeds held
      13 to 17 of their one-register loads in flight unbounded, and the
      bound took one of them to 16 and two to 32.  Nor was a load that
      codegen leaves scalar.  Codegen takes a load that the tile indexes
      as packets where the load has a packet's layout: the tile on the
      tensor's first dim of unit stride, that dim longer than one element
      (the tile's index into a dim of one is rendered as 0), and the base
      and the other strides multiples of the packet.  It also asks that
      every lane of a packet execute the load, which one under an
      ``extra_mask`` is not proven to.  The strided heuristic checks the
      layout alone, and of one load
      (``CuteStridedReductionHeuristic._loads_packets``): it plants a seed
      where some load of the tile's row loop has that layout at the seed's
      width, and every seed where it cannot read a load's subscript.  So
      a kernel whose one slab starts at an odd column, or whose splits
      step by one element as its columns do, has no seed to bound.  Here
      the same check is made of every load that the tile indexes, which
      repeats the strided heuristic's for an unmasked slab alone, and the
      masks and the subscripts are read too (``_tile_loads``).  A kernel
      with a masked load, alone or beside others, with a second slab that
      has no packet's layout, or with a load whose subscript is not read
      can keep its strided seeds, and gets no twin.  Nor does one with a
      bool load, which that check passes as one packed integer: the
      integer has no predicated load, so under the mask of a chunk that
      does not fill the rows codegen leaves the bool scalar beside the
      slab's packets, and no kernel with one was timed, whole chunks or
      not.
    - static extents, none of them empty: the grid is counted from them.
    - seeds to bound: where the ranked pass planted none of the strided
      heuristic's (it declined, or its builder failed and was skipped),
      there is no twin.
    - no ``autotune_config_overrides``.  A search layers the user's
      overrides over every seed it transfers, and they can change the grid
      the bound was counted from, the threads, the loads read here or the
      bound itself: what it would time is no measured twin.
    """

    name = "cute_strided_launch_bound"
    backend = "cute"
    # The bound is the grid's CTAs over the SM count.
    CACHE_SPECIALIZATION_FACTS = frozenset({"device_num_sm"})

    KEY = MIN_BLOCKS_KEY
    # Resident threads an SM holds under the bound at most: 64 registers each.
    BOUND_THREADS = 1024
    # The largest count seeded: the twins were measured at the counts the
    # search offered then, up to 10.  The count for a one-warp CTA (32,
    # which the search offers too) would bound a seed of a tile of 32
    # columns or fewer (four tile threads by eight reduction threads) whose
    # grid takes 11 to 32 CTAs an SM; no such twin was timed, and a twin is
    # a lead seed, the compiler's pick.
    MAX_BOUND = 10
    # Rows of loads a seed issues ahead of its first add, at least, and the
    # bytes of each (the widest packet a tile thread loads).
    UNROLL = 8
    PACKET_BYTES = 16
    # The widest value the kernel loads or stores.
    VALUE_BYTES = 4
    # Twins seeded, each a lead seed (a kernel has two at most).
    MAX_SEEDS = 2

    @classmethod
    def _bound(
        cls,
        env: CompileEnvironment,
        device_ir: DeviceIR,
        seed: Config,
        choices: list[int],
        num_sm: int,
        tile_block_id: int,
        source: torch.Tensor,
        tile_loads: list[tuple[torch.Tensor, int]],
    ) -> int | None:
        """The smallest of ``choices`` that keeps every CTA of ``seed``'s
        grid resident, or None where the seed's CTAs would hold more than
        ``BOUND_THREADS`` threads an SM under it, where its lane loop issues
        fewer than ``UNROLL`` rows ahead, where its tile threads load
        packets of ``source`` narrower than ``PACKET_BYTES`` or codegen
        leaves one of ``tile_loads`` scalar at their width, where one of
        them is a bool load (packed bytes, which stay scalar under a
        chunk's mask), where one of
        them is a view that the wrapper takes of an argument
        (``_reads_own_base``; ``get_seed_configs`` asks the same of the
        stores' targets), or where its
        lowered code loads or stores a value wider than ``VALUE_BYTES`` or
        has a load that leaves out a grid axis or indexes an expanded dim.
        The grid, the threads, the unroll and the packet are read from the
        seed as normalized, the config that runs."""
        spec = env.config_spec
        normalized = spec.normalized_config(seed)
        config = normalized.config
        packet = spec.cute_vector_widths.config_get(
            cast("list[int]", config["cute_vector_widths"]), tile_block_id, 1
        )
        packet_bytes = packet * source.dtype.itemsize
        if (
            cast("int", config["cute_lane_unroll"]) < cls.UNROLL
            or packet_bytes < cls.PACKET_BYTES
        ):
            return None
        host_function = device_ir.host_function
        assert host_function is not None
        # The base pointer's proof looks a tensor that is no kernel argument
        # up in the host function, which codegen has current and the seed
        # hooks do not.
        with host_function:
            if not all(
                # The dtypes with a vector load.  ``_loads_packets`` also
                # passes a bool load, as one packed integer, which has no
                # predicated load: codegen leaves it scalar under the mask
                # of a chunk that does not fill the rows.
                tensor.dtype in _CUTE_VECTOR_UNROLL_DTYPES
                and CuteStridedReductionHeuristic._loads_packets(
                    env, tensor, tile_dim, packet
                )
                # The measured twins exclude views of arguments.
                and _reads_own_base(env, tensor)
                for tensor, tile_dim in tile_loads
            ):
                return None
        blocks = cast("list[int]", config["block_sizes"])
        threads = math.prod(cast("list[int]", config["num_threads"]))
        ctas = math.prod(
            -(-item.size_hint // block)
            for item, block in zip(spec.block_sizes, blocks, strict=True)
        )
        need = -(-ctas // num_sm)
        bound = min((choice for choice in choices if choice >= need), default=None)
        if bound is None or bound * threads > cls.BOUND_THREADS:
            return None
        grid_block_ids = {item.block_id for item in spec.block_sizes}
        facts = _seed_memory_op_facts(device_ir, normalized)
        if facts is None:
            return None
        if not all(
            fact.dtype is not None
            and fact.dtype.itemsize <= cls.VALUE_BYTES
            and (
                fact.kind != "load"
                or (
                    grid_block_ids <= set(fact.subscript_block_ids)
                    and 0 not in fact.subscript_strides
                )
            )
            for fact in facts
        ):
            return None
        return bound

    @staticmethod
    def _tile_loads(
        env: CompileEnvironment,
        device_ir: DeviceIR,
        grid: tuple[int, ...],
        tile_block_id: int,
    ) -> list[tuple[torch.Tensor, int]] | None:
        """The loads that the tile indexes, each as its tensor and the dim
        of it that the tile indexes, or None where codegen leaves a load
        scalar whatever its tensor's layout: one under an ``extra_mask``
        (the sink pass widens a load only where every lane of a packet
        executes it, which is not proven here), one whose subscript has an
        index that is no slice, grid tile or integer (a ``None``, the tensor
        index of a gather), or one that the tile indexes at two dims."""
        # Imported here: device_ir imports the backends while it is initialized.
        from ....device_ir import ReductionLoopGraphInfo

        tiles = {
            _symint_sympy_expr(env.block_sizes[block_id].var): block_id
            for block_id in grid
        }
        tile_loads: list[tuple[torch.Tensor, int]] = []
        for info in device_ir.graphs:
            if isinstance(info, ReductionLoopGraphInfo):
                # The rolled form of the grid body's statements.
                continue
            for node in info.graph.nodes:
                if node.op != "call_function" or node.target is not language_load:
                    continue
                tensor, subscript = _load_operands(node)
                if (
                    tensor is None
                    or not isinstance(subscript, (list, tuple))
                    or (len(node.args) > 2 and node.args[2] is not None)
                ):
                    return None
                tile_dims = []
                for dim, index in enumerate(subscript):
                    value = (
                        index.meta.get("val")
                        if isinstance(index, torch.fx.Node)
                        else index
                    )
                    if isinstance(value, torch.SymInt):
                        block_id = tiles.get(_symint_sympy_expr(value))
                        if block_id is None:
                            return None
                        if block_id == tile_block_id:
                            tile_dims.append(dim)
                    elif not isinstance(value, slice) and type(value) is not int:
                        return None
                if len(tile_dims) > 1:
                    return None
                if tile_dims:
                    tile_loads.append((tensor, tile_dims[0]))
        return tile_loads

    @staticmethod
    def _stored_tensors(device_ir: DeviceIR) -> list[torch.Tensor | None]:
        """The tensor each store of the kernel writes (None for a stack
        tensor's, which is whatever memory its device pointers name)."""
        # Imported here: device_ir imports the backends while it is initialized.
        from ....device_ir import ReductionLoopGraphInfo

        return [
            _load_operands(node)[0]
            for info in device_ir.graphs
            # The rolled form repeats the grid body's statements.
            if not isinstance(info, ReductionLoopGraphInfo)
            for node in info.graph.nodes
            if node.op == "call_function" and memory_write_target(node) is not None
        ]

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
        spec = env.config_spec
        # The twins bound seeds that the ranked pass planted.  The strided
        # heuristic plants none where it reads every load of the tile's row
        # loop and none has a packet's layout at a seed's width
        # (``_loads_packets``), and the ranked pass skips a heuristic whose
        # builder fails; this pass runs behind it, where a failure of that
        # builder would fail the bind.
        if CuteStridedReductionHeuristic.name not in spec.autotuner_heuristics:
            return []
        # A search layers the user's overrides over every seed it transfers
        # (``ConfigGeneration.transfer_seed``): the grid, the threads, the
        # loads or the bound itself can be other than what is read here.
        if env.settings.autotune_config_overrides:
            return []
        fragment = spec._flat_fields().get(cls.KEY)
        grid = tuple(item.block_id for item in spec.block_sizes)
        # Two axes or more, and every axis of the kernel's one loop among
        # them: an axis with a fixed block size has no entry in
        # ``block_sizes``, and the grid could not be counted without it.
        # Two grid loops on the same registered block sizes are one path
        # and launch the sum of their grids, so the roots are counted too.
        # An atomic's target is not among the loads and stores ``_bound``
        # reads.
        if (
            len(grid) < 2
            or len(device_ir.root_ids) != 1
            or [[set(nest) for nest in path] for path in spec.cute_tile_loop_paths]
            != [[set(grid)]]
            or not isinstance(fragment, EnumFragment)
            or device_ir.has_atomic_ops()
        ):
            return []
        choices = sorted(
            choice
            for choice in fragment.choices
            if type(choice) is int and 0 < choice <= cls.MAX_BOUND
        )
        match = CuteStridedReductionHeuristic._match(env, device_ir)
        if match is None or not choices:
            return []
        tile_block_id, reduction_block_id, source = match
        # An argmin or argmax is refused the sunk layout the seeds ask for,
        # and its loads are ahead without a bound.
        if reduction_block_id in spec.cute_indexed_reduction_block_ids:
            return []
        # A block size has no size (and ``numel`` asserts one) where its
        # extent is data-dependent; an empty grid has no CTA to bound.
        if not all(
            isinstance(env.block_sizes[block_id].size, (int, torch.SymInt))
            and isinstance(env.block_sizes[block_id].numel, (int, sympy.Integer))
            and int(env.block_sizes[block_id].numel) > 0
            for block_id in (*grid, reduction_block_id)
        ):
            return []
        num_sm = _device_num_sm(env)
        if num_sm is None or num_sm <= 0:
            return []
        tile_loads = cls._tile_loads(env, device_ir, grid, tile_block_id)
        if tile_loads is None or not any(tensor is source for tensor, _ in tile_loads):
            return []
        host_function = device_ir.host_function
        assert host_function is not None
        # A store of the tile leaves the sunk loop as a packet too: no twin
        # where a store's target is a view that the wrapper takes of an
        # argument, or a stack tensor's memory (``_bound`` asks the same of
        # the loads).
        with host_function:
            if not all(
                target is not None and _reads_own_base(env, target)
                for target in cls._stored_tensors(device_ir)
            ):
                return []
        seeds: list[Config] = []
        for seed in CuteStridedReductionHeuristic.get_seed_configs(env, device_ir):
            bound = cls._bound(
                env,
                device_ir,
                seed,
                choices,
                num_sm,
                tile_block_id,
                source,
                tile_loads,
            )
            if bound is not None:
                seeds.append(Config.from_dict({**seed.config, cls.KEY: bound}))
            if len(seeds) == cls.MAX_SEEDS:
                break
        return dedupe_configs(seeds)
