from __future__ import annotations

from typing import TYPE_CHECKING
from typing import cast

import sympy
import torch

from .....autotuner.config_fragment import NumThreadsFragment
from .....autotuner.config_spec import _CUTE_LANE_UNROLL_CHOICES
from .....language.memory_ops import load as language_load
from .....language.memory_ops import store as language_store
from .....runtime.config import Config
from ....autotuner_heuristics.registry import AutotunerHeuristic
from ....compile_environment import _symint_sympy_expr
from ....loop_dependency_checker import memory_write_target
from ...flat_gather_lane import _packet_layout_aligned
from ...reduction_lanes import WARP_THREADS
from ...target_facts import widest_packet_bytes
from ...unroll_lane_loads import _MAX_UNROLLED_LANES
from .cute import CuteStridedReductionHeuristic
from .cute import _device_num_sm
from .cute import _load_operands
from .cute import _seq_config_list
from .cute_column_per_sm import _reads_own_base

if TYPE_CHECKING:
    from .....autotuner.config_spec import ReductionLoopSpec
    from ....autotuner_heuristics.registry import CompilerHeuristicSpecializationFact
    from ....compile_environment import CompileEnvironment
    from ....device_ir import DeviceIR


class CuteTransposedSlabReductionHeuristic(AutotunerHeuristic):
    """Seed a thread per column for a column reduction that stores the slab
    it reduces transposed.

    A column reduction is ``out[tile] = x[:, tile].sum(0)``: the kernel's one
    tile on the input's stride-1 dim, its one rolled reduction along a
    strided dim (``CuteStridedReductionHeuristic.strided_reduction``).  A
    body that also stores the slab ``x[:, tile]`` moves the whole input, and
    which layout coalesces that traffic follows from where the stores have
    the reduction's rows:

    - on a strided dim, as the load has them (``copy[:, tile] = slab``),
      every access is contiguous along the tile, and the seeds of
      ``CuteStridedReductionHeuristic`` put the tile's packets on the low
      thread axis under the reduction (``cute_vloop_sink``);
    - on their stride-1 dim (``copy_t[tile, :] = slab.permute(1, 0)``), the
      store wants its packets along the reduction, which no thread of that
      layout has: each of them holds a few columns of one row, and stores
      them as single elements into as many rows of ``copy_t``.

    Such a kernel is the pad-and-transpose of an LM head's logits gradient
    in better-benchmark (bf16 ``[16384, 50265]``: loaded once, stored padded
    and stored transposed, 1.6 GB in and 3.3 GB out, summed per column).
    Its seeds were the row seeds of the transposed store, one column per
    CTA, and the strided reduction's none (no packet divides 50265
    columns): 7.5 times the best known config on B200 for the best of them,
    each load a line of the input for two bytes.  This heuristic seeds the
    layout that coalesces both sides, the one
    ``CuteTransposedStoreSeedsHeuristic`` seeds for a pointwise transposed
    copy:

    - ``TILE_THREADS`` columns per CTA with a thread each and one reduction
      thread, so thread axis 0 runs along the tile and every load and
      untransposed store of a warp covers adjacent columns of one row
      (whole 32-byte sectors);
    - each thread's rows as vectors of the transposed store's widest packet
      (32 bytes from sm_100 on), so the transposed rows are stored a sector
      at a time;
    - as many of those vectors' loads issued before the first store as the
      unroll pass admits (``cute_lane_unroll``: ``_MAX_UNROLLED_LANES``
      loads a thread).

    Measured on that kernel on B200, as the time over that of the best known
    config read in the same process: 0.99 to 1.03 for this layout at 32, 64
    and 128 columns per CTA, and with one ingredient put back at a time (at
    128 columns):

    - the transposed store's packet: 16 bytes 1.22, 8 bytes 1.66, 4 bytes
      2.65 (with 32 loads issued first), single elements 6.10 (with 16);
    - the loads issued first: 32 a thread 1.06, none (each load after the
      stores of the row before it) 5.75;
    - the tile: 16 columns 1.38, 8 columns 1.92, 256 columns 1.12;
    - two reduction threads, which take thread axis 0: 1.20;
    - the rows per chunk: 64 to 4096 within 3%.

    As the time of the config ``HeuristicSearch`` returns over that of the
    full search's config, both read in one process: 6.40 without the seed
    and 0.93 with it at 10 timed configs, 1.90 and 0.92 at 100.

    The seed is appended after every seed above it in
    ``postprocess_seed_configs`` and is the compiler's pick
    (``ConfigSpec.autotuner_lead_seeds``).

    Only for the structure that was measured (``_match``, ``_seed``, and
    the grid's size in ``get_seed_configs``):

    - one tile, static extents, a reduction of more rows than a chunk
      (``CHUNK_ROWS``) that is no argmin or argmax;
    - a grid of at least ``MIN_CTAS_PER_SM`` of the seed's CTAs per SM.
      The layout's threads are the columns, a warp of them to a CTA: the
      kernel it was measured on launches 10.6 CTAs per SM, and the corpus
      has no narrower kernel of this structure to time a smaller grid on.
      Small grids are where the neighbours' layouts lose (a column sum on
      256 CTAs read 6.5 times the one on 1152 CTAs of as many threads,
      ``CuteStridedReductionHeuristic._narrow_tile_shape``; packed rows on
      fewer than 8 CTAs per SM 8.1 times their best configs,
      ``CuteFlooredPacketRowHeuristic``, whose bound this is), so a kernel
      of fewer columns keeps its seeds, as does one on a device whose SM
      count is not known;
    - every access with a slice in its subscript is a load or a store
      without an ``extra_mask`` that takes the tile and the reduction's
      full slice and nothing else but integers, of a bf16 or fp16 tensor
      (``SLAB_DTYPES``): the loads with the tile on their stride-1 dim, at
      least one store with the slice on its own (a transposed store).  A
      transposed load beside the matched one, a masked or atomic access of
      the slab and an fp32 slab were not measured;
    - every transposed store with the slice as its last index and no other
      dim of stride 1 (``copy_t[tile, :]``, or with integers ahead of the
      slice): the form that was measured, whose rows the lowering stores
      as packets.  Rows ahead of the tile in a column-major view
      (``copy_t[:, tile]``) are stored as packets as well, but the layout
      was not measured on them; rows behind a unit dim of stride 1 are
      stored an element at a time;
    - every other load, store and atomic on the tile's columns alone (a
      gather or scatter beside the slab leaves no single layout to seed);
    - a transposed store that takes packets, at the widest power of two
      that divides the reduction's extent and that every transposed store
      is proven aligned at (``_vector``); a kernel whose transposed rows
      take none gets no seed.  Nor does one that stores them into a view
      the wrapper takes of an argument (``_reads_own_base``): the base
      proof can place such a view wrongly (``KNOWN_GAPS.md``,
      cute-packet-base-proof-places-views-on-the-stand-in), and the other
      seeds store these rows an element at a time, so the seed would be
      the kernel's one config timed for certain, right after the default,
      whose packets can fault.

    A kernel whose stores all have the rows strided keeps its seeds: with a
    thread per column and no packet to gain along the reduction, a padded
    copy beside the column sum (bf16 ``[32768, 30522]``) read 1.50 of its
    best known config, against 1.10 for the best sunk-packet seed.  What a
    transposed store costs the sunk packets was not timed directly (the one
    kernel has no packet to sink): the single-element transposed stores
    above are the stores that layout would issue.
    """

    name = "cute_transposed_slab_reduction"
    backend = "cute"
    # The grid's CTAs per SM decide whether the seed is emitted, so every
    # kernel that passes the other gates is keyed on the count
    # (``register_facts``), with or without the seed.
    CACHE_SPECIALIZATION_FACTS = frozenset({"device_num_sm"})

    # The dtypes of a slab: bf16 as measured, and fp16, whose packets and
    # traffic are the same bytes.
    SLAB_DTYPES = (torch.bfloat16, torch.float16)
    # Columns per CTA, a thread each: a warp of adjacent columns.
    TILE_THREADS = WARP_THREADS
    # The fewest of those CTAs per SM of a grid that gets the seed.
    MIN_CTAS_PER_SM = 8
    # Rows per chunk of the one reduction thread.
    CHUNK_ROWS = 1024

    @classmethod
    def _match(
        cls, env: CompileEnvironment, device_ir: DeviceIR
    ) -> tuple[int, int, list[tuple[torch.Tensor, int]]] | None:
        """``(tile_block_id, reduction_block_id, transposed stores)`` for a
        strided reduction (``CuteStridedReductionHeuristic.strided_reduction``)
        of one grid tile and static extents whose body stores the slab
        transposed: each transposed store as its tensor and the dim the
        reduction's slice indexes, which is the tensor's last dim and its
        one stride-1 dim."""
        # Imported here: device_ir imports the backends while it is initialized.
        from ....device_ir import ReductionLoopGraphInfo

        spec = env.config_spec
        match = CuteStridedReductionHeuristic.strided_reduction(env, device_ir)
        if match is None:
            return None
        tile_block_id, reduction_block_id, _source = match
        # One tile: the matched tile is the only axis of the kernel's one
        # loop, counting an axis with a fixed block size (which has no entry
        # in ``block_sizes``).
        # Two grid loops on one registered block size are one path and one
        # block size, so the roots are counted too.
        if (
            len(device_ir.root_ids) != 1
            or len(spec.block_sizes) != 1
            or spec.cute_tile_loop_paths != (((tile_block_id,),),)
        ):
            return None
        # A block size has no size (and ``numel`` asserts one) where loops
        # of different extents share it or its extent is data-dependent.
        if not all(
            isinstance(env.block_sizes[block_id].size, (int, torch.SymInt))
            and isinstance(env.block_sizes[block_id].numel, (int, sympy.Integer))
            for block_id in (tile_block_id, reduction_block_id)
        ):
            return None
        # An argmin or argmax combines its lanes within one warp, in chunks
        # of a warp's rows at most.
        if reduction_block_id in spec.cute_indexed_reduction_block_ids:
            return None
        tile_symbol = _symint_sympy_expr(env.block_sizes[tile_block_id].var)
        rows = int(env.block_sizes[reduction_block_id].numel)
        transposed: list[tuple[torch.Tensor, int]] = []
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
                tensor, subscript = _load_operands(node)
                # One index per dim: besides a slice, the tile or an integer.
                if (
                    tensor is None
                    or not isinstance(subscript, (list, tuple))
                    or len(subscript) != tensor.ndim
                ):
                    return None
                tile_dim: int | None = None
                slice_dim: int | None = None
                for dim, index in enumerate(subscript):
                    value = (
                        index.meta.get("val")
                        if isinstance(index, torch.fx.Node)
                        else index
                    )
                    if isinstance(value, slice):
                        if value != slice(None) or slice_dim is not None:
                            return None
                        slice_dim = dim
                    elif isinstance(value, torch.SymInt):
                        if (
                            _symint_sympy_expr(value) != tile_symbol
                            or tile_dim is not None
                        ):
                            return None
                        tile_dim = dim
                    elif type(value) is not int:
                        return None
                if slice_dim is None:
                    # The tile's columns alone.
                    continue
                # A slab: the tile and the reduction's rows, laid out as the
                # matched load has them or the other way round.
                size = tensor.size(slice_dim)
                if (
                    tile_dim is None
                    or not isinstance(size, int)
                    or size != rows
                    or tensor.dtype not in cls.SLAB_DTYPES
                ):
                    return None
                tile_stride = tensor.stride(tile_dim)
                row_stride = tensor.stride(slice_dim)
                if not (isinstance(tile_stride, int) and isinstance(row_stride, int)):
                    return None
                # A load or a store without an ``extra_mask``, no atomic:
                # ``load(tensor, index, extra_mask, eviction_policy)``,
                # ``store(tensor, index, value, extra_mask)``.
                if node.target is language_load:
                    extra_mask = node.args[2]
                elif node.target is language_store:
                    extra_mask = node.args[3]
                else:
                    return None
                if extra_mask is not None:
                    return None
                if tile_stride == 1 and row_stride > 1:
                    continue
                if not (
                    row_stride == 1
                    and tile_stride > 1
                    and node.target is language_store
                ):
                    return None
                # The form that was measured: the slice the store's last
                # index, on the tensor's one stride-1 dim, the first of
                # which the lowering takes for the lanes
                # (``memory_ops._cute_vector_load_ctx``).  Not the rows of
                # ``copy_t[:, tile]`` in a column-major view, which a
                # rolled reduction's packet store takes as well
                # (``lane_packets._cute_register_reduction_unroll_vec_store``
                # puts the lane base at the lanes' own index) but which
                # were not measured, nor rows behind a unit dim of stride
                # 1, which are stored an element at a time.
                leading_strides = [tensor.stride(dim) for dim in range(slice_dim)]
                if slice_dim != tensor.ndim - 1 or not all(
                    isinstance(stride, int) and stride != 1
                    for stride in leading_strides
                ):
                    return None
                transposed.append((tensor, slice_dim))
        if not transposed:
            return None
        return tile_block_id, reduction_block_id, transposed

    @classmethod
    def _vector(
        cls,
        env: CompileEnvironment,
        device_ir: DeviceIR,
        reduction_block_id: int,
        transposed: list[tuple[torch.Tensor, int]],
    ) -> int:
        """The elements of the vectors a thread takes along the reduction:
        the widest packet of the transposed stores (``widest_packet_bytes``
        of the widest element among them), narrowed to the widest power of
        two that the config admits, that divides the reduction's extent (no
        vector straddles it) and that the lowering stores as one packet in
        every transposed store (``memory_ops._cute_vector_load_ctx``: the
        rows on the tensor's one stride-1 dim, which ``_match`` has in the
        last index, the tensor's base and the strides of its other dims,
        unit dims aside, multiples of the packet; ``SLAB_DTYPES`` are
        dtypes it stores as vectors); 1 when there is none, and where a
        transposed store's tensor is a view that the wrapper takes of an
        argument, whose base the proof can read wrongly
        (``_reads_own_base``)."""
        spec = env.config_spec
        rows = int(env.block_sizes[reduction_block_id].numel)
        widths = spec.cute_vector_widths.block_id_lookup(reduction_block_id)
        choices = cast("tuple[int, ...]", widths._fragment(spec).choices)
        vec = widest_packet_bytes(spec.target_device_capability) // max(
            tensor.dtype.itemsize for tensor, _ in transposed
        )
        host_function = device_ir.host_function
        assert host_function is not None
        # The packet proof reads the stored tensors' provenance from the
        # host function, which codegen has current and the seed hooks do not.
        with host_function:
            if not all(_reads_own_base(env, tensor) for tensor, _ in transposed):
                return 1
            while vec >= 2 and not (
                vec in choices
                and rows % vec == 0
                and all(
                    _packet_layout_aligned(env, tensor, lane_dim, vec)
                    for tensor, lane_dim in transposed
                )
            ):
                vec //= 2
        return vec

    @classmethod
    def register_facts(
        cls, env: CompileEnvironment, device_ir: DeviceIR
    ) -> frozenset[CompilerHeuristicSpecializationFact]:
        """The SM count, for every kernel that passes the gates other than
        the count (``_seed``), with or without the seed: a binding whose grid
        was too small for one device's SMs would serve a device of fewer, on
        which the family seeds.  None with the heuristics disabled, which
        seed nothing."""
        if (
            env.settings.disable_autotuner_heuristics
            or cls._seed(env, device_ir) is None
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
        planned = cls._seed(env, device_ir)
        if planned is None:
            return []
        # The grid of the seed's tiles: too few of them per SM leave the
        # device idle.
        num_sm = _device_num_sm(env)
        if num_sm is None or planned[1] < cls.MIN_CTAS_PER_SM * num_sm:
            return []
        return [planned[0]]

    @classmethod
    def _seed(
        cls, env: CompileEnvironment, device_ir: DeviceIR
    ) -> tuple[Config, int] | None:
        """The seed and the CTAs of its grid (the last tile may be partial)
        for a kernel that passes every gate but the SM count's."""
        match = cls._match(env, device_ir)
        if match is None:
            return None
        tile_block_id, reduction_block_id, transposed = match
        spec = env.config_spec
        if not spec.supports_config_key("cute_lane_unroll"):
            return None
        columns = cls.TILE_THREADS
        tile_fragment = spec.block_sizes.block_id_lookup(tile_block_id)._fragment(spec)
        if not tile_fragment.low <= columns <= tile_fragment.high:
            return None
        ctas = -(-int(env.block_sizes[tile_block_id].numel) // columns)
        vec = cls._vector(env, device_ir, reduction_block_id, transposed)
        if vec < 2:
            return None
        for block_id, threads in ((tile_block_id, columns), (reduction_block_id, 1)):
            fragment = spec.num_threads.block_id_lookup(block_id)._fragment(spec)
            # Thread counts the search surface pins take no seed.
            if not isinstance(fragment, NumThreadsFragment) or threads > fragment.high:
                return None
        # The vectors whose loads a thread issues before its first store:
        # the factor the unroll pass runs (``unroll_lane_loads._unroll_factor``).
        unroll = max(
            choice
            for choice in _CUTE_LANE_UNROLL_CHOICES
            if choice * vec <= _MAX_UNROLLED_LANES
        )
        rl_spec = cast("ReductionLoopSpec", spec.reduction_loops[0])
        chunk_fragment = rl_spec._flat_fragment(spec)
        # A reduction of more rows than a chunk.  Every unrolled group (at
        # most ``_MAX_UNROLLED_LANES`` rows, a power of two) divides one.
        chunk = cls.CHUNK_ROWS
        if not (
            chunk_fragment.low <= chunk <= chunk_fragment.high
            and chunk < int(env.block_sizes[reduction_block_id].numel)
        ):
            return None
        seed = Config.from_dict(
            {
                "block_sizes": _seq_config_list(
                    spec.block_sizes, {tile_block_id: columns}
                ),
                "num_threads": _seq_config_list(
                    spec.num_threads,
                    {tile_block_id: columns, reduction_block_id: 1},
                ),
                "cute_vector_widths": _seq_config_list(
                    spec.cute_vector_widths,
                    {tile_block_id: 1, reduction_block_id: vec},
                ),
                "reduction_loops": [chunk],
                "cute_lane_unroll": unroll,
            }
        )
        return seed, ctas
