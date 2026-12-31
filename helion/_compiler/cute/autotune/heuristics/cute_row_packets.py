"""Row seeds for the rows ``CuteReductionTileHeuristic`` leaves to the
search's generic population.

``CuteReductionTileHeuristic`` seeds rows that fill whole warps with one
16-byte packet per thread, on kernels whose grid admits one row per CTA.
Five families fall outside it:

* a row that is no whole number of warps of packets (128 or 192 bf16
  elements: 16 and 24 packets), which gets the narrow chunk seed alone
  (``CuteSubwarpRowHeuristic``);
* a row that no packet width tiles in power-of-two threads (196 bf16
  elements: 49 8-byte packets), which gets no row seed at all
  (``CuteMaskedTailRowHeuristic``);
* a row kernel whose grid is too large for one row per CTA
  (``ConfigSpec.raise_grid_block_minimums`` starts the search at two rows or
  more), which gets no reduction seed at all although the warp rows hold
  several rows per CTA (``CuteFlooredWarpRowHeuristic``; the rows of the
  first family need no such gate);
* a row kernel on such a grid whose row those warp rows and the first two
  families leave without a seed, or with the 16-byte warp rows alone: an
  outer tile axis that starts above one block per CTA, a floor above the
  warp rows' four rows, a row no packet tiles
  (``CuteFlooredPacketRowHeuristic``);
* the full-slice blocks a kernel sweeps after the reduction (the half rows of
  a rotation after an RMSNorm), whose vector width every row seed leaves at 1,
  so the sweep loads and stores scalars (``slice_packet_entries``, which the
  rows of the first family carry and ``CuteSliceSweepPacketHeuristic`` adds
  to the warp rows).

All five read one row plan (``_row_plan``), which is stricter than that
heuristic's gate: beside its rows it needs one root grid, packets along the
row and a CTA of the seeds' rows and threads alone.  The rows a lane split
reduces in a kernel without a reduction loop (a softmax backward's rows of
128 keys) get a sixth family with a plan of its own
(``CuteLaneSplitRowHeuristic``, ``_lane_split_row_plan``), and the rows of
such a kernel that fill whole warps with one packet per thread get a seventh,
the one-vector rows of ``CuteReductionTileHeuristic``, whose gate needs the
reduction loop, where a load gathers the row
(``CuteLooplessVectorRowHeuristic``); a lone such row past one warp gets an
eighth, one row per CTA (``CuteLaneSplitCtaRowHeuristic``).

The streamed-row default on SM107 also uses these packet proofs. The families belong to
``postprocess_seed_configs`` outside the ranked registry. The first five
share a plan in ``row_packet_seed_configs``. After the existing seeds,
the postprocessor also tries ``CuteEvictFirstRowsHeuristic`` on FP32
inputs that can be reduced in complete trips and ``CuteWideRowReloadHeuristic``
on wide 16-bit rows read twice alongside a shared vector.
"""

from __future__ import annotations

from copy import deepcopy
from itertools import combinations
import math
from typing import TYPE_CHECKING
from typing import Any
from typing import ClassVar
from typing import NamedTuple
from typing import cast

import torch

from .....autotuner.config_spec import SIZED_REDUCTION_CATEGORIES
from .....exc import InvalidConfig
from .....language import _tracing_ops
from .....language.memory_ops import load as language_load
from .....language.memory_ops import store as language_store
from .....language.tile_ops import tile_index
from .....language.view_ops import subscript as language_subscript
from .....runtime.config import Config
from ....autotuner_heuristics.registry import AutotunerHeuristic
from ....compile_environment import _to_sympy
from ....indexing_strategy import subscript_tile_info
from ....utils import compute_slice_size
from ....utils import normalize_slice
from ...emitters.lane_packets import _CUTE_VECTOR_UNROLL_DTYPES
from ...flat_gather_lane import base_aligned_for_seed
from ...reduction_lanes import WARP_THREADS
from ...thread_budget import MAX_THREADS_PER_BLOCK
from ..search_surface import cute_lone_row_reduction
from ..search_surface import enable_cute_proven_bounds
from .cute import CuteReductionTileHeuristic
from .cute import _block_size_value_reachable
from .cute import _cute_static_block_extent
from .cute import _cute_tile_inner_block_dtype
from .cute import _cute_tile_seed_vec_width_for_dtype
from .cute import _device_l2_bytes
from .cute import _device_num_sm
from .cute import _has_one_sized_reduction_loop
from .cute import _loads_32_byte_packets
from .cute import _memory_accesses
from .cute import _reduction_blocks_of_extent
from .cute import _reversed_root_loop_orders
from .cute import _row_starts_aligned
from .cute import _row_tile_axes
from .cute import _row_tile_groups
from .cute import _seq_config_list
from .cute_column_per_sm import _reads_own_base
from .cute_row_stream_retention import row_streams

if TYPE_CHECKING:
    from collections.abc import Iterator
    from collections.abc import Sequence

    from .....autotuner.config_spec import ConfigSpec
    from .....autotuner.config_spec import ReductionLoopSpec
    from ....autotuner_heuristics.registry import CompilerHeuristicSpecializationFact
    from ....compile_environment import CompileEnvironment
    from ....device_ir import DeviceIR


class _RowPlan(NamedTuple):
    """A reduced row and the row axis: the innermost tile axis of the rows,
    as an index into the block sizes."""

    block_id: int
    extent: int
    row_index: int
    #: Elements of a 16-byte packet of the dtypes loaded along the row.
    vec: int
    #: Whether some outer tile axis starts above one block per CTA (its
    #: occupancy floor).  The families that hold the outer axes at one block
    #: do not take such a plan (``_RowPlanFamily.OUTER_FLOORS``).
    outer_floored: bool


def _row_is_no_run_of_packets(
    env: CompileEnvironment, device_ir: DeviceIR, block_id: int
) -> bool:
    """Whether some load or store rules out packets along the full-slice
    block ``block_id``, the row.  Two kinds do:

    * one that slices the row at a stride other than 1: along a dim of its
      tensor that is not the stride-1 one, or with a step (``x[tile, ::2]``).
      The packets of a row are contiguous elements.  A column reduction
      (``x[:, tile].mean(0)``) reduces a full slice too, along a strided dim,
      and on a square tensor its extent matches the stride-1 dim's, which is
      all ``_cute_tile_inner_block_dtype`` compares; the rows of a strided
      view (``base[:, ::2]``) or of a broadcast have no stride-1 dim at all;
    * one that slices its tensor from a bound that is a node of the graph:
      a value the kernel computes (``x[tile, n:]`` for
      ``n = row.size(1) // 2``) or, under dynamic shapes, a size it
      specializes (``x[tile, : hl.specialize(x.size(1)) // 2]``).  The
      subscripts are read as the graph spells them, where every other slice
      bound is a size; a node's value is not resolved, so the plan does not
      know which block such a slice walks.

    A stepped slice of another block's extent does not walk the row: the
    interleaved halves ``x[tile, ::2]`` and ``x[tile, 1::2]`` swept beside a
    contiguous row leave the row its packets.

    Every load and store is read (``_memory_accesses``), and a node bound
    declines before the slice's extent is taken, so the answer depends on no
    other gate.
    """
    for access in _memory_accesses(device_ir):
        if access is None:
            # A stack tensor, or indices that are no list: no row of a host
            # tensor.
            continue
        fake, subscripts = access
        for dim, subscript in enumerate(subscripts):
            if not isinstance(subscript, slice):
                continue
            if any(
                isinstance(bound, torch.fx.Node)
                for bound in (subscript.start, subscript.stop, subscript.step)
            ):
                return True
            extent = compute_slice_size(subscript, fake.shape[dim])
            if block_id not in _reduction_blocks_of_extent(env, extent):
                continue
            stride = fake.stride(dim)
            if subscript.step not in (None, 1) or not (
                isinstance(stride, int) and stride == 1
            ):
                return True
    return False


def _full_slices_meet(env: CompileEnvironment, device_ir: DeviceIR) -> bool:
    """Whether the kernel carries two of its full-slice blocks in one value,
    or in the region of one load, store or atomic.

    Two full-slice blocks that meet (``x[tile, :, :]`` holds a channel slice
    beside the row; ``out[tile, :, :] = v[:, :, None]`` and
    ``hl.atomic_add(out, [tile, slice(None), slice(None)], v[:, :, None])``
    span the row and a slice that no value carries together) need the cross
    product of their coordinates, so the lowering gives each a thread axis
    of its own.  The answer is the lowering's
    (``_cute_blocks_share_a_value``, which decides whether a swept slice may
    index the row's thread axis), not a copy of it: it reads the values, the
    subscripts of loads, stores and atomics with their operands, and matches
    a literal dim (``row[:, None, :].expand(-1, 64, -1)``) to a block by its
    extent.
    """
    # The lowering imports the language, which imports the heuristics.
    from ...reduction_emitter import _cute_blocks_share_a_value

    host_function = device_ir.host_function
    assert host_function is not None
    full_slices = [info.block_id for info in env.block_sizes if info.reduction]
    # The lowering's check reads the host function's symbol origins, which
    # codegen has current and the seed hooks do not.
    with host_function:
        return any(
            _cute_blocks_share_a_value(env, first, second)
            for first, second in combinations(full_slices, 2)
        )


def _row_plan(env: CompileEnvironment, device_ir: DeviceIR) -> _RowPlan | None:
    """The kernel's row reduction, when its row loads as 16-byte packets.

    The structure ``CuteReductionTileHeuristic`` seeds (tile axes over the
    rows, one reduction loop that carries a sized reduction, no matmul)
    without its requirement that the innermost tile axis admits one row per
    CTA: the seeds built from the plan put several rows of that axis in a
    CTA, so a grid whose occupancy floor starts it above one row
    (``ConfigSpec.raise_grid_block_minimums``) takes them too.  Most of them
    hold the outer tile axes at one block per CTA, which the floors of those
    axes must admit: the plan says where they do not (``outer_floored``),
    and only a family that holds every axis at its floor takes it then
    (``_RowPlanFamily.OUTER_FLOORS``).

    As for that heuristic's seeds, every other block the kernel reduces must
    run on the threads of the row, and every block size be a tile axis of the
    rows with one extent (``_row_tile_axes``): the seeds put their rows per
    CTA on the innermost of those axes.  Here the kernel also needs one root
    grid: the slices swept beside the row share its thread axis only there
    (``slice_packet_entries``).

    The row needs a static extent (which gives it thread, vector-width and
    lane-layout slots: ``cute_static_reduction_extents``) and loads and
    stores that walk it at stride 1 (``_row_is_no_run_of_packets``, which
    also declines a kernel that slices a tensor from a value it computes).
    An argmin or argmax row is declined: its loop is at most a warp of
    elements (``reduction_loop_limits``), so the one rolled trip of these
    seeds would be rewritten into another layout.  So is a loop pinned
    persistent (``ReductionLoopSpec.pinned``: its sweeps would replay an
    effectful producer, an impure ``hl.inline_asm_elementwise`` over the
    row): normalization takes the trip out of the seed, and the lowering
    refuses the persistent row that is left.

    The CTA of these seeds is their rows per CTA times the row's threads,
    which two more kinds of kernel do not launch:

    * one with a tile loop whose block size is fixed at something other than
      one block (``hl.tile([b, h], block_size=[128, None])``, a nested
      ``hl.tile(n, block_size=4)``; ``cute_tile_fixed_block_sizes``, or an
      expression in ``cute_tile_symbolic_fixed_blocks``).  A fixed block is
      no block size of the config, so the floors above do not see it, and it
      takes a thread axis of its own: 128 batches of 8 rows of 8 threads
      leave each row one thread, which then walks all 24 packets of a
      192-wide row.  An axis fixed at one block (and an ``hl.grid`` loop,
      which steps by one) adds no threads;
    * one that carries two full-slice blocks together, the row and a second
      slice or two slices swept beside the row (``_full_slices_meet``): the
      two take thread axes of their own, so a slice is not swept on the
      row's axis (``slice_packet_entries``), and where a store or an atomic
      spans the row and a slice the lowering refuses the rolled row.
    """
    spec = env.config_spec
    if not _has_one_sized_reduction_loop(spec) or len(device_ir.grid_block_ids) != 1:
        return None
    loop = cast("ReductionLoopSpec", spec.reduction_loops[0])
    plan = _plan_of_rows(env, device_ir, loop.block_id)
    if plan is None or loop.pinned or _full_slices_meet(env, device_ir):
        return None
    return plan


def _plan_of_rows(
    env: CompileEnvironment, device_ir: DeviceIR, block_id: int
) -> _RowPlan | None:
    """The plan of the rows of ``block_id``, which the kernel reduces, any
    other block on its threads: what ``_row_plan`` and
    ``_lane_split_row_plan`` both ask of them. The rows are tiled by every
    block size (``_row_tile_axes``), no tile loop has a fixed block of more
    than one, and the row has a static extent and loads as packets walked at
    stride 1.  The plan records whether an outer tile axis does not admit one
    block per CTA (``outer_floored``), which its caller declines or passes
    on."""
    spec = env.config_spec
    axes = _row_tile_axes(env, device_ir, block_id)
    if not axes:
        return None
    row_index = spec.block_sizes.block_id_to_index(axes[-1])
    extent = spec.cute_static_reduction_extents.get(block_id)
    if (
        extent is None
        or block_id in spec.cute_indexed_reduction_block_ids
        or spec.cute_tile_symbolic_fixed_blocks
        or any(size != 1 for size in spec.cute_tile_fixed_block_sizes.values())
        or _row_is_no_run_of_packets(env, device_ir, block_id)
    ):
        return None
    vec = _cute_tile_seed_vec_width_for_dtype(
        _cute_tile_inner_block_dtype(env, device_ir, block_id)
    )
    if vec <= 1:
        return None
    outer_floored = any(
        spec.block_sizes[outer]._fragment(spec).low > 1
        for outer in range(len(spec.block_sizes))
        if outer != row_index
    )
    return _RowPlan(block_id, extent, row_index, vec, outer_floored)


def slice_packet_entries(
    env: CompileEnvironment,
    device_ir: DeviceIR,
    block_id: int,
    threads: int,
    packet_bytes: int = 16,
) -> tuple[dict[int, int], dict[int, int]] | None:
    """``num_threads`` and ``cute_vector_widths`` entries that give each slice
    beside ``block_id``, the reduced row of a row plan, one packet per
    row thread, or ``None`` when some slice cannot take one.

    No two full-slice blocks meet in a value or an access (``_row_plan``),
    so every other full-slice block with a static extent is swept or reduced
    apart from it (the half rows of rotate_half beside an RMSNorm row, the
    norm of a half row).  Such a block
    walks its elements on the reduced row's threads instead of an axis of
    its own when the row has at least the threads the block would take
    alone, or the config spells the row's thread count for it
    (``CuteReductionEmitter._reduction_axis_partner``, which needs the
    plan's one root grid).

    A slice that no reduction reduces vectorizes only as one vector per
    thread (of two packets per thread it stays scalar), and these seeds give
    a reduced one no more: its width is its share of the
    ``threads`` row threads, when that is a whole vector of at most
    ``packet_bytes`` (the row's own packet) of every dtype loaded along the
    slice: an fp32 weight beside a bf16 row limits a 16-byte packet to four
    elements.  The explicit thread count makes the slice index the row's
    thread axis where the row has fewer threads than the slice would take
    alone.  A slice whose share is no such vector, or whose dtype loads no
    packets at all (fp64, an integer: ``multiwarp_vector_row_seed_config``
    declines such a row too), would keep scalar lanes on an axis of its own,
    a layout these seeds do not spell.
    """
    spec = env.config_spec
    thread_entries: dict[int, int] = {}
    width_entries: dict[int, int] = {}
    for slice_block, extent in sorted(spec.cute_static_reduction_extents.items()):
        if slice_block == block_id:
            continue
        width, rest = divmod(extent, threads)
        # Elements of a 16-byte packet of the dtypes loaded along the slice;
        # 1 for a dtype that loads no packets (fp64, the integers), at any
        # packet width.
        vec = _cute_tile_seed_vec_width_for_dtype(
            _cute_tile_inner_block_dtype(env, device_ir, slice_block)
        )
        choices = (
            spec.cute_vector_widths.block_id_lookup(slice_block)._fragment(spec).choices
        )
        if (
            vec <= 1
            or rest
            or not 2 <= width <= vec * packet_bytes // 16
            or width not in choices
        ):
            return None
        thread_entries[slice_block] = threads
        width_entries[slice_block] = width
    return thread_entries, width_entries


def _row_packet_elements(
    env: CompileEnvironment,
    device_ir: DeviceIR,
    plan: _RowPlan,
    packet_bytes: int,
    *,
    require_aligned_base: bool = False,
) -> int:
    """Elements of the widest packet, of at most ``packet_bytes``, that the
    row of ``plan`` loads: a power of two, 1 for a row that loads none.

    The lanes of a row are as wide for every tensor walked along it, so the
    widest element among them bounds the packet: beside an int64 index row
    (four elements to 32 bytes) the bf16 scores of a windowed attention take
    8-byte packets, and beside a bool mask fp32 scores take their own 32
    bytes (the reduction's own input can be the mask:
    ``ReductionDescriptor.input_load_itemsize`` is 1 there).  On B200 the
    49 bf16 keys of such a window, on four threads a row, read 32.0 us in
    4-element packets and 45.0 us in 8-element ones, which the scores alone
    would take.

    The rows of every stream must start aligned to the packet
    (``_row_starts_aligned``): one that does not divide a stream's row
    stride loads it element by element (those keys, stored 56 apart, read
    about 3 times the best config in 16-element packets).  A stream is a
    tensor of a dtype that loads packets with a row for every row of the
    grid: its accesses address every tile axis of the root grid, those fixed
    at one block included, which are no block sizes of the config.  The
    dtypes are those a rolled row loads as packets
    (``_CUTE_VECTOR_UNROLL_DTYPES``): fp16, bf16 and fp32, and int16 and
    int32, which load as the same carriers (int32 counts stored 260 apart
    beside fp32 scores load element by element in 8-element packets).  An
    operand broadcast over a tile axis (a mask shared by the heads, with
    rows 49 apart beside those keys) is small and read again by every CTA,
    and one of a dtype without packets here (int64, a bool, the other
    one-byte dtypes) is read element by element at any width: neither holds
    the packet to its row starts.

    A row without a floating-point stream loads no packet here: every
    floating-point operand along it is shared by the CTAs of some tile axis
    (the two operands of a pairwise distance, rows the batches share).
    Without any stream no row holds the packet to an alignment (rows 100
    apart rendered element by element under a 16-element packet), and the
    packet rows were timed on floating-point streams alone, so integer
    streams beside weights that the rows share get no seed either.

    The packet is sized by the rows' starts and strides, not by the
    tensors' bases, unless the seed requires the full packet at the base
    (``require_aligned_base``). Codegen proves each base where it loads the packet
    (``cute_tensor_base_is_aligned``) and loads elements where it cannot, as
    for the warp rows of the same plan.  That proof can misplace a view
    that the wrapper takes of an argument (``KNOWN_GAPS.md``,
    cute-packet-base-proof-places-views-on-the-stand-in), and this seed is
    the first with packets for most of its kernels, timed right after the
    default.  So a kernel that loads from such a view or stores to one,
    whatever the dtype and the index (the row, a slice swept beside it,
    ``slice_packet_entries``, an ``hl.arange`` of a block's extent, a bool
    store's bytes), gets no packet here (``_reads_own_base``), as for the
    column-per-SM seeds, and neither does one that reads or writes a stack
    tensor.  The trace does not tell a view at an
    absolute storage offset, which the proof misplaces, from one placed by
    its argument, for which it is right, and the rule declines both: a
    kernel that reshapes an argument in its wrapper
    (``residual.view(rows, channels)``, the rows of a measured kernel)
    keeps the seeds it had.
    """
    # The plan has one root grid (``_row_plan``).
    (root_axes,) = device_ir.grid_block_ids
    grid = set(root_axes)
    host_function = device_ir.host_function
    assert host_function is not None
    widest = 1
    floating = False
    own_bases = True
    rows: list[tuple[torch.Tensor, int, object]] = []
    # A subscript's tile axis is read from the host function's symbol
    # origins, which the seed hooks do not have current.
    with host_function:
        for access in _memory_accesses(device_ir):
            if access is None:
                # A stack tensor's memory is whatever its pointers name.
                own_bases = False
                continue
            fake, subscripts = access
            # Any load or store can leave as packets under this seed: the
            # row's, one of a slice swept beside it, one indexed by an
            # ``hl.arange`` of a block's extent, a bool or fp8 store.
            own_bases = own_bases and _reads_own_base(env, fake)
            tiled = {
                info.block_id
                for subscript in subscripts
                if (info := subscript_tile_info(env, subscript)) is not None
            }
            for dim, subscript in enumerate(subscripts):
                # The plan's rows are unit-step slices with literal bounds
                # (``_row_is_no_run_of_packets``).
                if not isinstance(subscript, slice) or plan.block_id not in (
                    _reduction_blocks_of_extent(
                        env, compute_slice_size(subscript, fake.shape[dim])
                    )
                ):
                    continue
                widest = max(widest, fake.dtype.itemsize)
                if grid <= tiled and fake.dtype in _CUTE_VECTOR_UNROLL_DTYPES:
                    if require_aligned_base and not base_aligned_for_seed(
                        env, fake, packet_bytes
                    ):
                        return 1
                    floating = floating or fake.dtype.is_floating_point
                    start = normalize_slice(subscript, fake.shape[dim]).start
                    rows.append((fake, dim, 0 if start is None else start))
    if not floating or not own_bases:
        return 1
    vec = min(packet_bytes // widest, plan.vec * packet_bytes // 16)
    while vec > 1 and not all(
        _row_starts_aligned(env, fake, dim, start, vec) for fake, dim, start in rows
    ):
        vec //= 2
    return vec


class _RowPlanFamily(AutotunerHeuristic):
    """A seed family of the row plan.  ``get_seed_configs`` makes the plan
    for a caller that wants one family; ``row_packet_seed_configs`` makes it
    once for the five."""

    backend = "cute"
    #: Whether the family's seeds hold every tile axis at its floor.  The
    #: others hold the outer axes at one block per CTA, so they take no plan
    #: whose outer axes start above it (``_RowPlan.outer_floored``).
    OUTER_FLOORS: ClassVar[bool] = False

    @classmethod
    def get_seed_configs(
        cls, env: CompileEnvironment, device_ir: DeviceIR
    ) -> list[Config]:
        plan = _row_plan(env, device_ir)
        return [] if plan is None else cls.seed_configs_of_plan(env, device_ir, plan)

    @classmethod
    def seed_configs_of_plan(
        cls, env: CompileEnvironment, device_ir: DeviceIR, plan: _RowPlan
    ) -> list[Config]:
        """``plan_seed_configs``, for a plan the family takes."""
        if plan.outer_floored and not cls.OUTER_FLOORS:
            return []
        return cls.plan_seed_configs(env, device_ir, plan)

    @classmethod
    def plan_seed_configs(
        cls, env: CompileEnvironment, device_ir: DeviceIR, plan: _RowPlan
    ) -> list[Config]:
        """The family's seeds for a kernel with the row plan ``plan``."""
        raise NotImplementedError


class CuteSubwarpRowHeuristic(_RowPlanFamily):
    """Several rows per warp for rows that are no whole number of warps of
    16-byte packets.

    The warp rows give every thread of a warp its own packets, so they need a
    row of a multiple of ``32 * V`` elements
    (``CuteReductionTileHeuristic.warp_rows_seed_configs``).  Any other row
    of whole packets takes here the largest power-of-two thread count whose
    packets tile it exactly, ``T = 2**k`` with ``extent = T * V *
    packets_per_thread``: 16 threads of one packet for 128 bf16 elements, 8
    threads of three for 192, 16 threads of three for 384.  A warp then
    holds ``32 / T`` rows.  The row is one rolled trip, exact for a length
    that is no power of two (a persistent row of such a length runs scalar),
    in the warp rows' form (``CuteReductionTileHeuristic.rolled_rows_seed``:
    strided lanes and register-prefetch reloads).

    Each row is seeded at both packet widths the target loads, 16 bytes and,
    on sm_100, 32 bytes (half the threads), as
    ``CuteReductionTileHeuristic.get_seed_configs`` does for the one-vector
    rows: which is faster depends on the kernel.  On B200, cold, against
    Inductor's Triton kernel in the same process (three processes each),
    Gemma's q/k RMSNorm with rotation (rows of 128) read 1.02x with 16
    threads of one 16-byte packet and 0.97x with 8 threads of one 32-byte
    packet, where DeiT's residual LayerNorm (rows of 192) read 0.87x with 8
    threads of three 16-byte packets and reached 1.00x only with 4 threads
    of three 32-byte packets (there with its other knobs tuned).

    A CTA holds ``ROWS_PER_CTA`` rows of the innermost tile axis (the RMSNorm
    rows read 0.95x at 4 rows and 1.02x at 8), raised to the grid's
    occupancy floor and lowered to the axis' largest block.  A packet width
    at which those rows hold less than one warp of threads (an axis of one
    or two rows) or more threads than a CTA launches (a floor of 128 rows of
    16 threads) gets no seed.
    Slices swept beside the row take one packet per row thread
    (``slice_packet_entries``); a packet width at which some slice cannot
    gets no seed.

    A thread walks at most ``MAX_THREAD_PACKETS`` 16-byte packets of its row
    (256 bytes; eight 32-byte packets), the most a thread of the warp rows
    walks of the longest fp16 or bf16 row they take
    (``WARP_ROWS_MAX_EXTENT / 32`` elements).  The layouts timed are one and
    three packets per thread; beyond the cap a row has few threads walking
    most of it (a 4000-element bf16 row would run 4 threads of 125 packets),
    which is no row of packets shared by a warp, and past 32 packets the
    lowering drops the register prefetch.  With at most 16 threads on a row,
    the cap bounds these rows at 1920 bf16 or fp16 elements and 960 fp32.

    No seed for:

    * rows of whole warps of packets (the warp rows);
    * rows whose thread count would fall below ``MIN_ROW_THREADS`` (a packet
      count that is odd or twice an odd number: 200, 208 or 240 bf16
      elements), and rows whose threads would walk more than
      ``MAX_THREAD_PACKETS`` packets (1600 bf16 elements: 8 threads of 25);
    * kernels whose outer tile axes do not admit one block per CTA
      (``_RowPlanFamily.OUTER_FLOORS``), kernels
      with a block size that is no axis of the root grid or has no single
      extent, kernels with a tile loop fixed at more than one block, kernels
      that reduce a second block or carry two full slices in one value,
      store or atomic, argmin and argmax rows, and reductions along a
      strided dim (``_row_plan``).
    """

    name = "cute_subwarp_rows"
    PACKET_BYTES = (16, 32)
    ROWS_PER_CTA = 8
    MIN_ROW_THREADS = 4
    #: The most 16-byte packets of a row one thread walks.
    MAX_THREAD_PACKETS = 16

    @classmethod
    def tiling_threads(
        cls, extent: int, vec: int, packet_bytes: int = 16
    ) -> int | None:
        """The power-of-two threads that tile a row of ``extent`` elements,
        ``vec`` to a 16-byte packet, with ``packet_bytes`` packets (the
        largest power of two dividing the packet count, at least
        ``MIN_ROW_THREADS``), or ``None``."""
        packets, rest = divmod(extent, vec * packet_bytes // 16)
        threads = packets & -packets
        if rest or threads < cls.MIN_ROW_THREADS:
            return None
        return threads

    @classmethod
    def row_threads(cls, extent: int, vec: int, packet_bytes: int = 16) -> int | None:
        """Threads of a row of ``extent`` elements, ``vec`` to a 16-byte
        packet, loaded as ``packet_bytes`` packets, or ``None`` for a row
        these seeds do not take: a whole number of warps of packets (the warp
        rows'), one no packet width tiles, or one whose threads would walk
        more than ``MAX_THREAD_PACKETS`` packets."""
        if extent % (WARP_THREADS * vec) == 0:
            return None
        threads = cls.tiling_threads(extent, vec, packet_bytes)
        if threads is None or extent > threads * vec * cls.MAX_THREAD_PACKETS:
            return None
        return threads

    @classmethod
    def plan_seed_configs(
        cls, env: CompileEnvironment, device_ir: DeviceIR, plan: _RowPlan
    ) -> list[Config]:
        spec = env.config_spec
        # A grid too large for these CTAs starts at its occupancy floor
        # (``ConfigSpec.raise_grid_block_minimums``); a short axis holds
        # fewer rows than a CTA would take.
        rows_fragment = spec.block_sizes[plan.row_index]._fragment(spec)
        rows = min(max(cls.ROWS_PER_CTA, rows_fragment.low), rows_fragment.high)
        seeds: list[Config] = []
        for packet_bytes in cls.PACKET_BYTES:
            if packet_bytes == 32 and not (
                (spec.target_device_capability or (0, 0)) >= (10, 0)
            ):
                continue
            threads = cls.row_threads(plan.extent, plan.vec, packet_bytes)
            if threads is None:
                continue
            # A CTA of less than a warp (one or two rows of a short axis) is
            # no row packed into warps, and one past the launch limit would
            # not run on the threads the seed spells.
            if not WARP_THREADS <= rows * threads <= MAX_THREADS_PER_BLOCK:
                continue
            slices = slice_packet_entries(
                env, device_ir, plan.block_id, threads, packet_bytes
            )
            if slices is None:
                continue
            slice_threads, slice_widths = slices
            seeds.append(
                Config.from_dict(
                    CuteReductionTileHeuristic.rolled_rows_seed(
                        spec,
                        row_index=plan.row_index,
                        block_id=plan.block_id,
                        extent=plan.extent,
                        rows=rows,
                        threads=threads,
                        vec=plan.vec * packet_bytes // 16,
                        slice_threads=slice_threads,
                        slice_widths=slice_widths,
                    )
                )
            )
        return seeds


class CuteMaskedTailRowHeuristic(_RowPlanFamily):
    """Rows of packets with a partial last trip, for rows that no packet
    width tiles in power-of-two threads.

    The subwarp rows and the warp rows need a packet count with a
    power-of-two factor of at least ``MIN_ROW_THREADS``
    (``CuteSubwarpRowHeuristic.row_threads``).  A row of 196 bf16 elements,
    the 14x14 plane of an NCHW BatchNorm's channel, is 24.5 16-byte packets
    and 49 8-byte ones, so neither family seeds it; over the BatchNorm's two
    tile axes no other row heuristic does either (a row over one tile axis,
    a layer norm's, gets the reduction tile seeds), and its search starts
    from random configs alone.  On GB300, seven full searches
    of a [32, 672] x 196 BatchNorm + hardswish + mean
    (``hl.tile([32, 672])`` over ``in0[tile_y, tile_x, :]``) ended at 5.0 to
    5.3 us in five and 6.1 to 6.2 us in two (stock Inductor: 5.5): the five
    hold 8 or 16 channels per CTA with 8 or 16 threads on the row, the two
    64 rows with two threads.

    Here the row takes the widest packet that divides it (8 bytes: four
    elements of 196), ``ROW_THREADS`` threads of one packet each per trip and
    a rolled loop of such trips (``reduction_loops`` of 64), whose last trip
    is partial (196 = 3 * 64 + 4: one packet).  A trip of the whole row
    instead (the subwarp rows' one rolled trip, here 16 threads of three
    packets and a fourth on one thread) read 11.0 us, and the 64-element
    trips 6.1 to 6.5 us before any search; the reversed tile order
    (``_reversed_root_loop_orders``: the rows' axis fastest across CTAs) is
    the second seed.  Rows per CTA are as for the subwarp rows.

    No seed for a row that a packet width tiles (the other families' rows),
    a row of odd length (no packets), a row shorter than two trips, or one
    whose threads would walk more than ``MAX_THREAD_PACKETS`` packets.
    """

    name = "cute_masked_tail_rows"
    ROW_THREADS = 16

    @classmethod
    def plan_seed_configs(
        cls, env: CompileEnvironment, device_ir: DeviceIR, plan: _RowPlan
    ) -> list[Config]:
        spec = env.config_spec
        subwarp = CuteSubwarpRowHeuristic
        # A row that a packet width tiles is the other families' (also past
        # the subwarp rows' packet cap: 1600 bf16 elements, 8 threads of 25
        # packets), not one of these.
        if plan.extent % (WARP_THREADS * plan.vec) == 0 or any(
            subwarp.tiling_threads(plan.extent, plan.vec, packet_bytes) is not None
            for packet_bytes in subwarp.PACKET_BYTES
        ):
            return []
        # The widest packet, of at most 16 bytes, that divides the row.
        vec = plan.vec
        while plan.extent % vec:
            vec //= 2
        trip = cls.ROW_THREADS * vec
        trips = -(-plan.extent // trip)
        trips_fragment = spec.reduction_loops[0]._fragment(spec)
        width_choices = (
            spec.cute_vector_widths.block_id_lookup(plan.block_id)
            ._fragment(spec)
            .choices
        )
        if (
            vec < 2
            or not 2 <= trips <= subwarp.MAX_THREAD_PACKETS
            or not trips_fragment.low <= trip <= trips_fragment.high
            or vec not in width_choices
        ):
            return []
        rows_fragment = spec.block_sizes[plan.row_index]._fragment(spec)
        rows = min(max(subwarp.ROWS_PER_CTA, rows_fragment.low), rows_fragment.high)
        if not WARP_THREADS <= rows * cls.ROW_THREADS <= MAX_THREADS_PER_BLOCK:
            return []
        # A slice beside the row takes at most the row's own packet, here
        # narrowed to vec elements (slice_packet_entries).
        slices = slice_packet_entries(
            env, device_ir, plan.block_id, cls.ROW_THREADS, 16 * vec // plan.vec
        )
        if slices is None:
            return []
        slice_threads, slice_widths = slices
        # rolled_rows_seed's one trip: here a trip of ROW_THREADS packets.
        seed = CuteReductionTileHeuristic.rolled_rows_seed(
            spec,
            row_index=plan.row_index,
            block_id=plan.block_id,
            extent=trip,
            rows=rows,
            threads=cls.ROW_THREADS,
            vec=vec,
            slice_threads=slice_threads,
            slice_widths=slice_widths,
        )
        seeds = [Config.from_dict(seed)]
        loop_orders = _reversed_root_loop_orders(env)
        if loop_orders is not None:
            seeds.append(Config.from_dict({**seed, "loop_orders": loop_orders}))
        return seeds


def _loopless_row(env: CompileEnvironment) -> int | None:
    """The block of the row a kernel reduces when no reduction loop rolls
    it: a kernel without ``reduction_loops`` or matmul whose one full-slice
    block (``reduction_block_ids``) is the block of every reduction, each of
    a sized category; ``None`` else."""
    spec = env.config_spec
    fact = spec.reduction_kernel_fact
    if (
        spec.reduction_loops
        or spec.matmul_facts
        or fact is None
        or len(spec.reduction_block_ids) != 1
    ):
        return None
    (block_id,) = spec.reduction_block_ids
    if not fact.reductions or any(
        descriptor.block_id != block_id
        or descriptor.category not in SIZED_REDUCTION_CATEGORIES
        for descriptor in fact.reductions
    ):
        return None
    return block_id


def _lane_split_row_plan(
    env: CompileEnvironment, device_ir: DeviceIR
) -> _RowPlan | None:
    """The row of a kernel that reduces one block it has no reduction loop
    to roll (``_loopless_row``), when the row loads as packets: a softmax
    backward's rows, which the lane split reduces in one pass over the row's
    lanes and sweeps again in a second (``lane_loops.split``).  The
    structure the row plan (``_row_plan``) asks for, the reduction loop
    aside: the rows tiled by every block size, one grid, a static extent,
    the row walked at stride 1, and outer tile axes that admit one block per
    CTA (``_plan_of_rows``, whose ``outer_floored`` plans are declined
    here)."""
    block_id = _loopless_row(env)
    if block_id is None or len(device_ir.grid_block_ids) != 1:
        return None
    plan = _plan_of_rows(env, device_ir, block_id)
    return None if plan is None or plan.outer_floored else plan


def _lane_split_seed(
    spec: ConfigSpec, plan: _RowPlan, rows: int, threads: int, vec: int, **knobs: object
) -> Config:
    """``rows`` rows of the plan's row axis per CTA, as many threads on it,
    each row on ``threads`` threads of ``vec``-element packets, every other
    block one element, register-prefetch reloads, and the ``knobs``."""
    block_sizes = [1] * len(spec.block_sizes)
    block_sizes[plan.row_index] = rows
    row_block = spec.block_sizes[plan.row_index].block_id
    return Config.from_dict(
        {
            "block_sizes": block_sizes,
            "num_threads": _seq_config_list(
                spec.num_threads, {row_block: rows, plan.block_id: threads}
            ),
            "cute_vector_widths": _seq_config_list(
                spec.cute_vector_widths, {plan.block_id: vec}
            ),
            **CuteReductionTileHeuristic._row_reload_entries(spec, plan.block_id),
            **knobs,
        }
    )


class CuteLaneSplitRowHeuristic(AutotunerHeuristic):
    """Several rows per CTA for rows that the lane split reduces
    (``_lane_split_row_plan``), which no other row family seeds: their
    kernels have no reduction loop.  helion.inductor emits such a kernel for
    an attention softmax's backward, whose mask it broadcasts over the row
    through ``rdim = hl.zeros([tile_x, 128]).size(1)``::

        for tile_z, tile_y, tile_x in hl.tile([32, 16, 128]):
            ...  # p = exp(s - max) / sum over the row of 128 keys
            tmp39 = torch.sum(tmp38, -1)
            out0[tile_z, tile_y, tile_x, :] = torch.addcmul(tmp38, -p, tmp39[..., None])

    Searched from random configs alone, such a kernel lands in one of two
    basins: on GB300 four of five full searches of that one (with a document
    mask, 128 keys) ended at 17.4-17.7 us with 16 threads of 2-element
    packets on each of 4 or 8 rows per CTA, and one at 18.8 us with 32
    threads on 16 rows (stock Inductor: 18.2).  Each row here takes 8 rows of
    the innermost tile axis per CTA, on 8 threads, and the two layouts
    ``LAYOUTS`` the searches end in: 16 threads of 4-byte packets (19.9 to
    20.2 us before any search on that kernel, 35.1 with 16-byte packets on
    the same threads) and 8 threads of 16-byte packets, the layout the same
    softmax without the document mask ends in (5.2 us).  Seeded so, four
    full searches of the first kernel ended at 17.07-17.74 us (two of them
    seeded with three configs of the 4-byte layout), and the second one's
    at 5.19-5.36 us, as without the seeds (5.19-5.27)."""

    name = "cute_lane_split_rows"
    backend = "cute"
    ROWS_PER_CTA = 8
    # (threads on the row, bytes of a packet)
    LAYOUTS = ((16, 4), (8, 16))

    @classmethod
    def get_seed_configs(
        cls, env: CompileEnvironment, device_ir: DeviceIR
    ) -> list[Config]:
        plan = _lane_split_row_plan(env, device_ir)
        if plan is None:
            return []
        spec = env.config_spec
        rows_fragment = spec.block_sizes[plan.row_index]._fragment(spec)
        rows = min(max(cls.ROWS_PER_CTA, rows_fragment.low), rows_fragment.high)
        width_choices = (
            spec.cute_vector_widths.block_id_lookup(plan.block_id)
            ._fragment(spec)
            .choices
        )
        seeds: list[Config] = []
        for threads, packet_bytes in cls.LAYOUTS:
            vec = plan.vec * packet_bytes // 16
            if (
                vec < 1
                or vec not in width_choices
                or plan.extent % (threads * vec)
                # A thread walks at most as many packets of its row as the
                # subwarp rows let it: rows of 4096 keys would give each of
                # 16 threads 128 packets, whose register reloads spill.
                or plan.extent
                > threads * vec * CuteSubwarpRowHeuristic.MAX_THREAD_PACKETS
                or not WARP_THREADS <= rows * threads <= MAX_THREADS_PER_BLOCK
            ):
                continue
            seeds.append(_lane_split_seed(spec, plan, rows, threads, vec))
        return seeds


_ROW_PACKET_DTYPES = (torch.float16, torch.bfloat16, torch.float32)


def _loads_along_row(
    env: CompileEnvironment, device_ir: DeviceIR, extent: int
) -> Iterator[torch.fx.Node]:
    """The loads along a row of ``extent`` elements: those whose last dim
    has that static extent, or is the symbol of a reduction block of that
    extent, as a dim padded to a power of two is (``padded_extent_dim``: an
    ``hl.arange`` or a factory of a row of 768 elements, and the gather it
    indexes).  A load of another dim of that extent counts too:
    ``_row_loads_floats`` then declines more, and ``_row_loads_slices``
    counts a gather of that dim as one of the row; the streamed gathers
    (``_streamed_gather_slots``) are proven to index the row's lanes."""
    padded = {
        _to_sympy(info.var)
        for info in env.block_sizes
        if info.reduction and _cute_static_block_extent(env, info.block_id) == extent
    }
    for graph_info in device_ir.graphs:
        for node in graph_info.graph.nodes:
            if node.op != "call_function" or node.target is not language_load:
                continue
            value = node.meta.get("val")
            if not isinstance(value, torch.Tensor) or value.ndim == 0:
                continue
            last = _to_sympy(value.shape[-1])
            if (
                last in padded
                or env.specialize_expr(env.shape_env.replace(last)) == extent
            ):
                yield node


def _index_tensors(load: torch.fx.Node) -> list[torch.fx.Node]:
    """The index tensors among the subscripts of ``load``: the ``base +
    hl.arange(rdim)`` of ``x[base + hl.arange(rdim)]``, none in ``x[tile,
    :]``."""
    return [
        index
        for index in cast("list[object]", load.args[1])
        if isinstance(index, torch.fx.Node)
        and isinstance(index.meta.get("val"), torch.Tensor)
    ]


def _row_loads_floats(
    env: CompileEnvironment, device_ir: DeviceIR, block_id: int
) -> bool:
    """Whether every load along the row ``block_id`` (``_loads_along_row``)
    reads fp16, bf16 or fp32 elements: 2- or 4-byte floats, whose packets
    the one-vector rows size.  A mask or an index loaded along the row (the
    bool masks of an attention softmax's backward) is no such packet."""
    extent = _cute_static_block_extent(env, block_id)
    return extent is not None and all(
        node.meta["val"].dtype in _ROW_PACKET_DTYPES
        for node in _loads_along_row(env, device_ir, extent)
    )


def _row_loads_slices(
    env: CompileEnvironment, device_ir: DeviceIR, block_id: int
) -> bool:
    """Whether every load along the row ``block_id`` (``_loads_along_row``)
    reads it through slices and tile indices, with no index tensor among its
    subscripts: ``x[tile, :]``, not the gather ``x[base + hl.arange(rdim)]``
    (``CuteLooplessVectorRowHeuristic`` seeds only the gathered rows)."""
    extent = _cute_static_block_extent(env, block_id)
    return extent is not None and not any(
        _index_tensors(node) for node in _loads_along_row(env, device_ir, extent)
    )


def _row_gathers_lanes_apart(
    env: CompileEnvironment, device_ir: DeviceIR, block_id: int
) -> bool:
    """Whether every load along the row ``block_id`` (``_loads_along_row``)
    is a gather whose index steps consecutive lanes more than one element
    apart: a mixed-radix sum (``_index_digits``) whose lowest lane digit,
    ``a % m`` or the lane ``a`` itself, has a multiple past 1.  No load along
    the row then reads two consecutive elements of a lane's packet, so each
    thread loads its V elements one by one.  DenseNet's transition pools 2 x 2
    windows into its BatchNorm, reading each of the window's four elements at
    ``2 * (a % 4) + 16 * ((a // 4) % 4) + 64 * c + 5632 * (a // 16)`` (plus
    0, 1, 8 and 9).  A load the digits do not parse, or a slice, counts as a
    packet row's."""
    extent = _cute_static_block_extent(env, block_id)
    if extent is None:
        return False
    loads = list(_loads_along_row(env, device_ir, extent))
    if not loads:
        return False
    host_function = device_ir.host_function
    assert host_function is not None
    # Tile indices name their axes through the host function's symbols.
    with host_function:
        for node in loads:
            indices = _index_tensors(node)
            if len(indices) != 1:
                return False
            parsed = _index_digits(env, indices[0], extent, {})
            if parsed is None:
                return False
            lowest = [
                coefficient
                for digit, coefficient in parsed[0].items()
                if digit.block is None and digit.below == 1
            ]
            if len(lowest) != 1 or lowest[0] <= 1:
                return False
    return True


class _Digit(NamedTuple):
    """A term of a mixed-radix index, of range ``[0, radix)``: the index of
    the tile axis ``block``, or (``block`` None) the digit ``(a // below) %
    radix`` of the row's lane ``a`` (``hl.arange`` over the row)."""

    block: int | None
    below: int
    radix: int


def _positive_int(value: object) -> int | None:
    """``value`` when it is a positive Python int, else ``None``."""
    if isinstance(value, int) and not isinstance(value, bool) and value > 0:
        return value
    return None


#: An index as positive integer multiples of digits plus a constant offset.
_DigitSum = tuple[dict[_Digit, int], int]


def _index_digits(
    env: CompileEnvironment,
    index: object,
    lanes: int,
    memo: dict[torch.fx.Node, _DigitSum | None],
) -> _DigitSum | None:
    """``index``, an index tensor of a load along a row of ``lanes``
    elements, as a sum of positive integer multiples of digits
    (``_Digit``) and a constant offset; ``None`` for an index of anything
    else: an index loaded from memory, a tile's digit (``tile // 2``,
    ``tile % 2``), a product of two such terms, a ``%`` or ``//`` of a sum
    with an offset (``(a + 1) // 256``).  Reads a sum of multiples of tile
    indices and of the lane's digits ``a % m``, ``(a // m) % n`` and ``a //
    m``, the ``hl.arange`` index arithmetic of Swin's patch merging; a
    ``%`` or ``//`` of the lane must divide it evenly.  ``memo`` holds the
    nodes read so far, so a node shared by several terms is read once."""
    if isinstance(index, int) and not isinstance(index, bool):
        return {}, index
    if not isinstance(index, torch.fx.Node) or index.op != "call_function":
        return None
    if index not in memo:
        memo[index] = None
        memo[index] = _node_digits(env, index, lanes, memo)
    return memo[index]


def _node_digits(
    env: CompileEnvironment,
    index: torch.fx.Node,
    lanes: int,
    memo: dict[torch.fx.Node, _DigitSum | None],
) -> _DigitSum | None:
    """``_index_digits`` of the node ``index``, read from its operands."""
    target, args = index.target, index.args
    if target is torch.ops.prims.iota.default:
        if (
            args == (lanes,)
            and index.kwargs["start"] == 0
            and index.kwargs["step"] == 1
        ):
            return {_Digit(None, 1, lanes): 1}, 0
        return None
    if target is tile_index:
        info = subscript_tile_info(env, args[0])
        extent = None if info is None else _cute_static_block_extent(env, info.block_id)
        if info is None or extent is None:
            return None
        return {_Digit(info.block_id, 1, extent): 1}, 0
    if target is torch.ops.aten.view.default:
        return _index_digits(env, args[0], lanes, memo)
    if target is torch.ops.aten.add.Tensor and "alpha" not in index.kwargs:
        left = _index_digits(env, args[0], lanes, memo)
        right = _index_digits(env, args[1], lanes, memo)
        if left is None or right is None:
            return None
        return {
            digit: left[0].get(digit, 0) + right[0].get(digit, 0)
            for digit in left[0].keys() | right[0].keys()
        }, left[1] + right[1]
    if target is torch.ops.aten.mul.Tensor:
        factor = _positive_int(args[1])
        term = args[0]
        if factor is None:
            factor, term = _positive_int(args[0]), args[1]
        digits = None if factor is None else _index_digits(env, term, lanes, memo)
        if factor is None or digits is None:
            return None
        return {
            digit: factor * coefficient for digit, coefficient in digits[0].items()
        }, factor * digits[1]
    divide = target is torch.ops.aten.div.Tensor_mode and (
        index.kwargs["rounding_mode"] == "floor"
    )
    divisor = _positive_int(args[1]) if len(args) == 2 else None
    if divisor is None or not (divide or target is torch.ops.aten.remainder.Scalar):
        return None
    digits = _index_digits(env, args[0], lanes, memo)
    if digits is None or digits[1] or len(digits[0]) != 1:
        return None
    ((digit, coefficient),) = digits[0].items()
    if digit.block is not None or coefficient != 1 or digit.radix % divisor:
        return None
    if divide:
        return {_Digit(None, digit.below * divisor, digit.radix // divisor): 1}, 0
    return {_Digit(None, digit.below, divisor): 1}, 0


def _reads_rows_once(
    env: CompileEnvironment,
    index: torch.fx.Node,
    lanes: int,
    row_axes: Sequence[int],
) -> bool:
    """Whether ``index``, the index tensor of a load along a row of
    ``lanes`` elements, gives every row of the loop axes ``row_axes`` and
    every lane an element of its own: a mixed-radix sum (``_index_digits``)
    of each axis' tile index and of digits that write the lane exactly once
    (``a % m``, ``(a // m) % n``, ..., ``a // M``), each a positive multiple
    ``c`` of a digit of range ``[0, n)``, where every ``c``, by size,
    exceeds what the smaller terms reach, ``sum c_j (n_j - 1)``; the offset
    shifts every element alike.  Swin's ``256 * (a // 512) + 512 * tile_x +
    7168 * ((a // 256) % 2) + 14336 * tile_y + a % 256`` over rows of 1024
    is one: 1 (n 256), 256 (2), 512 (14), 7168 (2), 14336 (1792).  ``512 *
    (tile % 2) + a`` and ``512 * (tile // 2) + a``, which read the same rows
    again, are not."""
    parsed = _index_digits(env, index, lanes, {})
    if parsed is None:
        return False
    digits = parsed[0]
    covered = 1
    for digit in sorted(
        (digit for digit in digits if digit.block is None),
        key=lambda digit: digit.below,
    ):
        if digit.below != covered:
            return False
        covered *= digit.radix
    tiles = sorted(digit.block for digit in digits if digit.block is not None)
    if covered != lanes or tiles != sorted(row_axes):
        return False
    reach = 0
    for coefficient, radix in sorted(
        (coefficient, digit.radix) for digit, coefficient in digits.items()
    ):
        if coefficient <= reach:
            return False
        reach += coefficient * (radix - 1)
    return True


def _streamed_gather_slots(
    env: CompileEnvironment, device_ir: DeviceIR, block_id: int
) -> list[int]:
    """The ``load_eviction_policies`` slots of the row's gathers that read
    each element once: the loads along the row ``block_id`` that feed its
    reductions through an index the kernel computes, not loads
    (``MemoryOpFact.row_gather`` is ``None``), whose index gives every row
    of their root loop (every axis of it, those no block size tunes
    included) and every lane an element of its own (``_reads_rows_once``),
    of tensors that no other load reads.  Read off the load nodes' facts
    (``MEMORY_OP_FACT_META``), whose slots are those of a config that rolls
    no reduction, this row's."""
    # The heuristics are imported while ``device_ir`` still is.
    from ....device_ir import MEMORY_OP_FACT_META

    extent = _cute_static_block_extent(env, block_id)
    grid = env.config_spec.kernel_grid_fact
    if extent is None or grid is None:
        return []
    loads: dict[str | None, int] = {}
    for graph_info in device_ir.graphs:
        for node in graph_info.graph.nodes:
            if node.op == "call_function" and node.target is language_load:
                for fact in node.meta[MEMORY_OP_FACT_META]:
                    loads[fact.tensor_name] = loads.get(fact.tensor_name, 0) + 1
    along = set(_loads_along_row(env, device_ir, extent))
    host_function = device_ir.host_function
    assert host_function is not None
    slots: list[int] = []
    # Tile indices name their axes through the host function's symbols.
    with host_function:
        for graph_id, graph_info in enumerate(device_ir.graphs):
            for node in graph_info.graph.nodes:
                if node not in along:
                    continue
                indices = _index_tensors(node)
                facts = node.meta[MEMORY_OP_FACT_META]
                if (
                    len(indices) != 1
                    or len(facts) != 1
                    or loads[facts[0].tensor_name] != 1
                    or not _reads_rows_once(
                        env, indices[0], extent, grid.group_for_graph(graph_id)
                    )
                ):
                    continue
                slots.extend(
                    fact.eviction_index
                    for fact in facts
                    if fact.eviction_index is not None
                    and fact.reductions_fed
                    and fact.row_gather is None
                )
    return slots


class CuteLooplessVectorRowHeuristic(AutotunerHeuristic):
    """The one-vector rows of ``CuteReductionTileHeuristic`` for a gathered
    row that no reduction loop rolls (``_loopless_row``).

    That heuristic's gate needs the row's reduction loop.  helion.inductor
    reads some rows through ``hl.arange`` index expressions over the size of
    ``rdim = hl.zeros([tile_x, 1024]).size(1)``, which keeps them out of a
    loop (``has_unrollable_rdim_use``): Swin's patch merging gathers the
    1024-wide bf16 rows of its LayerNorm from two tensors so::

        for tile_y, tile_x in hl.tile([1792, 14]):
            rdim = hl.zeros([tile_x, 1024]).size(1)
            tmp0 = in0[
                256 * (hl.arange(rdim) // 512)
                + 512 * tile_x.index.reshape([tile_x, 1])
                + 7168 * ((hl.arange(rdim) // 256) % 2)
                + 14336 * tile_y.index.reshape([tile_y, 1, 1])
                + hl.arange(rdim) % 256
            ].to(torch.float32)
            ...  # in1 likewise; the mean and variance over the row

    No seed fired for that kernel, so its search started from the default
    (32 x 16 rows of scalar lanes) and random configs.  On GB300 (cold, the
    same harness) a full search of it ended at 25.12 us with two rows per
    CTA on 256 threads of 2-element packets, where one row per CTA on 64
    threads of 16-element packets reads 22.51 and on 128 threads of 8
    elements 24.50 (Inductor's Triton kernel, 64 threads of 16 elements:
    21.11).  The seeds are those two layouts, the one-vector rows at 16- and
    32-byte packets (``multiwarp_vector_row_seed_config``; 32 bytes from
    sm_100): ``N / V`` threads, a whole number of warps within the thread
    budget, each holding one packet of the row's static power-of-two extent,
    every block size 1, and register reloads.  A gathered row loads as
    packets (``_helion_affine_load``) at one packet per thread only; with two
    per thread its threads load the row element by element (53.8 us at that
    kernel's two-row form against 21.9 for its one-vector row).  And one row
    per CTA lies below the occupancy floor of a grid that large
    (``ConfigSpec.raise_grid_block_minimums`` starts its outer axis at two
    rows), so the search reaches it through the seeds only.

    Only gathered rows: a row that every load reads as a slice
    (``_row_loads_slices``) gets no seed.  helion.inductor's dropout,
    residual and RMSNorm or LayerNorm kernels read such rows, kept out of a
    loop by the ``hl.arange`` offsets of their ``hl.rand``.  A slice loads as
    vectors at whatever packet width and thread count the search draws, and
    their searches found the one-vector rows' basin and better ones unseeded:
    over 88 of them, cold full searches seeded with these rows and their
    two-row forms ranged from 2.3% slower to 0.5% faster than unseeded ones
    (GB300, two draws an arm at each point, the medians pooled per row
    shape: four fp32 shapes, rows of 256 to 1024 elements), where the
    gathered rows read 11% faster at d431181f's kernel and level at
    2eb9cc7a's.

    A row whose gathers step its lanes apart (``_row_gathers_lanes_apart``:
    DenseNet's transitions read the four elements of each pooling window two
    apart) holds no packet: each thread loads its V elements one by one, and
    fewer threads put fewer loads in flight.  It takes the row on the thread
    budget instead (``budget_row_seed_config``): over a BatchNorm of 88
    channels of 2048 pooled bf16 elements (better-benchmark
    var_mean_ba4e73ab2deb_00fa08bd, one row per CTA, GB300, cold, one
    process), 1024 threads of 2 elements read 3.29 us, 512 of 4 3.71, 256 of
    8 4.64 and 128 of 16 7.26, and of three full searches seeded with the
    packet rows one found the 1024 threads, two kept 512.

    No seed for an argmin or argmax row (its combine stays within a warp), a
    kernel with a block size that no root loop over the rows tiles
    (``_row_tile_groups``) or a tile loop fixed at more than one block (its
    rows would take the CTA's threads from the row's ``N / V``), a dynamic
    or non-power-of-two extent, a row with a load of anything but fp16,
    bf16 or fp32 elements along it (``_row_loads_floats``), or a packet
    width that leaves less than a warp of threads or more than the budget.
    """

    name = "cute_loopless_vector_rows"
    backend = "cute"

    @classmethod
    def get_seed_configs(
        cls, env: CompileEnvironment, device_ir: DeviceIR
    ) -> list[Config]:
        spec = env.config_spec
        block_id = _loopless_row(env)
        if (
            block_id is None
            or block_id in spec.cute_indexed_reduction_block_ids
            or _row_tile_groups(env, device_ir, block_id) is None
            or spec.cute_tile_symbolic_fixed_blocks
            or any(size != 1 for size in spec.cute_tile_fixed_block_sizes.values())
            or not _row_loads_floats(env, device_ir, block_id)
            or _row_loads_slices(env, device_ir, block_id)
        ):
            return []
        if _row_gathers_lanes_apart(env, device_ir, block_id):
            budget = cls.budget_row_seed_config(env, block_id)
            return [] if budget is None else [budget]
        seeds = CuteReductionTileHeuristic.vector_row_seed_configs(
            env, device_ir, block_id
        )
        twins = [
            twin
            for seed in seeds
            if (twin := cls.two_row_twin_seed_config(env, device_ir, seed, block_id))
            is not None
        ]
        return seeds + [twin for twin in twins if twin not in seeds]

    @classmethod
    def budget_row_seed_config(
        cls, env: CompileEnvironment, block_id: int
    ) -> Config | None:
        """The row on the thread budget (``max_reduction_threads``), its
        extent over the budget elements a thread (one when the extent fits),
        one row per CTA and register reloads: the most loads in flight a row
        takes where its gathers step lanes apart (``_row_gathers_lanes_apart``)
        and a packet would be V scalar loads.  None for a dynamic or
        non-power-of-two extent, less than a warp of threads, or a width the
        row's ``cute_vector_widths`` slot does not offer."""
        spec = env.config_spec
        extent = _cute_static_block_extent(env, block_id)
        if (
            extent is None
            or extent & (extent - 1)
            or block_id not in spec.num_threads.valid_block_ids()
            or block_id not in spec.cute_vector_widths.valid_block_ids()
        ):
            return None
        threads = min(spec.max_reduction_threads or MAX_THREADS_PER_BLOCK, extent)
        vec = extent // threads
        choices = (
            spec.cute_vector_widths.block_id_lookup(block_id)._fragment(spec).choices
        )
        if threads < WARP_THREADS or threads % WARP_THREADS or vec not in choices:
            return None
        seed: dict[str, Any] = {
            "block_sizes": [1] * len(spec.block_sizes),
            "num_threads": _seq_config_list(spec.num_threads, {block_id: threads}),
            "cute_vector_widths": _seq_config_list(
                spec.cute_vector_widths, {block_id: vec}
            ),
            **CuteReductionTileHeuristic._row_reload_entries(spec, block_id),
        }
        return Config(**seed)

    #: Rows per CTA of a one-warp row's twin.
    TWIN_ROWS = 2

    @classmethod
    def two_row_twin_seed_config(
        cls,
        env: CompileEnvironment,
        device_ir: DeviceIR,
        one_vector: Config,
        block_id: int,
    ) -> Config | None:
        """The twin of ``one_vector``, a one-vector row of one warp: the same
        row, each row keeping its threads and its one packet per thread, at
        ``TWIN_ROWS`` rows of the innermost row tile axis per CTA (as many
        threads on that axis), and ``streaming`` loads where the row's
        gathers read their elements once (``_streamed_gather_slots``).

        A one-warp CTA is the smallest a row takes; two rows double its
        warps at the same per-row layout.  Swin's 512-wide bf16 rows
        (better-benchmark var_mean_6de4787c0d2d_2eb9cc7a, 32 threads of
        16-element packets) read 53.8 us at one row per CTA and 44.7 at two
        (GB300, cold, the default config's other knobs); two rows per CTA is
        where all three of that point's full searches ended.  A row of two
        or more warps keeps one row per CTA: d431181f's 1024-wide rows read
        21.9 us at one row per CTA, 20.5-20.9 with streaming loads, and 21.8
        at two rows with streaming loads.

        ``streaming`` (``ld.global.cs``: evict-first, for data read once) is
        what a gather that reads each element once calls for: 43.4 us at two
        rows per CTA against 44.7 with plain loads.  It goes to the gathers
        whose index is proven to give every row and lane an element of its
        own (``_reads_rows_once``); a twin whose gathers it cannot prove so
        keeps plain loads."""
        spec = env.config_spec
        threads = spec.num_threads.config_get(
            cast("list[int]", one_vector.config["num_threads"]), block_id, 0
        )
        axes = _row_tile_axes(env, device_ir, block_id)
        if threads != WARP_THREADS or not axes:
            return None
        rows = cls.TWIN_ROWS
        row_block = axes[-1]
        row_index = spec.block_sizes.block_id_to_index(row_block)
        row_count = _cute_static_block_extent(env, row_block)
        if (
            row_count is None
            or row_count % rows
            or rows > spec.block_sizes[row_index]._fragment(spec).high
            or row_block not in spec.num_threads.valid_block_ids()
        ):
            return None
        block_sizes = [1] * len(spec.block_sizes)
        block_sizes[row_index] = rows
        values = deepcopy(one_vector.config) | {
            "block_sizes": block_sizes,
            "num_threads": _seq_config_list(
                spec.num_threads, {row_block: rows, block_id: threads}
            ),
        }
        streamed = _streamed_gather_slots(env, device_ir, block_id)
        if streamed and "streaming" in (
            spec.load_eviction_policies.inner.search_values() or ()
        ):
            policies = spec.load_eviction_policies.default()
            for slot in streamed:
                policies[slot] = "streaming"
            values["load_eviction_policies"] = policies
        return Config.from_dict(values)


class CuteLaneSplitCtaRowHeuristic(AutotunerHeuristic):
    """One row per CTA, held in registers as one packet per thread of whole
    warps, for the lane-split row (``_lane_split_row_plan``) of a lone row
    kernel past one warp of packets: Inductor's persistent layout (XBLOCK 1,
    the row in registers across its sweeps), which
    ``CuteLaneSplitRowHeuristic``'s several rows per CTA on 8 or 16 threads
    leave out.  helion.inductor emits such a row for a BatchNorm in training
    whose channel is read in runs of the spatial size,
    ``rdim = hl.zeros([tile_x, 512]).size(1)`` with the input indexed
    ``16*x + 8192*(r // 16) + r % 16``.

    On GB300 that BatchNorm (bf16 [32, 512, 4, 4], the running statistics
    updated in place) searched to 2.98-3.01 us cold with four rows per CTA
    on 256 threads of 2-element packets; Inductor's persistent kernel takes
    2.53-2.59 (4 warps).  One row per CTA on 128 threads of 4-element
    packets takes 2.59 with its sweeps reloading the row from memory and
    2.53 with the row in registers and the bounds the launch proves
    dropped; with the run-time guard of each packet left in it takes
    2.60-2.62.  The seeds spell that layout at the 16-byte packet and at
    half of it (64 and 128 threads here; 128 and 256 for an fp32 row),
    with register reloads and ``cute_proven_bounds``: the flat index
    helion.inductor emits for the row is guarded against the tensor's
    extent, which the launch's thread and block extents prove, and the
    packet's guard otherwise stays a branch in front of every load and
    store.

    Only a row that a load gathers takes the family: an index tensor among
    the subscripts of a load along it (``_row_loads_slices`` false), the
    flat index whose guard the launch's extents prove.  A row every load
    reads as a slice (``x[tile, :]``: a dropout's RMSNorm or LayerNorm) has
    no such guard, so the knob changes none of its code, and the one-row
    layouts lose to the searched ones there; it keeps the seeds and the
    search space it had.

    ``register_facts`` opens the knob, with the exact input metadata it
    reads, on the kernel's structure alone (``_lone_row_block``), whatever
    the row's extent and the tensors' sizes, so the search space is the same
    at every extent (``autotune_multi``); the seeds plant only where the row
    plan, which reads the extent and the row's loads, takes whole warps of
    packets."""

    name = "cute_lane_split_cta_rows"
    backend = "cute"
    CACHE_SPECIALIZATION_FACTS = frozenset({"input_tensor_metadata"})
    # Bytes of a thread's packet: the 16-byte packet and half of it.
    PACKET_BYTES = (16, 8)

    @classmethod
    def _lone_row_block(
        cls, env: CompileEnvironment, device_ir: DeviceIR
    ) -> int | None:
        """The block a lone lane-split row reduces, from the kernel's
        structure alone: a kernel bound with static shapes (whose binding
        the exact input metadata already keys, so the knob costs no binding
        of its own), one tile axis and one reduction no reduction loop rolls
        (``cute_lone_row_reduction``), one root grid, sized reductions of
        that block alone, a static row extent, and a load that gathers the
        row (``_row_loads_slices`` false).  No dtype or tensor size is
        read: the row plan's packet width falls back to tensors whose sizes
        only happen to match the row's (``_cute_tile_inner_block_dtype``),
        so it differs between shapes of one kernel.  The loads along the row
        are those whose last dim is the row's static extent or the symbol of
        its block padded to a power of two (``_loads_along_row``), the same
        loads in every binding (the tile dims stay symbols), so whether one
        of them gathers is a fact of the structure too."""
        spec = env.config_spec
        blocks = cute_lone_row_reduction(spec, spec.cute_vector_widths)
        fact = spec.reduction_kernel_fact
        if (
            not env.settings.static_shapes
            or blocks is None
            or fact is None
            or len(device_ir.grid_block_ids) != 1
        ):
            return None
        block_id = blocks[1]
        if (
            not fact.reductions
            or any(
                descriptor.block_id != block_id
                or descriptor.category not in SIZED_REDUCTION_CATEGORIES
                for descriptor in fact.reductions
            )
            or spec.cute_static_reduction_extents.get(block_id) is None
            or _row_loads_slices(env, device_ir, block_id)
        ):
            return None
        return block_id

    @classmethod
    def register_facts(
        cls, env: CompileEnvironment, device_ir: DeviceIR
    ) -> frozenset[CompilerHeuristicSpecializationFact]:
        # Independent of seed generation, so a pinned config of the knob and
        # a compilation without heuristics stay cache-safe; it runs before
        # the seeds, which spell the knob, on the same structure.
        if cls._lone_row_block(env, device_ir) is None:
            return frozenset()
        enable_cute_proven_bounds(env.config_spec)
        return cls.CACHE_SPECIALIZATION_FACTS

    @classmethod
    def get_seed_configs(
        cls, env: CompileEnvironment, device_ir: DeviceIR
    ) -> list[Config]:
        """One packet per thread at each of ``PACKET_BYTES``, the threads a
        whole number of warps past one, one row per CTA on the lone row's
        plan (``_lane_split_row_plan``), where its row axis admits one."""
        spec = env.config_spec
        plan = (
            None
            if cls._lone_row_block(env, device_ir) is None
            else _lane_split_row_plan(env, device_ir)
        )
        if plan is None or spec.block_sizes[plan.row_index]._fragment(spec).low > 1:
            return []
        width_choices = (
            spec.cute_vector_widths.block_id_lookup(plan.block_id)
            ._fragment(spec)
            .choices
        )
        seeds: list[Config] = []
        for packet_bytes in cls.PACKET_BYTES:
            vec = plan.vec * packet_bytes // 16
            if vec < 2 or vec not in width_choices or plan.extent % vec:
                continue
            threads = plan.extent // vec
            if threads % WARP_THREADS or not (
                2 * WARP_THREADS <= threads <= MAX_THREADS_PER_BLOCK
            ):
                continue
            seeds.append(
                _lane_split_seed(spec, plan, 1, threads, vec, cute_proven_bounds=True)
            )
        return seeds


class CuteFlooredWarpRowHeuristic(_RowPlanFamily):
    """The warp rows on grids too large for one row per CTA.

    ``CuteReductionTileHeuristic`` declines a row kernel whose innermost tile
    axis cannot be searched at one row per CTA: 25216 rows exceed the grid
    budget, so ``ConfigSpec.raise_grid_block_minimums`` starts the axis at
    two rows.  Its narrow-chunk and one-vector seeds are one row per CTA,
    but its warp rows (``warp_rows_seed_configs``) hold two and four, so
    such a kernel takes the ones at or above its floor.

    The gate is the row plan and that floor, read from the row axis: a row
    kernel ``CuteReductionTileHeuristic`` declines for another reason gets
    no warp rows here, and neither does one the plan declines where that
    heuristic would not (a second root loop, a row that loads no packets).
    """

    name = "cute_floored_warp_rows"

    @classmethod
    def plan_seed_configs(
        cls, env: CompileEnvironment, device_ir: DeviceIR, plan: _RowPlan
    ) -> list[Config]:
        spec = env.config_spec
        if spec.block_sizes[plan.row_index]._fragment(spec).low <= 1:
            return []
        return CuteReductionTileHeuristic.warp_rows_seed_configs(env, device_ir)


class CuteSliceSweepPacketHeuristic(_RowPlanFamily):
    """The warp rows with one packet per thread on the slices swept beside
    the row.

    The warp-rows seeds (``CuteReductionTileHeuristic.warp_rows_seed_configs``)
    set the reduced row's vector width only.  A kernel that sweeps other
    full-slice blocks after the reduction (Qwen3's and Gemma's q/k RMSNorm
    followed by the rotary embedding over the two half rows) then loads and
    stores those slices as scalars: with 32 row threads each thread walks
    ``slice / 32`` scalar lanes.  This twin of each warp-rows seed keeps its
    geometry and gives every such slice its per-thread share as one vector
    (``slice_packet_entries``): 8-byte packets for the 128-element half rows
    of a 256-wide bf16 row.  Only the widths change: beside 32 row threads
    and two or more rows a slice fits at most 16 threads of its own, so it
    indexes the row's axis without a thread count of its own.
    """

    name = "cute_slice_sweep_packets"

    @classmethod
    def plan_seed_configs(
        cls, env: CompileEnvironment, device_ir: DeviceIR, plan: _RowPlan
    ) -> list[Config]:
        spec = env.config_spec
        slices = slice_packet_entries(env, device_ir, plan.block_id, WARP_THREADS)
        if slices is None or not slices[1]:
            return []
        seeds: list[Config] = []
        for warp_rows in CuteReductionTileHeuristic.warp_rows_seed_configs(
            env, device_ir
        ):
            values = deepcopy(warp_rows.config)
            widths = cast("list[int]", values["cute_vector_widths"])
            for slice_block, width in slices[1].items():
                widths[spec.cute_vector_widths.block_id_to_index(slice_block)] = width
            seeds.append(Config.from_dict(values))
        return seeds


class CuteFlooredPacketRowHeuristic(_RowPlanFamily):
    """One packet per thread on the rows of a floored grid that the other
    families of the row plan leave without a seed, or with the 16-byte warp
    rows alone.

    A grid too large for one row per CTA
    (``ConfigSpec.raise_grid_block_minimums``) starts some tile axis at two
    blocks or more, so ``CuteReductionTileHeuristic`` declines the kernel,
    and three kinds of row get nothing from the other families either: one
    whose outer tile axes start above one block per CTA (the families hold
    those axes at one block), one of whole warps of packets whose floor is
    above the four rows of the warp rows, and one that no packet tiles (49
    keys: the masked-tail rows need an even length).  Their searches start
    from the default config, one thread per element, unless a family
    outside the row plan seeds the kernel: the one-warp rows of
    ``CuteSharedOperandRowsHeuristic`` take some rows on several tile axes.
    Those seeds are appended behind this one, which is the lead seed there
    too; neither was timed beside the other.  A fourth kind gets
    the warp rows alone, whose 16-byte packets on a warp of threads are not
    the fastest row there.

    The seed is the warp rows' form (``CuteReductionTileHeuristic.
    rolled_rows_seed``: a rolled trip, strided lanes, register-prefetch
    reloads) with:

    * the widest packet the row loads (``_row_packet_elements``), of at most
      ``PACKET_BYTES``, one per thread and trip;
    * as many threads as the row has packets, when that is a power of two:
      the row is then one trip.  A row no packet tiles (49 elements in
      packets of four) takes ``MIN_ROW_THREADS`` threads in trips of one
      packet each, the last one partial.  Such a row was timed at four
      trips alone (the 49 keys); the other trip counts it is seeded at, two
      to ``CuteSubwarpRowHeuristic.MAX_THREAD_PACKETS`` as for the
      masked-tail rows, are extrapolated.  The trips count packets of any
      width, where that cap counts 16-byte ones: sixteen trips of a 32-byte
      packet give a thread twice the bytes it walks of those rows;
    * every tile axis at its floor with a thread per block, and, where that
      leaves a CTA under two warps, the missing rows on the innermost tile
      axis they divide.  A block that does not divide its axis masks every
      load of the CTA, so a floor that does not divide gets no seed;
    * the tile axes in reversed order, the innermost fastest across CTAs
      (``_reversed_root_loop_orders``).

    On B200, against the best config any search of the kernel found, timed
    in one process (the default config in parentheses): a masked softmax
    over 64 x 16 x 256 rows of 256 bf16 keys (floors 2, 1 and 4 blocks)
    1.02x (2.54x); a LayerNorm over 100352 rows of 256 (floor 8) 1.01x
    (3.63x); two windowed-attention softmaxes over 512 x 16 x 49 rows of 49
    keys read through an int64 index row (floors 4, 1, 1) 1.04x and 0.92x
    (1.86x and 1.68x); a causal softmax over 32 x 16 x 128 rows of 128 fp32
    scores beside a bool mask (floors 1, 1, 4) 1.21x, where the 16-byte warp
    rows read 1.55x (2.25x).  On those kernels the same seed read 3 to 11%
    slower in the source loop order, 15% slower with the floor of an outer
    axis walked by one thread, 17% slower with the LayerNorm's row
    persistent, 1.5 to 1.6x and 2.6x slower with 8 and 16 threads on the
    49-wide rows, and the 16-byte warp rows at the floors read 1.46x on the
    first kernel.

    No seed for:

    * a grid without a floor above one block (``CuteReductionTileHeuristic``
      seeds it), and a row the subwarp or the masked-tail rows seed (theirs
      is this layout);
    * a target that loads no 32-byte packet in one instruction (before
      sm_100): no such target was timed;
    * a row without a packet of two elements or more: one no floating-point
      stream walks, and one whose streams start their rows on no such
      packet (contiguous rows of 49 keys; ``_row_packet_elements``);
    * a row whose packet row has the layout of one of its warp rows: streams
      whose rows start on 16 bytes and not on 32 (256 bf16 elements stored
      264 apart) leave a warp of 16-byte packets, which the floor's two rows
      make the first of the warp rows.  The kernel keeps its seed list, and
      no seed of it leads: the packet row would add its reversed tile order
      alone, or the row's thread count spelled for a swept slice, which the
      warp row's twin with packets on the slices renders alike;
    * a CTA with more thread axes than a launch has: the row's threads take
      one and each block above one another, so three tile axes that start
      above one block leave one of them a single thread (the layout that
      read 15% slower above);
    * a row of whole packets that are no power of two of them, fewer than
      ``MIN_ROW_THREADS``, or more than two warps of them (a row longer
      than one trip of a two-warp CTA: such rows packed two warps to a CTA
      read 2.1x of their best configs, behind the default config on five
      kernels of nine), and a row no packet tiles of less than two trips or
      more than ``CuteSubwarpRowHeuristic.MAX_THREAD_PACKETS``;
    * a CTA the floors alone fill past ``MAX_CTA_THREADS`` (the layouts
      timed hold two to four warps), and a grid of fewer than
      ``MIN_CTAS_PER_SM`` CTAs per SM (rows packed so leave a small grid
      idle: nine kernels of 1 to 128 rows read 8.1x of their best configs);
    * a tile axis without a static extent, a block that does not divide its
      axis, and a slice swept beside the row that takes no packet per row
      thread (``slice_packet_entries``).
    """

    name = "cute_floored_packet_rows"
    OUTER_FLOORS = True
    # The grid's CTAs per SM decide whether the seed is emitted, so every
    # kernel that passes the other gates is keyed on the count
    # (``register_facts``), with or without the seed.
    CACHE_SPECIALIZATION_FACTS = frozenset({"device_num_sm"})
    #: Bytes of the widest packet a thread loads.
    PACKET_BYTES = 32
    #: Threads of the CTA the rows fill: two warps.
    CTA_THREADS = 2 * WARP_THREADS
    #: The most threads the floors may put in a CTA.
    MAX_CTA_THREADS = 4 * WARP_THREADS
    MIN_ROW_THREADS = 4
    MIN_CTAS_PER_SM = 8

    @classmethod
    def row_trip(cls, extent: int, vec: int) -> tuple[int, int] | None:
        """``(threads, elements of a trip)`` of a row of ``extent`` elements
        loaded in packets of ``vec``, one per thread and trip, or ``None``
        for a row these seeds do not take."""
        packets, rest = divmod(extent, vec)
        if not rest:
            # One trip of every packet of the row.
            if (
                packets & (packets - 1)
                or not cls.MIN_ROW_THREADS <= packets <= cls.CTA_THREADS
            ):
                return None
            return packets, extent
        # No packet tiles the row: trips of the fewest threads.
        trip = cls.MIN_ROW_THREADS * vec
        if not 2 <= -(-extent // trip) <= CuteSubwarpRowHeuristic.MAX_THREAD_PACKETS:
            return None
        return cls.MIN_ROW_THREADS, trip

    @classmethod
    def register_facts(
        cls, env: CompileEnvironment, device_ir: DeviceIR
    ) -> frozenset[CompilerHeuristicSpecializationFact]:
        """The SM count, for every kernel that passes the gates other than
        the count (``_seed_of_plan``), with or without the seed: a binding
        whose grid was too small for one device's SMs would serve a device
        of fewer, on which the family seeds.  None with the heuristics
        disabled, which seed nothing."""
        # The plan walks the kernel's accesses: only for a floored grid.
        if env.settings.disable_autotuner_heuristics or not cls._floored_grid(
            env.config_spec
        ):
            return frozenset()
        plan = _row_plan(env, device_ir)
        if plan is None or cls._seed_of_plan(env, device_ir, plan) is None:
            return frozenset()
        return cls.CACHE_SPECIALIZATION_FACTS

    @staticmethod
    def _floored_grid(spec: ConfigSpec) -> bool:
        """Whether some tile axis starts above one block, on a target that
        loads a 32-byte packet in one instruction."""
        return _loads_32_byte_packets(spec) and any(
            item._fragment(spec).low > 1 for item in spec.block_sizes
        )

    @classmethod
    def plan_seed_configs(
        cls, env: CompileEnvironment, device_ir: DeviceIR, plan: _RowPlan
    ) -> list[Config]:
        planned = cls._seed_of_plan(env, device_ir, plan)
        if planned is None:
            return []
        num_sm = _device_num_sm(env)
        if num_sm is None or planned[1] < cls.MIN_CTAS_PER_SM * num_sm:
            return []
        return [planned[0]]

    @classmethod
    def _seed_of_plan(
        cls, env: CompileEnvironment, device_ir: DeviceIR, plan: _RowPlan
    ) -> tuple[Config, int] | None:
        """The seed and the CTAs of its grid for a plan that passes every
        gate but the SM count's."""
        spec = env.config_spec
        fragments = [item._fragment(spec) for item in spec.block_sizes]
        if (
            not cls._floored_grid(spec)
            # The two families take no plan with floored outer axes
            # (``seed_configs_of_plan``).
            or any(
                family.seed_configs_of_plan(env, device_ir, plan)
                for family in (CuteSubwarpRowHeuristic, CuteMaskedTailRowHeuristic)
            )
        ):
            return None
        extents: list[int] = []
        for item in spec.block_sizes:
            extent = _cute_static_block_extent(env, item.block_id)
            if extent is None:
                return None
            extents.append(extent)
        vec = _row_packet_elements(env, device_ir, plan, cls.PACKET_BYTES)
        width_choices = (
            spec.cute_vector_widths.block_id_lookup(plan.block_id)
            ._fragment(spec)
            .choices
        )
        row = cls.row_trip(plan.extent, vec) if vec in width_choices else None
        if vec < 2 or row is None:
            return None
        threads, trip = row
        trips_fragment = spec.reduction_loops[0]._fragment(spec)
        if not trips_fragment.low <= trip <= trips_fragment.high:
            return None
        # Every tile axis at its floor; a CTA under two warps takes the
        # missing rows on the innermost tile axis they divide.
        blocks = [fragment.low for fragment in fragments]
        missing = cls.CTA_THREADS // (threads * math.prod(blocks))
        if missing > 1:
            axes = _row_tile_axes(env, device_ir, plan.block_id)
            assert axes is not None
            for block_id in reversed(axes):
                index = spec.block_sizes.block_id_to_index(block_id)
                size = blocks[index] * missing
                if size <= fragments[index].high and extents[index] % size == 0:
                    blocks[index] = size
                    break
            else:
                return None
        if threads * math.prod(blocks) > cls.MAX_CTA_THREADS or any(
            extent % size for size, extent in zip(blocks, extents, strict=True)
        ):
            return None
        # The row's threads take one thread axis of the launch and every
        # block above one another: a tile axis past the last is walked by
        # one thread, whatever thread count the seed spells for it
        # (``PerThreadNDTileStrategy._demote_blocks_beyond_thread_axes``).
        axis_limit = env.backend.thread_axis_limit()
        assert axis_limit is not None
        if 1 + sum(size > 1 for size in blocks) > axis_limit:
            return None
        ctas = math.prod(
            extent // size for size, extent in zip(blocks, extents, strict=True)
        )
        # A tile axis fixed at one block is no block size of the config: a
        # CTA for each of its elements.
        (root_axes,) = device_ir.grid_block_ids
        for block_id in set(root_axes) - set(spec.block_sizes.valid_block_ids()):
            extent = _cute_static_block_extent(env, block_id)
            if extent is None:
                return None
            ctas *= extent
        # A slice beside the row takes at most the row's own packet
        # (slice_packet_entries).
        slices = slice_packet_entries(
            env, device_ir, plan.block_id, threads, 16 * vec // plan.vec
        )
        if slices is None:
            return None
        slice_threads, slice_widths = slices
        seed = CuteReductionTileHeuristic.rolled_rows_seed(
            spec,
            row_index=plan.row_index,
            block_id=plan.block_id,
            extent=trip,
            rows=blocks[plan.row_index],
            threads=threads,
            vec=vec,
            slice_threads=slice_threads,
            slice_widths=slice_widths,
            outer_blocks={
                index: size
                for index, size in enumerate(blocks)
                if index != plan.row_index and size > 1
            },
        )
        # A warp of 16-byte packets on the rows of a warp row is that warp
        # row's layout, in the form the two share (``rolled_rows_seed``): the
        # packet row would add its tile order alone.  Beside a swept slice
        # it is the layout of the warp row's twin
        # (``CuteSliceSweepPacketHeuristic``), which sweeps the slice on the
        # row's threads in the same packets without spelling their count.
        if (
            threads == WARP_THREADS
            and vec == plan.vec
            and any(
                warp_row.config["block_sizes"] == seed["block_sizes"]
                for warp_row in CuteFlooredWarpRowHeuristic.seed_configs_of_plan(
                    env, device_ir, plan
                )
            )
        ):
            return None
        loop_orders = _reversed_root_loop_orders(env)
        if loop_orders is not None:
            seed["loop_orders"] = loop_orders
        return Config.from_dict(seed), ctas


def row_packet_seed_configs(
    env: CompileEnvironment, device_ir: DeviceIR
) -> list[tuple[str, list[Config]]]:
    """The seeds of the five families by family name, in the order
    ``postprocess_seed_configs`` appends them: the warp rows of grids above
    one row per CTA, the rows that are no whole number of warps of packets,
    the rows that no packet width tiles, the warp rows with packets on the
    slices swept beside the row, then the packet rows of the floored grids
    the others leave out.  One row plan serves the five."""
    plan = _row_plan(env, device_ir)
    if plan is None:
        return []
    return [
        (family.name, family.seed_configs_of_plan(env, device_ir, plan))
        for family in (
            CuteFlooredWarpRowHeuristic,
            CuteSubwarpRowHeuristic,
            CuteMaskedTailRowHeuristic,
            CuteSliceSweepPacketHeuristic,
            CuteFlooredPacketRowHeuristic,
        )
    ]


class CuteEvictFirstRowsHeuristic(AutotunerHeuristic):
    """Try two FP32 rows per CTA when a single full-width trip needs padding.

    Each of two rows gets 256 threads. This keeps more reads in flight
    while each thread loads one 8-byte packet per trip. For a GB300 row
    sum over 16384 x 3072 FP32 values, the same layout took 34.82 µs with
    the L1 evict-first hint and 43.01 µs without it. Only try the hint on
    a single load of disjoint matrix rows covering the entire grid.
    """

    name = "cute_evict_first_rows"
    backend = "cute"
    ROWS = 2
    THREADS = 256
    WIDTH = 2

    @classmethod
    def get_seed_config(
        cls, env: CompileEnvironment, device_ir: DeviceIR
    ) -> Config | None:
        spec = env.config_spec
        if (
            len(spec.block_sizes) != 1
            or not _has_one_sized_reduction_loop(spec)
            or not _block_size_value_reachable(spec, 0, cls.ROWS)
            or not spec.supports_config_key("load_eviction_policies")
            or "first" not in spec.search_surface.eviction_policies()
        ):
            return None
        trip = cls.THREADS * cls.WIDTH
        extent = spec.cute_static_reduction_extents.get(
            spec.reduction_loops[0].block_id
        )
        if extent is None or extent.bit_count() <= 1 or extent % trip:
            return None
        # The same input may appear in both the original and rolled graphs.
        inputs = [fact for fact in spec.memory_op_facts if fact.kind == "load"]
        if len({fact.tensor_name for fact in inputs}) != 1 or any(
            fact.dtype != torch.float32 for fact in inputs
        ):
            return None
        # Check every input base and row start for 8-byte alignment.
        # Below, the rolled load must cover the only axis of the root grid.
        plan = _row_plan(env, device_ir)
        if (
            plan is None
            or _row_packet_elements(env, device_ir, plan, 8, require_aligned_base=True)
            != cls.WIDTH
        ):
            return None
        values = CuteReductionTileHeuristic.rolled_rows_seed(
            spec,
            row_index=plan.row_index,
            block_id=plan.block_id,
            extent=trip,
            rows=cls.ROWS,
            threads=cls.THREADS,
            vec=cls.WIDTH,
        )
        try:
            config = spec.normalized_config(Config.from_dict(values))
        except InvalidConfig:
            return None
        if any(config.config.get(k) != v for k, v in values.items()):
            return None
        # Rolling can duplicate a load or change its eviction slot.
        facts = device_ir.config_memory_op_facts(config)
        loads = [fact for fact in facts if fact.kind == "load"]
        if len(loads) != 1 or not row_streams(spec, facts):
            return None
        (load,) = loads
        (grid,) = device_ir.grid_block_ids
        if (
            len(grid) != 1
            or load.subscript_block_ids != (grid[0], None)
            or len(load.subscript_extents) != 2
            or load.subscript_extents[0] <= 1
            or len(load.subscript_strides) != 2
            or load.subscript_strides[0] < extent
        ):
            return None
        slot = load.eviction_index
        policies = spec.load_eviction_policies.default()
        if slot is None or not 0 <= slot < len(policies):
            return None
        policies[slot] = "first"
        return Config.from_dict(values | {"load_eviction_policies": policies})


class CuteWideRowReloadHeuristic(AutotunerHeuristic):
    """Try a cached second pass over a wide row with a shared vector.

    A reduction followed by scaling can reread the row from cache.
    This frees the registers that would hold the row across the reduction.
    Keep the first read in L1 and favor L2 for the reread and shared vector.
    """

    name = "cute_wide_row_reload"
    backend = "cute"
    ELEMENTS_PER_TRIP = 16

    @classmethod
    def get_seed_config(
        cls, env: CompileEnvironment, device_ir: DeviceIR, *, chunk: int | None = None
    ) -> Config | None:
        spec = env.config_spec
        if (
            len(spec.block_sizes) != 1
            or not _loads_32_byte_packets(spec)
            or not _block_size_value_reachable(spec, 0, 1)
            or not spec.supports_config_key("load_eviction_policies")
            or not {"last", "l2_last"}.issubset(spec.search_surface.eviction_policies())
            or not any(f.kind == "load" and f.ndim == 1 for f in spec.memory_op_facts)
        ):
            return None
        plan = _row_plan(env, device_ir)
        if plan is None or plan.vec != 8:
            return None
        # The search seed covers the padded row in two trips. The streamed
        # default uses the same packet and shared-vector proofs for its trip.
        if chunk is None:
            chunk = (1 << (plan.extent - 1).bit_length()) // 2
        threads = chunk // cls.ELEMENTS_PER_TRIP
        if (
            not 4 * WARP_THREADS <= threads <= 8 * WARP_THREADS
            or _row_packet_elements(env, device_ir, plan, 32, require_aligned_base=True)
            != cls.ELEMENTS_PER_TRIP
        ):
            return None
        # At eight warps two narrower packets and streaming stores gave
        # steadier times on GB300. At four warps a single wide load won.
        stream = threads == 8 * WARP_THREADS
        values = CuteReductionTileHeuristic.rolled_rows_seed(
            spec,
            row_index=plan.row_index,
            block_id=plan.block_id,
            extent=chunk,
            rows=1,
            threads=threads,
            vec=plan.vec if stream else cls.ELEMENTS_PER_TRIP,
        )
        # Leave reloads at their automatic policy.
        values.pop("cute_reduction_reloads", None)
        if stream:
            values["cute_store_policy"] = "streaming"
        else:
            values.update(
                cute_independent_reduction=True,
                cute_replicated_reduction=True,
                cute_wide_packet_hints=True,
            )
        try:
            seed = spec.normalized_config(Config.from_dict(values))
        except InvalidConfig:
            return None
        if any(seed.config.get(k) != v for k, v in values.items()):
            return None

        facts = device_ir.config_memory_op_facts(seed)
        streams = row_streams(spec, facts)
        if len(streams) != 1:
            return None
        (slots,) = streams.values()
        if len(slots) != 2:
            return None
        policies = spec.load_eviction_policies.default()
        shared = False
        for fact in facts:
            if fact.kind != "load":
                continue
            slot = fact.eviction_index
            if slot is None or not 0 <= slot < len(policies):
                return None
            if fact.tensor_name not in streams:
                if (
                    fact.ndim != 1
                    or fact.indexed_block_ids != (plan.block_id,)
                    # A per-row scale can have the same length as a row.
                    # Only a full slice is shared across the grid.
                    or fact.subscript_block_ids != (None,)
                    or fact.subscript_affine_block_ids != (None,)
                    or fact.gather_numel is not None
                    or fact.subscript_is_scalar != (False,)
                    or fact.subscript_strides != (1,)
                ):
                    return None
                shared = True
            policies[slot] = "last" if slot == slots[0] else "l2_last"
        if not shared:
            return None
        return Config.from_dict(values | {"load_eviction_policies": policies})


def streamed_row_default(
    env: CompileEnvironment,
    device_ir: DeviceIR,
    full_chunks: Sequence[Config],
    reload_seed: Config | None,
) -> Config | None:
    """Keep a large normalization's row in registers on SM107.

    Use the packet families' existing layout and cache proofs. The fp32 path
    processes 32 values per thread per trip for a max, sum and normalize.
    The bf16 path holds at most 64 values per thread across the trips beside
    a shared weight. Hint retention on the first stream load and on the
    shared vector alone.
    """
    spec = env.config_spec
    if (
        spec.target_device_capability != (10, 7)
        or not env.settings.static_shapes
        or env.settings.autotune_config_overrides
        or len(spec.block_sizes) != 1
        or len(device_ir.rolled_reductions) != 1
        or not full_chunks
        or device_ir.has_atomic_ops()
    ):
        return None
    plan = _row_plan(env, device_ir)
    row = spec.block_sizes[0].block_id
    rows = _cute_static_block_extent(env, row)
    if plan is None or rows is None or plan.extent not in (2048, 4096, 8192):
        return None
    root = device_ir.graphs[device_ir.rolled_reductions[0].original_graph_id]
    # Keep these schedules to the measured dataflows. A masked access,
    # additional computation or another pass can change the register budget.
    for node in root.graph.nodes:
        if node.target in (language_load, language_store) and (
            node.kwargs
            or any(
                v is not None
                for v in node.args[2 if node.target is language_load else 3 :]
            )
        ):
            return None
    ops = tuple(
        node.target
        for node in root.graph.nodes
        if node.op == "call_function"
        and node.target
        not in (
            _tracing_ops._get_symnode,
            _tracing_ops._host_tensor,
            _tracing_ops._mask_to,
            _tracing_ops._inductor_lowering_extra,
        )
    )
    aten = torch.ops.aten
    convert = torch.ops.prims.convert_element_type.default
    if env.settings.fast_math and ops == (
        language_load,
        aten.amax.default,
        aten.sub.Tensor,
        aten.exp.default,
        aten.sum.dim_IntList,
        aten.div.Tensor,
        language_store,
    ):
        dtype = torch.float32
        packet = 16
        seed = next(
            (
                c
                for c in full_chunks
                if c.get("num_threads")
                == _seq_config_list(spec.num_threads, {row: 1, plan.block_id: 128})
                and c.get("cute_independent_reduction")
                and c.get("cute_replicated_reduction")
            ),
            None,
        )
        if seed is None:
            return None
        # Two warps for a short row, four for a full trip. Roll the
        # longest row in two trips to keep each trip at 32 values per lane.
        chunk = min(plan.extent, 4096)
        values = deepcopy(seed.config) | {
            "num_threads": _seq_config_list(
                spec.num_threads, {row: 1, plan.block_id: chunk // 32}
            ),
            "reduction_loops": [chunk],
            "cute_pdl": False,
            "cute_warp_fp32_redux": True,
        }
        values.pop("cute_pdl_spread", None)
    elif ops == (
        language_load,
        convert,
        aten.mul.Tensor,
        aten.mean.dim,
        aten.add.Tensor,
        aten.rsqrt.default,
        language_subscript,
        aten.mul.Tensor,
        language_load,
        convert,
        aten.mul.Tensor,
        convert,
        language_store,
        language_store,
    ):
        dtype = torch.bfloat16
        packet = 32
        # The ordinary two-trip seed has the 2048-element chunk only for
        # 4096 columns. For the other widths prove the same chunk directly.
        chunk = 2048
        if plan.extent != 2 * chunk:
            reload_seed = CuteWideRowReloadHeuristic.get_seed_config(
                env, device_ir, chunk=chunk
            )
        if reload_seed is None:
            return None
        threads = max(64, plan.extent // 64)
        # The row packet proof checks streams, but the shared weight does
        # not carry the grid axis. It too needs a full aligned load.
        assert device_ir.host_function is not None
        with device_ir.host_function:
            for access in _memory_accesses(device_ir):
                if access is None:
                    return None
                tensor, _ = access
                if (
                    tensor.ndim == 1
                    and tensor.dtype == dtype
                    and not base_aligned_for_seed(env, tensor, packet)
                ):
                    return None
        values = deepcopy(reload_seed.config) | {
            "num_threads": _seq_config_list(
                spec.num_threads, {row: 1, plan.block_id: threads}
            ),
            "cute_lane_unroll": chunk
            // (threads * CuteWideRowReloadHeuristic.ELEMENTS_PER_TRIP),
            "cute_reduction_reloads": _seq_config_list(
                spec.cute_reduction_reloads, {plan.block_id: "register"}
            ),
        }
    else:
        return None
    if (
        rows * plan.extent * dtype.itemsize <= _device_l2_bytes(env)
        or _row_packet_elements(env, device_ir, plan, packet, require_aligned_base=True)
        != packet // dtype.itemsize
    ):
        return None
    facts = device_ir.config_memory_op_facts(Config.from_dict(values))
    streams = row_streams(spec, facts)
    if len(streams) != 1:
        return None
    (slots,) = streams.values()
    loads = [op for op in facts if op.kind == "load"]
    stores = [op for op in facts if op.kind == "store"]
    if len(loads) != 3 or len(slots) != (3 if dtype == torch.float32 else 2):
        return None
    if len(stores) != (1 if dtype == torch.float32 else 2):
        return None
    if any(
        op.dtype != dtype
        or op.subscript_block_ids != (row, None)
        or op.subscript_extents != (rows, plan.extent)
        or op.subscript_strides != (plan.extent, 1)
        for op in (*loads[: len(slots)], stores[0])
    ):
        return None
    if len(stores) == 2 and (
        stores[1].dtype != torch.float32
        or stores[1].subscript_block_ids != (row,)
        or stores[1].subscript_strides != (1,)
    ):
        return None
    policies = spec.load_eviction_policies.default()
    for op in loads:
        slot = op.eviction_index
        if slot is None or not 0 <= slot < len(policies) or op.dtype != dtype:
            return None
        if slot == slots[0] or op.tensor_name not in streams:
            policies[slot] = "l2_last"
    values["load_eviction_policies"] = policies
    candidate = Config.from_dict(values)
    try:
        normalized = spec.normalized_config(
            Config.from_dict(spec.promoted_default_values(values))
        )
    except InvalidConfig:
        return None
    if any(normalized.get(k) != v for k, v in values.items()):
        return None
    return candidate
