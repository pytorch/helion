"""The Metal autotuner's seeds for row grids, derived from structure.

A row grid whose rows run tile passes over one extent
(``sibling_row_loop_blocks``) is seeded with every pass as ``T`` threads by
``V`` contiguous lanes:

- ``V`` is one 16-byte load per thread of the widest element a pass reduction
  records (8 elements of fp16/bf16, 4 of fp32), CuTe's tile-vec vector width;
- ``T`` is one SIMD group, whose reductions are barrier-free ``simd_*``
  collectives, or four.

Where a thread's registers hold its share of the row (``metal_tile_stash``),
the four-SIMD-group seed gives way to one whose later passes read the first
pass's loads from them: one SIMD group a row, ``V`` 8 bytes, as many rows as
the one-SIMD-group seed (``_stash_seed``).  It takes that seed's place only
where the four-SIMD-group seed applies, so the count of seeds stays.

Reaching that layout from the default config takes a larger pass block and a
pass thread count other than 0, 1 or the fragment's maximum in one move,
which the search's neighbours never make.

A row grid with two or more pass loops over at least 64 rows is also
seeded, ahead of those, with one row per threadgroup at 512 and 1024
threads, each thread taking up to 64 lanes so a tile covers the row in few
steps: every pass re-reads the row, which then stays in cache where packed
rows would overflow it.

A row grid with one pass loop that reduces, at least 16 times as long as
the V-lane seeds' widest tile, over at least 64 rows, whose pass has the
whole threadgroup (no reduction dim reserves threads), is also seeded,
ahead of the V-lane seeds, with one row per threadgroup on all 1024
threads, each thread taking two 16-byte loads a step: few steps cover the
row, and the grid fills the GPU where its rows are few.  A cap on the pass
block clamps that tile as it clamps every seed's; the seed stays only
while its tile is wider than the V-lane seeds'.

A pass reduced after its loop needs one element per thread
(``MetalBlockReductionStrategy._needs_loop_carried_accumulator``), so it is
seeded at ``V = 1`` across the whole thread budget instead, its row block at
the occupancy floor.  Otherwise the row block fills a threadgroup of four SIMD
groups (CuTe's ``rows_per_cta``), never below its occupancy floor.  The
occupancy floor packs rows so the row grid launches at most
``GRID_PROGRAMS_PER_COMPUTE_UNIT`` threadgroups per compute unit; the
search itself may go below it (Metal leaves grid blocks unfloored and screens
candidates on their work per threadgroup, ``grid_budget``).  Rows go on
threads when ``rows * T`` fits the budget, else serially on one thread.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch
from torch.fx import Node

from ..._compat import num_compute_units
from ...autotuner.config_spec import GRID_PROGRAMS_PER_COMPUTE_UNIT
from ...runtime.config import Config
from ..autotuner_heuristics.registry import AutotunerHeuristic
from ..cute.loop_nesting import sibling_row_loop_blocks
from ..inductor_lowering import ReductionLowering
from ._constants import MAX_THREADS_PER_THREADGROUP
from ._constants import SIMD_WIDTH
from .backend import MetalBackend
from .loop_counter import steps_fit_int
from .scalar_partition import full_thread_tile_config
from .strided_reduction_heuristic import _access_strides

if TYPE_CHECKING:
    from ...autotuner.config_fragment import BlockSizeFragment
    from ..compile_environment import CompileEnvironment
    from ..device_ir import DeviceIR

_VECTOR_BYTES = 16
_SIMD_GROUPS_PER_ROW = (1, 4)
# Threadgroups of one SIMD group measured 6-10% slower than four rows of them
# on 12672-wide fp16 rows.
_SIMD_GROUPS_PER_THREADGROUP = 4
# A row its passes re-read: threads of a one-row threadgroup, and the most
# lanes each takes so the tile covers the row in few steps.
_REREAD_THREADS = (512, 1024)
_REREAD_MAX_LANES = 64
# The streaming default's pass layout: a threadgroup of threads of 4
# consecutive 2-byte lanes, 8 bytes a thread a tile, over 4096-element pass
# blocks.
_STREAM_THREADS = MAX_THREADS_PER_THREADGROUP
_STREAM_LANES = 4
# Rows a one-row seed (re-read or long pass) needs, one threadgroup each,
# to occupy the GPU.
_ONE_ROW_MIN_ROWS = 64
# A row grid's one pass loop that reduces, at least this many times as long
# as the widest V-lane seed's tile, is seeded first with one row per
# threadgroup at the full threadgroup, each thread taking this many 16-byte
# loads a step: few steps cover the row, so few of its per-step combines
# run, and the grid's threadgroups fill the GPU where its rows are few.
# BatchNorm statistics over rows of 100352 bf16 values (256 rows, one pass)
# ran their kernel in 168-201 us at 1024 threads of 16 lanes against 414-441
# us at the V-lane seed's 128 threads of 8 (M4 Max); 4, 8, 32 and 64 lanes
# ran 273-306, 225-232, 191-229 and 231-273 us.
_LONG_PASS_STEPS = 16
_LONG_PASS_LOADS = 2
# A stash seed's thread reads this many bytes of contiguous lanes a trip
# (``_stash_seed``): four fp16 lanes.  On an M4 Max, softmax over 4096 rows of
# 2176 fp16 values, stashed, ran in 34 us at four lanes a thread (17 trips of
# 128 elements), 48 us at sixteen (five trips of 512) and 76 us at eight.
_STASH_VECTOR_BYTES = 8


def _occupancy_floor(rows: int, fragment: BlockSizeFragment) -> int:
    """The fewest rows per threadgroup that keep the row grid within the
    grid floor's budget (``GRID_PROGRAMS_PER_COMPUTE_UNIT`` threadgroups per
    compute unit, as ``ConfigSpec.raise_grid_block_minimums`` floors a
    one-axis grid, which Metal leaves unfloored): a power of two, at most the
    fragment's default and maximum.

    On MPS ``num_compute_units()`` returns its CUDA fallback of 128, not the
    GPU's cores (``grid_budget.gpu_cores()``: 16 on an M4 Pro), so this bound
    is 8x the one ``grid_budget.occupancy_budget()`` screens grids by.  It is
    kept so the seeds stay as they were; fixing ``num_compute_units`` on MPS
    (a follow-up) would change both."""
    per = min(
        rows // (num_compute_units() * GRID_PROGRAMS_PER_COMPUTE_UNIT),
        fragment.default_val,
    )
    if per < 2:
        return fragment.low
    return max(fragment.low, min(1 << (per.bit_length() - 1), fragment.high))


def _reduces_pass_after_loop(
    device_ir: DeviceIR, pass_block_ids: tuple[int, ...]
) -> bool:
    """Whether a reduction over a pass block sits outside that block's loop."""
    # ``device_ir`` imports ``helion.Config``, which is not yet defined when
    # ``runtime.kernel`` imports the heuristic registry and with it this module.
    from ..device_ir import ForLoopGraphInfo

    for info in device_ir.graphs:
        loop_blocks = info.block_ids if isinstance(info, ForLoopGraphInfo) else []
        for node in info.graph.nodes:
            lowering = node.meta.get("lowering")
            if (
                isinstance(lowering, ReductionLowering)
                and lowering.block_index in pass_block_ids
                and lowering.block_index not in loop_blocks
            ):
                return True
    return False


def _pass_loop_count(device_ir: DeviceIR, pass_block_ids: tuple[int, ...]) -> int:
    """The device loops that walk a pass block: passes sharing one
    registered block size count once each."""
    from ..device_ir import ForLoopGraphInfo

    return sum(
        isinstance(info, ForLoopGraphInfo)
        and len(info.block_ids) == 1
        and info.block_ids[0] in pass_block_ids
        for info in device_ir.graphs
    )


def _counted_scan_bounds(
    device_ir: DeviceIR, pass_block_ids: tuple[int, ...], width: int
) -> bool:
    """Whether every loop over a pass block runs over ``[0, end)``, its
    bounds plain integers and ``end <= INT_MAX - width``: the loops the
    counted strict scan lowers (``metal_jit._complete_group_scan``).  Such a
    loop's ``int`` counter also stays within ``INT_MAX`` if it is not
    counted (``steps_fit_int``)."""
    from ..device_ir import ForLoopGraphInfo
    from ..device_ir import control_flow_parent_entries
    from ..device_ir import device_loop_bounds

    parents = {
        child: entry[0]
        for child, entry in control_flow_parent_entries(device_ir.graphs).items()
    }
    for info in device_ir.graphs:
        if not isinstance(info, ForLoopGraphInfo):
            continue
        for block in info.block_ids:
            if block not in pass_block_ids:
                continue
            bounds = device_loop_bounds(info, parents, block)
            if bounds is None:
                return False
            begin, end = bounds
            if (
                not isinstance(begin, int)
                or begin != 0
                or not isinstance(end, int)
                or end > 2**31 - 1 - width
            ):
                return False
    return True


def _pass_reduces(env: CompileEnvironment, pass_block_ids: tuple[int, ...]) -> bool:
    """Whether a reduction runs over a pass block (the kernel's recorded
    reductions)."""
    fact = env.config_spec.reduction_kernel_fact
    return fact is not None and any(
        reduction.block_id in pass_block_ids for reduction in fact.reductions
    )


def _pass_load_itemsize(
    env: CompileEnvironment, pass_block_ids: tuple[int, ...]
) -> int:
    """The largest ``input_load_itemsize`` (each reduction's narrowest feeding
    load) over the pass blocks' reductions, 4 bytes if none is recorded."""
    fact = env.config_spec.reduction_kernel_fact
    sizes = [
        reduction.input_load_itemsize
        for reduction in (fact.reductions if fact is not None else ())
        if reduction.block_id in pass_block_ids and reduction.input_load_itemsize
    ]
    return max(sizes, default=4)


class MetalRowReductionHeuristic(AutotunerHeuristic):
    name = "metal_row_reduction"
    backend = "metal"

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
        return MetalRowReductionHeuristic.row_seed_configs(env, device_ir)

    @staticmethod
    def row_seed_configs(
        env: CompileEnvironment, device_ir: DeviceIR, *, reread: bool = True
    ) -> list[Config]:
        """The row seeds; with ``reread`` false, without the one-row seeds of
        re-read passes."""
        spec = env.config_spec
        if spec.matmul_facts or spec.reduction_loops:
            return []
        plan = sibling_row_loop_blocks(env, device_ir, device_ir.graphs)
        if plan is None:
            return []
        row_block_id, pass_block_ids = plan
        blocks = {item.block_id: item for item in spec.block_sizes}
        if set(blocks) != {row_block_id, *pass_block_ids}:
            return []
        backend = env.backend
        assert isinstance(backend, MetalBackend)
        # The threadgroup is the product of its thread axes, so the reduction
        # axes' reservation divides what the row and pass blocks may use.
        # Reserved at a full threadgroup: each seed then names the num_warps
        # its own launch needs.
        full = Config.from_dict(
            {
                **spec.default_config().config,
                "num_warps": MAX_THREADS_PER_THREADGROUP // SIMD_WIDTH,
            }
        )
        reserved = backend._reserved_reduction_threads(full, device_ir=device_ir)
        budget = MAX_THREADS_PER_THREADGROUP // reserved
        row_fragment = blocks[row_block_id]._fragment(spec)
        floor = _occupancy_floor(blocks[row_block_id].size_hint, row_fragment)
        pass_fragments = [blocks[b]._fragment(spec) for b in pass_block_ids]
        pass_high = min(f.high for f in pass_fragments)
        if _reduces_pass_after_loop(device_ir, pass_block_ids):
            # Codegen combines the block after its loop on the axis its loop
            # used (``exited_block_thread_axis``).  The one shape below is
            # sized for a row whose pass is that block alone: a reduction
            # dimension's threads or threaded passes of distinct block ids
            # change the row's thread budget, and no shape is measured for
            # them, so they get no seed.
            if reserved > 1 or len(pass_block_ids) > 1:
                return []
            shapes = [(floor, min(budget // floor, pass_high), 1)]
        else:
            lanes = _VECTOR_BYTES // _pass_load_itemsize(env, pass_block_ids)
            group = min(_SIMD_GROUPS_PER_THREADGROUP * SIMD_WIDTH, budget)
            shapes = [
                (min(max(floor, group // threads), row_fragment.high), threads, lanes)
                for threads in (g * SIMD_WIDTH for g in _SIMD_GROUPS_PER_ROW)
            ]
            extent = max(blocks[b].size_hint for b in pass_block_ids)
            passes = _pass_loop_count(device_ir, pass_block_ids)
            # Enough rows for one threadgroup each to occupy the GPU.
            one_row_fits = (
                row_fragment.low == 1
                and blocks[row_block_id].size_hint >= _ONE_ROW_MIN_ROWS
            )
            # The widest V-lane tile, which the long-pass seed must outgrow.
            packed_width = max(t * v for _, t, v in shapes)
            if reread and passes > 1 and one_row_fits:
                # Each pass re-reads the row.  Packed rows keep several rows
                # in flight per threadgroup, a working set that overflows the
                # cache on wide rows, so every pass reads memory; with one
                # row per threadgroup the later passes find it in cache
                # (1.8x on 30522-wide bf16 cross-entropy rows on an M4 Pro).
                # First: a bounded search measures only the leading seeds.
                one_row = []
                for threads in _REREAD_THREADS:
                    per_thread = -(-extent // threads)
                    reach = 1 << (per_thread - 1).bit_length()
                    shape = (1, threads, max(lanes, min(reach, _REREAD_MAX_LANES)))
                    width = min(threads * shape[2], pass_high)
                    # A pass loop's counter is a signed int: no wide tile
                    # whose last step would pass INT_MAX.
                    if steps_fit_int(device_ir, dict.fromkeys(pass_block_ids, width)):
                        one_row.append(shape)
                shapes = one_row + shapes
            elif (
                passes == 1
                and one_row_fits
                and budget == MAX_THREADS_PER_THREADGROUP
                and _pass_reduces(env, pass_block_ids)
                and extent >= _LONG_PASS_STEPS * packed_width
            ):
                # A long pass that reduces: one row per threadgroup, first
                # (``_LONG_PASS_STEPS``), where its tile is wider than the
                # V-lane seeds' (a cap on the pass block can clamp it to
                # theirs), with the same INT_MAX guard.
                long_pass = (1, budget, _LONG_PASS_LOADS * lanes)
                width = min(budget * long_pass[2], pass_high)
                if width > packed_width and steps_fit_int(
                    device_ir, dict.fromkeys(pass_block_ids, width)
                ):
                    shapes = [long_pass, *shapes]
        # Where the row fits a thread's registers, the seed of a row on four
        # SIMD groups, where it applies, gives way to one whose later passes
        # read the first pass's loads from them (``_stash_seed``): as many
        # seeds as before, which a quick search measures whole.
        stash = _stash_seed(
            env,
            device_ir,
            row_block_id,
            pass_block_ids,
            budget,
            reserved,
            min(max(floor, _SIMD_GROUPS_PER_THREADGROUP), row_fragment.high),
        )
        seeds = []
        for k, (rows, threads, lanes) in enumerate(shapes):
            width = min(threads * lanes, pass_high)
            # Drop a shape whose clamped width gives a thread fewer than
            # min(V, 2) lanes: it is a narrower layout with idle threads.
            if (
                threads > budget
                or width < threads * min(lanes, 2)
                or not all(f.low <= width <= f.high for f in pass_fragments)
            ):
                continue
            if stash is not None and k == len(shapes) - 1:
                seeds.append(stash)
                continue
            row_threads = 0 if rows * threads <= budget else 1
            # The seed names its threadgroup: num_warps sizes the launch
            # (``backend.threadgroup_budget``).
            launch = (rows if row_threads == 0 else 1) * threads * reserved
            num_warps = -(-launch // SIMD_WIDTH)
            block_sizes = {row_block_id: rows, **dict.fromkeys(pass_block_ids, width)}
            num_threads = {
                row_block_id: row_threads,
                **dict.fromkeys(pass_block_ids, threads),
            }
            seeds.append(
                Config(
                    block_sizes=[block_sizes[i.block_id] for i in spec.block_sizes],
                    num_threads=[num_threads[i.block_id] for i in spec.num_threads],
                    num_warps=num_warps,
                )
            )
        return seeds


def _stash_seed(
    env: CompileEnvironment,
    device_ir: DeviceIR,
    row_block_id: int,
    pass_block_ids: tuple[int, ...],
    budget: int,
    reserved: int,
    rows: int,
) -> Config | None:
    """The seed whose later passes read the first pass's loads from
    registers (``metal_tile_stash``): ``rows`` rows per threadgroup, each on
    one SIMD group, each thread :data:`_STASH_VECTOR_BYTES` of contiguous
    lanes a trip, so a tile covers ``32 * V`` elements and the row ``T``
    trips.  None unless the row fits the stash (``tile_stash.MAX_TRIPS``
    trips, ``MAX_STASH_BYTES`` per thread)."""
    from .search_surface import METAL_TILE_STASH
    from .search_surface import kernel_facts
    from .tile_stash import MAX_STASH_BYTES
    from .tile_stash import MAX_TRIPS
    from .tile_stash import element_bytes

    spec = env.config_spec
    if (
        not kernel_facts(spec).tile_stash
        or reserved > 1
        or _reduces_pass_after_loop(device_ir, pass_block_ids)
    ):
        return None
    blocks = {item.block_id: item for item in spec.block_sizes}
    itemsize = _pass_load_itemsize(env, pass_block_ids)
    lanes = max(1, _STASH_VECTOR_BYTES // itemsize)
    width = SIMD_WIDTH * lanes
    extent = max(blocks[b].size_hint for b in pass_block_ids)
    trips = -(-extent // width)
    # The bytes the stash keeps a lane in, at most: an array per load of a
    # tensor that two pass loops load, each element counted as the stash
    # counts it.
    stored = sum(
        element_bytes(dtype) * loads
        for dtype, loads in _reread_loads(device_ir, pass_block_ids).values()
    )
    row_fragment = blocks[row_block_id]._fragment(spec)
    if (
        not stored
        or trips > MAX_TRIPS
        or trips * lanes * stored > MAX_STASH_BYTES
        or not all(
            blocks[b]._fragment(spec).low <= width <= blocks[b]._fragment(spec).high
            for b in pass_block_ids
        )
        or not steps_fit_int(device_ir, dict.fromkeys(pass_block_ids, width))
        or rows * SIMD_WIDTH > budget
        or not row_fragment.low <= rows <= row_fragment.high
    ):
        return None
    block_sizes = {row_block_id: rows, **dict.fromkeys(pass_block_ids, width)}
    num_threads = {row_block_id: 0, **dict.fromkeys(pass_block_ids, SIMD_WIDTH)}
    seed = Config(
        block_sizes=[block_sizes[i.block_id] for i in spec.block_sizes],
        num_threads=[num_threads[i.block_id] for i in spec.num_threads],
        num_warps=rows,
    )
    seed.config[METAL_TILE_STASH] = True
    return seed


def _reread_loads(
    device_ir: DeviceIR, pass_block_ids: tuple[int, ...]
) -> dict[str, tuple[torch.dtype, int]]:
    """The tensors two or more pass loops load, by name: the dtype their
    loads read, and the most loads of the tensor one pass loop holds (each
    a stash array at most)."""
    # Imported here: device_ir imports the backends while it is initialized.
    from ...language._tracing_ops import _host_tensor
    from ...language.memory_ops import load
    from ..device_ir import ForLoopGraphInfo

    counts: dict[str, dict[int, int]] = {}
    dtypes: dict[str, torch.dtype] = {}
    for info in device_ir.graphs:
        if not isinstance(info, ForLoopGraphInfo) or not any(
            b in pass_block_ids for b in info.block_ids
        ):
            continue
        for node in info.graph.nodes:
            tensor = node.args[0] if node.args else None
            value = node.meta.get("val")
            if (
                node.op == "call_function"
                and node.target is load
                and isinstance(tensor, Node)
                and tensor.target is _host_tensor
                and isinstance(value, torch.Tensor)
            ):
                name = str(tensor.args[0])
                loops = counts.setdefault(name, {})
                loops[info.graph_id] = loops.get(info.graph_id, 0) + 1
                dtypes[name] = value.dtype
    return {
        name: (dtypes[name], max(loops.values()))
        for name, loops in counts.items()
        if len(loops) > 1
    }


def sibling_tile_loops(env: CompileEnvironment, device_ir: DeviceIR) -> bool:
    """``MetalKernelFacts.tile_stash``: whether the row grid walks one extent
    in two or more sibling tile loops (``sibling_row_loop_blocks``), whose
    later loops ``tile_stash`` may read an earlier one's loads in.  Static
    shapes only: the stash sizes its arrays by the loops' literal bounds."""
    if not env.settings.static_shapes:
        return False
    plan = sibling_row_loop_blocks(env, device_ir, device_ir.graphs)
    return plan is not None and _pass_loop_count(device_ir, plan[1]) > 1


class MetalStrictRowScanHeuristic(MetalRowReductionHeuristic):
    """Try full and half groups for wide max/denominator scans.

    The ordinary row seeds give lanes several elements per tile and cannot
    reach the counted strict scan. Offer one element per thread without
    replacing the default. A two-pass scan can peel one ragged tail from
    contiguous rows, including padded row pitches; the MSL pass independently
    proves its masks, exp-sum dataflow and runtime argument disjointness.
    That proof comes with the strict replay of a max that is visible beyond
    its exponents (a logsumexp, or a stored row max). A softmax's max, used
    only in ``exp(x - max)``, moves without a replay and its scans keep
    their loops, so for it these seeds are plain one-element-per-thread
    candidates.
    """

    name = "metal_strict_row_scan"

    @classmethod
    def get_seed_configs(
        cls, env: CompileEnvironment, device_ir: DeviceIR
    ) -> list[Config]:
        from ...language._tracing_ops import _mask_to
        from ..device_ir import ForLoopGraphInfo

        spec = env.config_spec
        if (
            not env.settings.static_shapes
            or env.settings.fast_math
            or spec.matmul_facts
            or spec.reduction_loops
        ):
            return []
        plan = sibling_row_loop_blocks(env, device_ir, device_ir.graphs)
        if plan is None:
            return []
        outer, passes = plan
        blocks = {block.block_id: block for block in spec.block_sizes}
        if (
            len(passes) not in (2, 3)
            or set(blocks) != {outer, *passes}
            or {block.block_id for block in spec.num_threads} != set(blocks)
            or blocks[outer].size_hint < 256
            or blocks[outer]._fragment(spec).low > 1
        ):
            return []

        fragments = {axis: blocks[axis]._fragment(spec) for axis in passes}
        inputs: set[tuple[str, int]] = set()
        for axis, kind in zip(passes[:2], ("max", "sum"), strict=True):
            loops = [
                graph
                for graph in device_ir.graphs
                if isinstance(graph, ForLoopGraphInfo) and graph.block_ids == [axis]
            ]
            if len(loops) != 1:
                return []
            (loop,) = loops
            reductions = [
                (node, op.reduction_type, op.block_index)
                for node in loop.graph.nodes
                if isinstance(op := node.meta.get("lowering"), ReductionLowering)
            ]
            if len(reductions) != 1:
                return []
            ((red, reduction_type, block_id),) = reductions
            if (reduction_type, block_id) != (kind, axis):
                return []
            if kind == "sum":
                # Keep ordinary max/sum pairs out of this seed family. This
                # is a cheap shape of the dataflow, not the codegen proof.
                value = red.args[0]
                if isinstance(value, Node) and value.target is _mask_to:
                    value = value.args[0]
                if not (
                    isinstance(value, Node)
                    and value.target is torch.ops.aten.exp.default
                    and isinstance(shift := value.args[0], Node)
                    and shift.target is torch.ops.aten.sub.Tensor
                ):
                    return []
            accesses = [
                access
                for access in spec.memory_op_facts
                if access.graph_id == loop.graph_id
            ]
            if len(accesses) != 1:
                return []
            (load,) = accesses
            if (
                load.kind != "load"
                or load.tensor_name is None
                or load.dtype is None
                or load.subscript_affine_block_ids != (outer, axis)
                or len(load.subscript_strides) != 2
                or load.subscript_strides[1] != 1
                or load.subscript_strides[0] < blocks[axis].size_hint
                or load.subscript_index_scales != (1, 1)
                or load.gather_numel is not None
                # For shorter streams, keep the existing vector-packed seeds.
                or blocks[axis].size_hint * load.dtype.itemsize < 64 * 1024
            ):
                return []
            inputs.add((load.tensor_name, load.subscript_strides[0]))
        if len(inputs) != 1:
            return []
        ((_, pitch),) = inputs

        def scan_fits(axis: int, width: int) -> bool:
            extent = blocks[axis].size_hint
            if (
                width > extent
                or not fragments[axis].low <= width <= fragments[axis].high
            ):
                return False
            if extent % width == 0:
                # The complete-scan MSL matcher still requires a packed row.
                return pitch == extent
            # Only the two matched scans know how to peel their tails. A
            # third pass still requires the prior complete-tile layout.
            return len(passes) == 2 and pitch >= extent

        stages = [(outer, axis) for axis in passes]
        return [
            seed
            for width in (MAX_THREADS_PER_THREADGROUP, MAX_THREADS_PER_THREADGROUP // 2)
            if all(scan_fits(axis, width) for axis in passes)
            and (
                seed := full_thread_tile_config(
                    spec, {outer: 1, **dict.fromkeys(passes, width)}, stages
                )
            )
            is not None
        ]


class MetalRereadRowHeuristic(MetalRowReductionHeuristic):
    """Make the widest one-row seed of re-read row passes the default
    where the passes only reduce and walk the row with unit stride.

    The default packs rows into a threadgroup, so each pass of a wide row
    reads memory again; one row per threadgroup finds the row in cache for
    its later passes (``row_seed_configs``).  The widest threadgroup covers
    the row in the fewest steps (1.2x the half group on 262144-wide bf16
    rows on an M4 Pro).  A pass that stores streams its output, and keeps
    the default ``MetalStreamingReductionHeuristic`` gives it.  A pass whose
    address walks its row with a stride (a transposed input, or a flattened
    address with a stride on the pass block) gets no default here either:
    these threads would read its lanes a row apart, which the column default
    (``MetalStridedReductionHeuristic``) avoids.  An address that does not
    read as strides (a gather, a modulo) is not judged.
    """

    name = "metal_reread_row"
    promote_seed_to_default = True

    @classmethod
    def get_seed_configs(
        cls, env: CompileEnvironment, device_ir: DeviceIR
    ) -> list[Config]:
        from ..device_ir import ForLoopGraphInfo

        plan = sibling_row_loop_blocks(env, device_ir, device_ir.graphs)
        if plan is None:
            return []
        passes = {
            graph.graph_id
            for graph in device_ir.graphs
            if isinstance(graph, ForLoopGraphInfo)
        }
        for access in env.config_spec.memory_op_facts:
            if access.kind == "store" and access.graph_id in passes:
                return []
            for block_id, stride, scale in zip(
                access.subscript_affine_block_ids,
                access.subscript_strides,
                access.subscript_index_scales,
                strict=True,
            ):
                if block_id in plan[1] and stride * scale not in (0, 1):
                    return []
        # A flattened address (``x[r + 2048 * c]``) has no subscript per
        # block: read its strides as the column default's check does
        # (``_access_strides``), each access alone, so an address that does
        # not read (a gather, a modulo) leaves the others checked.
        if any(
            strides.get(block_id, 0) not in (0, 1)
            for _numel, strides in _access_strides(env, device_ir, skip_unread=True)
            or ()
            for block_id in plan[1]
        ):
            return []
        packed = cls.row_seed_configs(env, device_ir, reread=False)
        reread = [
            seed for seed in cls.row_seed_configs(env, device_ir) if seed not in packed
        ]
        return sorted(reread, key=lambda seed: -seed.num_warps)[:1]


class MetalCountedRowScanHeuristic(MetalStrictRowScanHeuristic):
    """Make the full-group strict scan the default of a max and exp-sum row
    scan with no other pass whose loops the counted strict scan can lower
    (``_counted_scan_bounds``), or the half group where only its bounds fit.

    The counted strict scan then lowers both passes where the MSL matcher
    proves the rest; a third pass keeps the tile layout, and there the
    re-read seed is the faster default.
    """

    name = "metal_counted_row_scan"
    promote_seed_to_default = True

    @classmethod
    def get_seed_configs(
        cls, env: CompileEnvironment, device_ir: DeviceIR
    ) -> list[Config]:
        plan = sibling_row_loop_blocks(env, device_ir, device_ir.graphs)
        if plan is None or len(plan[1]) != 2:
            return []
        return [
            seed
            for seed in super().get_seed_configs(env, device_ir)
            if _counted_scan_bounds(device_ir, plan[1], max(seed.block_sizes))
        ][:1]


class MetalStreamingReductionHeuristic(MetalRowReductionHeuristic):
    """Use a group per outer element for very long contiguous streaming passes.

    Serializing an entire inner extent in one thread gives adjacent lanes the
    stride of the outer dimension. When there is enough outer work, the
    no-search schedule is one row per threadgroup of 1024 threads, each
    taking 4 consecutive lanes of a 4096-element pass block
    (``_stream_config``); where that layout does not fit, it is the row
    seed's 128 threads of 8 lanes over 1024-element pass blocks.  Both are
    sized for 2-byte elements, so only rows whose passes load nothing but
    2-byte elements qualify, and only where the passes' ``int`` counters
    cannot step past ``INT_MAX`` (``steps_fit_int``).
    """

    name = "metal_streaming_reduction"
    promote_seed_to_default = True

    @classmethod
    def get_seed_configs(
        cls, env: CompileEnvironment, device_ir: DeviceIR
    ) -> list[Config]:
        if not env.settings.static_shapes:
            return []
        plan = sibling_row_loop_blocks(env, device_ir, device_ir.graphs)
        if plan is None:
            return []
        outer, passes = plan
        spec = env.config_spec
        blocks = {b.block_id: b.size_hint for b in spec.block_sizes}
        # Require at least 128 iterations of the 1024-element streaming tile and
        # 256 independent groups; outside this region retain normal search.
        if blocks.get(outer, 0) < 256 or any(
            blocks.get(p, 0) < 128 * 1024 for p in passes
        ):
            return []
        # Both layouts are sized for 2-byte elements: every load the passes
        # index must be one.
        loads = [
            m
            for m in spec.memory_op_facts
            if m.kind == "load"
            and {*m.subscript_block_ids, *m.subscript_affine_block_ids} & set(passes)
        ]
        if (
            not loads
            or any(m.dtype is None or m.dtype.itemsize != 2 for m in loads)
            or not steps_fit_int(device_ir, dict.fromkeys(passes, 1024))
        ):
            return []
        stores = [m for m in spec.memory_op_facts if m.kind == "store"]
        if len(stores) != 1 or stores[0].subscript_block_ids not in {
            (outer, p) for p in passes
        }:
            return []
        for m in spec.memory_op_facts:
            if m.row_gather is not None or m.gather_numel is not None:
                return []
            for bid, stride, scale in zip(
                m.subscript_affine_block_ids,
                m.subscript_strides,
                m.subscript_index_scales,
                strict=True,
            ):
                if bid in passes and stride * scale not in (0, 1):
                    return []
        if (stream := cls._stream_config(env, device_ir, outer, passes)) is not None:
            return [stream]
        # Reuse the established row candidate, not a parallel second tiler:
        # its 1024-element pass blocks of 128 threads, never a one-row re-read
        # seed whose tile a pass's fragment clamped to the same width.
        return [
            config
            for config in MetalRowReductionHeuristic.row_seed_configs(
                env, device_ir, reread=False
            )
            if config.block_sizes
            == [1 if b.block_id == outer else 1024 for b in spec.block_sizes]
            and config.num_threads
            == [0 if b.block_id == outer else 128 for b in spec.num_threads]
        ]

    @staticmethod
    def _stream_config(
        env: CompileEnvironment,
        device_ir: DeviceIR,
        outer: int,
        passes: tuple[int, ...],
    ) -> Config | None:
        """One row per threadgroup of 1024 threads of 4 lanes over 4096-element
        pass blocks, where it fits: the passes reduce 2-byte loads
        (``_pass_load_itemsize``); as for the row seeds, the kernel's blocks
        are the row and its passes, with no matmul or rolled reduction; no pass
        is reduced after its loop, which needs one element per thread
        (``MetalBlockReductionStrategy._needs_loop_carried_accumulator``); no
        reduction axis reserves threads of its own; the passes' counters stay
        in ``int`` at that width; and the pass blocks admit the width and the
        row block one row."""
        spec = env.config_spec
        items = {b.block_id: b for b in spec.block_sizes}
        width = _STREAM_THREADS * _STREAM_LANES
        if (
            _pass_load_itemsize(env, passes) != 2
            or spec.matmul_facts
            or spec.reduction_loops
            or set(items) != {outer, *passes}
            or _reduces_pass_after_loop(device_ir, passes)
            or not steps_fit_int(device_ir, dict.fromkeys(passes, width))
        ):
            return None
        backend = env.backend
        assert isinstance(backend, MetalBackend)
        full = Config.from_dict(
            {
                **spec.default_config().config,
                "num_warps": MAX_THREADS_PER_THREADGROUP // SIMD_WIDTH,
            }
        )
        if backend._reserved_reduction_threads(full, device_ir=device_ir) != 1:
            return None
        if items[outer]._fragment(spec).low > 1 or not all(
            (f := items[p]._fragment(spec)).low <= width <= f.high for p in passes
        ):
            return None
        return Config(
            block_sizes=[1 if b.block_id == outer else width for b in spec.block_sizes],
            num_threads=[
                0 if b.block_id == outer else _STREAM_THREADS for b in spec.num_threads
            ],
            num_warps=_STREAM_THREADS // SIMD_WIDTH,
        )
