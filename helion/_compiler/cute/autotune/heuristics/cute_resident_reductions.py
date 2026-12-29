"""Search resident feature carries inside serial row loops."""

from __future__ import annotations

from copy import deepcopy
import dataclasses
import itertools
import logging
import math
from typing import TYPE_CHECKING
from typing import cast

import sympy
import torch

from .....language import _tracing_ops
from .....language.inline_asm_ops import inline_asm_elementwise
from .....language.memory_ops import load as language_load
from .....language.memory_ops import store as language_store
from .....runtime.config import Config
from ....autotuner_heuristics.registry import AutotunerHeuristic
from ....fx_side_effects import is_impure_node
from ....variable_origin import TensorSizeOrigin
from ... import target_facts
from ...flat_gather_lane import base_aligned_for_seed
from ...loop_nesting import tile_loop_paths
from ...resident_windows import _SECTOR_BYTES
from ...thread_budget import MAX_REGISTERS_PER_THREAD
from ...thread_budget import MAX_THREADS_PER_BLOCK
from ...thread_budget import REGISTERS_PER_SM
from ..search_surface import host_sum_choices
from .cute import CuteStridedReductionHeuristic
from .cute import _device_num_sm
from .cute import _seq_config_list
from .cute_nest_storage import block_dims
from .cute_nest_storage import host_tensor_accesses
from .cute_nest_storage import inputs
from .cute_nest_storage import proven_apart
from .cute_nest_storage import row_dims
from .cute_nest_storage import stores_where_loaded
from .cute_nest_storage import tensors_lie_as_traced

if TYPE_CHECKING:
    from collections.abc import Sequence

    from .....autotuner.config_spec import ConfigSpec
    from ....autotuner_heuristics.registry import CompilerHeuristicSpecializationFact
    from ....compile_environment import CompileEnvironment
    from ....device_ir import DeviceIR

log = logging.getLogger(__name__)


@dataclasses.dataclass(frozen=True)
class _ResidentPlan:
    coarse_block: int
    row_block: int
    reduction_block: int
    features: int


# (coarse rows per CTA, threads over the features, features per thread,
# resident row group, schedule): the typed lattice the seeds are drawn from.
_SEED_LATTICE: tuple[tuple[int, int, int, int, str], ...] = (
    (32, 256, 8, 2, "pipelined"),
    (32, 256, 8, 1, "resident"),
    (32, 128, 4, 1, "pipelined"),
    (16, 512, 8, 2, "pipelined"),
    (32, 512, 8, 4, "pipelined"),
)
# Feature vectors a seed may carry per thread: 16 bytes of fp32 or more.
_SEED_VECTORS = (4, 8)


def _seed_vector(features: int, threads: int, vector: int) -> int | None:
    """The feature vector per thread for ``threads`` lanes: the lattice value
    when it tiles the features exactly, else the exact quotient when it is a
    seed width (1024 features over 256 threads: 4, not the lattice's 8)."""
    if features % (threads * vector) == 0:
        return vector
    if features % threads == 0 and features // threads in _SEED_VECTORS:
        return features // threads
    return None


def _vector_row_entries(features: int) -> list[tuple[int, int, int, int, str]]:
    """One 8-wide feature vector per thread over two- and four-row groups,
    for features no 8-wide lattice entry tiles.

    The lattice gives 2048 and 4096 features a 16-byte bf16 load per thread
    (256 or 512 threads of 8); below that it offers at most 128 threads of 4
    (512 and 1024 features; nothing for 256). These entries give 256, 512
    and 1024 features 32, 64 and 128 threads of 8, whatever the row loop's
    form.
    512 bf16 features (better-benchmark's mix-order RMSNorm backward) ran
    15-50% faster as 64 threads of 8 with four-row groups than as 128
    threads of 4, matching Triton's kernel.
    """
    if any(
        vector == 8 and features % (threads * vector) == 0
        for _coarse, threads, vector, _rows, _schedule in _SEED_LATTICE
    ):
        return []
    threads = features // 8
    if features % 8 or threads % 32 or not 32 <= threads <= MAX_THREADS_PER_BLOCK:
        return []
    return [(32, threads, 8, rows, "pipelined") for rows in (4, 2)]


# The thread counts a row whose length is no power of two is seeded near
# (``_tiled_entries``), in the order they are seeded.
_TILED_THREADS = (256, 512)
# Shared memory a staged row group leaves to the sums' scratch and the
# allocations' alignment (``_staged_rows``).
_STAGE_SLACK_BYTES = 2048


def _tiled_threads(features: int) -> list[int]:
    """The whole-warp thread counts that tile ``features``, two or more to a
    thread, nearest to each of ``_TILED_THREADS``, the smaller of two equally
    near.  (One feature a thread is no loop of lanes that a schedule takes.)"""
    counts = [
        threads
        for threads in range(32, min(features - 1, MAX_THREADS_PER_BLOCK) + 1, 32)
        if features % threads == 0
    ]
    nearest: list[int] = []
    for target in _TILED_THREADS:
        if not counts:
            break
        threads = min(counts, key=lambda count: (abs(count - target), count))
        if threads not in nearest:
            nearest.append(threads)
    return nearest


def _tiled_entries(
    features: int, staged_rows: int | None
) -> list[tuple[int, int, int, int, str]]:
    """Whole-warp thread counts that tile a row whose length is no power of
    two (``_tiled_threads``), each thread's features in the widest of 4-, 2-
    and 1-wide vectors that tiles them.

    The lattice's thread counts are powers of two, which give such a row an
    awkward share per thread or none (7680 features: 60 over 128 threads,
    nothing over 256 or 512 eight-wide), and so are the search's, so no
    neighbor of a lattice seed reaches the counts in between.  A thread's
    registers hold its features' carries and row values: at 256 threads each
    has the 255 registers a thread can have and the block the whole register
    file.  128 threads of 9216 features (72 each) and 672 of 10752 (97
    registers a thread) spill them, and took 2.4 and 1.6 times as long.  The
    second count halves a thread's features, which ran the widest rows
    faster (15872 fp32 features: 10%).

    ``staged_rows`` is the estimate of the rows of features the shared
    memory stages (``_staged_rows``; ``None``: unknown).  A staged group
    keeps the rows that run and those fetched ahead, so half of it is the
    largest group: the first count leads with the largest of four and two
    rows that fit (four-row groups ran 2560 features 28% faster than single
    rows, two-row groups 6144 features 7%), and no count is seeded staged
    when not even two rows fit (15872 fp32 features).  Each count is seeded
    unstaged as well, which is the schedule that ran fastest once the
    features outgrow the registers (12800 and 14336 fp32 features).
    """
    if features & (features - 1) == 0:
        return []
    group = None if staged_rows is None else staged_rows // 2
    entries = []
    for index, threads in enumerate(_tiled_threads(features)):
        vector = next(
            width for width in (4, 2, 1) if (features // threads) % width == 0
        )
        rows = next((rows for rows in (4, 2) if group is not None and rows <= group), 0)
        if index == 0 and rows:
            entries.append((32, threads, vector, rows, "pipelined"))
        if group is None or group >= 1:
            entries.append((32, threads, vector, 1, "pipelined"))
        entries.append((32, threads, vector, 1, "resident"))
    return entries


def _any_length_entries(
    features: int, itemsize: int
) -> list[tuple[int, int, int, int, str]]:
    """Staged entries for a row of any length: groups of four rows, the most that a group
    can have, of two and of one, whose threads have a line of the group each, or a sector.
    The threads are the power of two nearest to that many, from one warp up.  A group of
    one row is seeded unstaged as well: a stage can leave the shared memory of an SM room
    for fewer CTAs.  The first entry came nearest to the fastest seed over 160 loops and
    normalization backwards: where no other entry stands before it, a search tries it with
    every form of the host's sum over the blocks (``add_host_sum_seeds``).

    They load the row value by value, a warp 32 neighbours at once, and only the last
    values are guarded.  164 bf16 features on 32 threads::

        for lane in range(5):
            load = (resident_shared.iterator + ... + thread + lane * 32).load()
        for lane in range(5, 6):
            if thread + lane * 32 < 164:
                ...

    In packets of 8 the row is no whole number of them, and each value has a guard::

        for lane in range(8):
            if thread * 8 + lane < 164:
                load = (resident_shared.iterator + ... + thread * 8 + lane).load()
    """
    if features <= 32:
        # One thread a value and the others along the rows are faster, which no seed has for
        # every length.  A search that starts from a staged seed stays near it: at worst, 8
        # splits of 100 rows of 20 fp32 values ended at 14.0 us with these seeds, at 4.4 us
        # without.
        return []
    # (fewer than the features: one lane a thread is no loop of lanes)
    most = 1 << (min(features - 1, MAX_THREADS_PER_BLOCK).bit_length() - 1)

    def entry(share: int, rows: int, schedule: str) -> tuple[int, int, int, int, str]:
        nearest = 1 << round(math.log2(max(1, features * itemsize * rows / share)))
        return (32, min(max(32, nearest), most), 1, rows, schedule)

    line = CuteStridedReductionHeuristic.STREAM_LINE_BYTES
    return [
        *(
            entry(share, rows, "pipelined")
            for share in (line, _SECTOR_BYTES)
            for rows in (4, 2, 1)
        ),
        *(entry(share, 1, "resident") for share in (_SECTOR_BYTES, line)),
    ]


def _staged_rows(
    env: CompileEnvironment, device_ir: DeviceIR, features: int
) -> int | None:
    """An estimate of the rows of ``features`` the target's shared memory
    stages: a row is its features in every tensor the kernel loads whose
    last dim is ``features``.  The shared memory is what a block of the
    device opts in to and, below sm_90, no more than the static allocations
    libNVVM compiles there (``target_facts.static_smem_limit``), which the
    lowering holds a stage to.  ``None`` when the target or the kernel's
    loads are unknown.

    It shapes the seeds only (``_tiled_entries``, and the row groups that
    ``_seed_configs`` plants).  The lowering charges the stage of each config
    exactly and loads the rows that do not fit from global memory. A saved
    pipeline can also run without a stage when the wrapper places its rows
    at a runtime offset (``resident_reductions._plan``).
    """
    capacity = target_facts.per_cta_smem_capacity_bytes(env.device)
    limit = target_facts.static_smem_limit(env.config_spec.target_device_capability)
    if limit is not None:
        capacity = min(capacity, limit)
    tensors = _row_tensors(device_ir, features)
    host = device_ir.host_function
    if capacity <= 0 or not tensors or host is None:
        return None
    # An async copy moves 4 bytes or more: a row of an odd number of 16-bit values, or one
    # that is not known to start on 4 bytes, is loaded in its sweep, and nothing is staged
    # where all rows are.
    with host:
        row = sum(
            size
            for tensor in tensors
            if (size := features * tensor.dtype.itemsize) % 4 == 0
            and _starts_on_4_bytes(env, tensor)
        )
    return max(0, capacity - _STAGE_SLACK_BYTES) // row if row else 0


def _starts_on_4_bytes(env: CompileEnvironment, tensor: torch.Tensor) -> bool:
    """Whether the resident lowering knows that a tensor of the kernel starts on a
    multiple of 4 bytes (``proven_resident_tensor_alignments``).  Of a view of an argument
    it knows nothing."""
    if not env.tensor_storage_is_compiler_allocated(tensor):
        return env.tensor_input_source(tensor) is not None and base_aligned_for_seed(
            env, tensor, 4
        )
    # A fresh storage base does not fix where the wrapper puts a view of it.
    if not env.tensor_placement_is_known(tensor) or not env.traced_strides_hold(tensor):
        return False
    offset = tensor.storage_offset()
    return _is_static(offset) and int(offset) * tensor.dtype.itemsize % 4 == 0


def _row_tensors(device_ir: DeviceIR, features: int) -> list[torch.Tensor] | None:
    """The tensors the kernel loads rows of ``features`` from, which are
    taken to be those it loads whose last dim is ``features``; ``None`` when
    its loads are unknown."""
    accesses = host_tensor_accesses(device_ir)
    if accesses is None:
        return None
    return [
        tensor
        for name, tensor in accesses.tensors.items()
        if name in accesses.loaded
        and tensor.ndim >= 2
        and _ends_in_rows(tensor, features)
    ]


def _ends_in_rows(tensor: torch.Tensor, features: int) -> bool:
    """Whether the last dim of a tensor has ``features`` elements.  A size that a dynamic
    kernel specializes is a SymInt of that number."""
    return tensor.ndim >= 1 and sympy.sympify(tensor.shape[-1]) == features


def _is_unknown_call(node: torch.fx.Node) -> bool:
    """Whether a node of a device graph is a call that the resident lowering cannot look
    into: an atomic update, inline asm (a random draw is some), an ``hl.device_print``."""
    return node.target is inline_asm_elementwise or (
        node.op == "call_function"
        and node.target is not language_store
        and is_impure_node(node)
        # (a loop, and the merge of what it carries)
        and getattr(node.target, "__module__", "") != _tracing_ops.__name__
    )


def _is_fp32(value: object) -> bool:
    """Whether a value of a device graph is a tensor of fp32."""
    fake = value.meta.get("val") if isinstance(value, torch.fx.Node) else None
    return isinstance(fake, torch.Tensor) and fake.dtype == torch.float32


def _row_itemsize(device_ir: DeviceIR, features: int) -> int:
    """The bytes of a value in the widest rows the kernel loads, 0 when they are
    unknown."""
    tensors = _row_tensors(device_ir, features) or ()
    return max((tensor.dtype.itemsize for tensor in tensors), default=0)


def _packet_vector(device_ir: DeviceIR, features: int) -> int | None:
    """The features in 16 bytes of the widest rows the kernel loads, one async copy or
    vector load: 4 of a 32-bit row, 8 of a 16-bit one, which is also the widest vector
    that the schedule takes.  ``None`` when the rows are unknown."""
    itemsize = _row_itemsize(device_ir, features)
    return min(8, 16 // itemsize) if itemsize else None


# The registers a thread of a resident row uses beside its features' values
# (indices, pointers, the row's scalars), as the rendered kernels show them.
_THREAD_REGISTER_OVERHEAD = 20


def _feature_values(device_ir: DeviceIR, features: int) -> int | None:
    """An estimate of the values a thread keeps in registers for each of its
    features while the row's values stay in registers
    (``cute_reduction_reloads`` other than ``"gmem"``): one for every tensor
    of ``features`` the kernel loads, whose values the row's second pass
    reads, and one for every such tensor it stores but the rows' own output,
    an accumulator.  ``None`` when its loads and stores are unknown.

    layer_norm_bwd holds five (two accumulators, the weight and two values
    of the row), rms_norm_bwd three, of an estimated four.  The estimate
    places seeds only (``_spills``): the lowering takes any config.
    """
    accesses = host_tensor_accesses(device_ir)
    if accesses is None:
        return None

    def wide(name: str) -> bool:
        return _ends_in_rows(accesses.tensors[name], features)

    loaded = sum(wide(name) for name in accesses.loaded)
    stored = sum(wide(name) for name in {name for _, name, _ in accesses.stores})
    return loaded + max(0, stored - 1) if loaded else None


def _spills(features: int, threads: int, values: int) -> bool:
    """Whether ``values`` registers for each feature of a thread exceed what
    one of ``threads`` threads has: its share of the SM's register file, at
    most the 255 a thread addresses.  The rest goes to the thread's local
    memory, and the row's passes run several times slower (rms_norm_bwd,
    32768 fp32 features over 256 threads in coarse tiles of 32 rows: 2267 us
    against 365 us reloading them)."""
    return (features // threads) * values + _THREAD_REGISTER_OVERHEAD > min(
        MAX_REGISTERS_PER_THREAD, REGISTERS_PER_SM // threads
    )


def _widest_threads(features: int, vector: int) -> int | None:
    """The most whole warps that tile ``features`` in ``vector``-wide
    vectors, ``None`` when no count does."""
    return max(
        (
            threads
            for threads in range(32, min(features, MAX_THREADS_PER_BLOCK) + 1, 32)
            if features % (threads * vector) == 0
        ),
        default=None,
    )


def _occupancy_coarse(rows: int, coarse: int, num_sm: int | None) -> int | None:
    """The power-of-two coarse tile that gives about one CTA per SM, when the
    lattice's ``coarse`` would leave SMs idle.

    The lattice tiles 16 or 32 rows per CTA: on 256 rows that is 8 CTAs for
    148 SMs, and the search has to halve the coarse tile several times from
    any seed to reach the occupancy-filling geometry (4 rows per CTA won the
    layer_norm / rms_norm backward kernels at that size). ``None`` when the
    lattice already fills the ``num_sm`` SMs, or when their number or the row
    count is unknown.
    """
    if rows <= 0 or not num_sm or -(-rows // coarse) >= num_sm:
        return None
    per_cta = max(1, -(-rows // num_sm))
    occupancy = 1 << (per_cta - 1).bit_length()
    return occupancy if occupancy < coarse else None


def _with_host_sums(spec: ConfigSpec, values: dict[str, object]) -> list[Config]:
    """The seed ``values`` under each choice the kernel has for its host
    sums (``cute_host_paired_sum``), or as it is where it has none: which
    tail is fastest depends on the kernel the seed renders."""
    choices = host_sum_choices(spec)
    if not choices:
        return [Config.from_dict(values)]
    return [
        Config.from_dict(deepcopy(values) | {"cute_host_paired_sum": choice})
        for choice in choices
    ]


def _plan_blocks(spec: ConfigSpec, plan: _ResidentPlan) -> bool:
    """Whether the searched block sizes are exactly the plan's coarse and row
    blocks, one block ID each."""
    return all(
        len(item.block_ids) == 1
        and item.block_id in (plan.coarse_block, plan.row_block)
        for item in spec.block_sizes
    )


def _rows_subdivide_coarse(spec: ConfigSpec, plan: _ResidentPlan) -> bool:
    """Whether the row loop tiles the coarse tile's own rows
    (``hl.tile(coarse.begin, coarse.end)``, as in the normalization backward
    examples) rather than a dim of its own (``x[tile_s, tile_r, :]`` beside
    ``for tile_r in hl.tile(rows)``)."""
    row = spec.block_sizes.block_id_lookup(plan.row_block)
    return row.bounded_by_block_id == plan.coarse_block


def _coarse_tile(spec: ConfigSpec, plan: _ResidentPlan, coarse: int) -> int:
    """The coarse tile a seed can schedule: ``coarse`` when the row loop
    subdivides the coarse tile (``_rows_subdivide_coarse``), else 1.

    A kernel sets a least coarse tile where something else has a row for each
    of its tiles, as a workspace of partial sums::

        split = hl.register_block_size(128, 128)
        for tile_s in hl.tile(x.size(0), block_size=split):
            for tile_r in hl.tile(tile_s.begin, tile_s.end):

    A seed takes the size nearest to ``coarse`` that such a kernel allows, if
    that has the four rows that a seed can stage at once.  If not, it asks for
    ``coarse``, which the kernel allows or not.

    A row loop over a dim of its own runs every row of each coarse index, so
    a coarse tile wider than one index wraps the row loop in a lane loop over
    the coarse dim, which the resident lowering does not schedule (it
    refuses the config). Each CTA then takes one coarse index and all of its
    rows.
    """
    if not _rows_subdivide_coarse(spec, plan):
        return 1
    block = spec.block_sizes.block_id_lookup(plan.coarse_block)
    if block.min_size == 1:
        return coarse
    # Fewer rows than the least tile lower max_size alone.
    nearest = min(max(coarse, block.min_size), block.max_size)
    return nearest if nearest >= 4 else coarse


def _cta_rows(env: CompileEnvironment, plan: _ResidentPlan, coarse: int) -> int | None:
    """The rows one CTA's row loop runs at a coarse tile of ``coarse``: the
    tile's own when the row loop subdivides it, else every row of the CTA's
    one coarse index (``_coarse_tile``); ``None`` when that count is unknown."""
    if _rows_subdivide_coarse(env.config_spec, plan):
        return coarse
    rows = env.block_sizes[plan.row_block].size
    return env.size_hint(rows) if isinstance(rows, (int, torch.SymInt)) else None


def _runs_one_row(env: CompileEnvironment, plan: _ResidentPlan) -> bool:
    """Whether no CTA runs a second row, one to fetch ahead: a row loop over a dim of one
    element, or one row in all where the loop subdivides the coarse tile."""
    split = not _rows_subdivide_coarse(env.config_spec, plan)
    rows = env.block_sizes[plan.row_block if split else plan.coarse_block].size
    return isinstance(rows, (int, torch.SymInt)) and env.size_hint(rows) == 1


def _row_count_is_known(
    env: CompileEnvironment, device_ir: DeviceIR, plan: _ResidentPlan
) -> bool:
    """Whether the code holds a bound of the rows that a CTA's row loop runs, in Int32
    (``resident_reductions._row_count_bound``).

    Under ``static_shapes=False`` a loop over a dim of its own has none,
    ``range(0, x.shape[1])``.  The loop over a tile has one where the tiles divide a dim of
    a tensor, and none where they divide a number computed from one, whose edges are Int64
    (``GenerateAST.tile_end_expr``): the rows of ``x.view(-1, 62)``.
    """
    split = not _rows_subdivide_coarse(env.config_spec, plan)
    size = env.block_sizes[plan.row_block if split else plan.coarse_block].size
    if _is_static(size):
        return True
    host = device_ir.host_function
    if split or host is None or not isinstance(size, torch.SymInt):
        return False
    origin = host.expr_to_origin.get(size._sympy_())
    return origin is not None and isinstance(origin.origin, TensorSizeOrigin)


def _is_static(value: object) -> bool:
    """Whether a size, a stride or an offset is one number for every call and config."""
    return isinstance(value, int) or (
        isinstance(value, torch.SymInt) and isinstance(value._sympy_(), sympy.Integer)
    )


def _block_symbol(env: CompileEnvironment, block: int) -> sympy.Expr:
    """The size that a value's dim along ``block`` has."""
    size = env.block_sizes[block].var
    return cast(
        "sympy.Expr",
        size._sympy_() if isinstance(size, torch.SymInt) else sympy.Integer(size),
    )


def _row_loop_loads(
    env: CompileEnvironment, device_ir: DeviceIR, plan: _ResidentPlan
) -> tuple[bool, bool]:
    """Whether the row loop loads a value of the row's own (a mean, a scale)
    that the lowering places: one without the feature dim, at an index that
    follows the row and that no load gives. And whether it loads
    something for each row alike (a weight): at an index that does not follow
    the row."""
    from ....device_ir import ForLoopGraphInfo

    features = _block_symbol(env, plan.reduction_block)
    row = _block_symbol(env, plan.row_block)

    def follows_row(value: object) -> bool:
        if isinstance(value, torch.SymInt):
            return value._sympy_() == row
        return block_dims(value, row, None) > 0

    own = repeated = False
    for info in device_ir.graphs:
        if not isinstance(info, ForLoopGraphInfo) or plan.row_block not in (
            info.block_ids
        ):
            continue
        for node in info.graph.nodes:
            value = node.meta.get("val")
            if (
                node.target is not language_load
                or not isinstance(tensor := node.args[0], torch.fx.Node)
                or tensor.target is not _tracing_ops._host_tensor
                or not isinstance(value, torch.Tensor)
            ):
                continue
            index = inputs(node) - {node}
            if any(entry.target is language_load for entry in index):
                continue
            if not any(follows_row(entry.meta.get("val")) for entry in index):
                repeated = True
            elif not block_dims(value, features, plan.features):
                own = True
    return own, repeated


class CuteResidentReductionHeuristic(AutotunerHeuristic):
    """A structural superset; the AST matcher proves effects and carries."""

    name = "cute_resident_reduction"
    backend = "cute"
    priority = 32
    CACHE_SPECIALIZATION_FACTS = frozenset({"device_num_sm", "input_tensor_metadata"})

    @staticmethod
    def _plan(env: CompileEnvironment, device_ir: DeviceIR) -> _ResidentPlan | None:
        from ....device_ir import ForLoopGraphInfo
        from ....device_ir import RootGraphInfo

        spec = env.config_spec
        paths = tile_loop_paths(device_ir, device_ir.graphs)
        if (
            spec.matmul_facts
            or len(paths) != 1
            or len(paths[0]) != 2
            or any(len(level) != 1 for level in paths[0])
            or len(spec.block_sizes) != 2
            or any(
                not isinstance(info, (RootGraphInfo, ForLoopGraphInfo))
                for info in device_ir.graphs
            )
        ):
            return None
        coarse, row = (level[0] for level in paths[0])
        reductions = [block for block in env.block_sizes if block.reduction]
        if len(reductions) != 1:
            return None
        (reduction,) = reductions
        if (
            reduction.block_id in spec.cute_indexed_reduction_block_ids
            or not isinstance(reduction.numel, (int, sympy.Integer))
        ):
            return None
        features = int(reduction.numel)
        if features <= 0:
            return None
        for info in device_ir.graphs:
            for node in info.graph.nodes:
                if node.target not in (
                    torch.ops.aten.sum.dim_IntList,
                    torch.ops.aten.mean.dim,
                ):
                    continue
                argument = node.args[0]
                output = node.meta.get("val")
                if (
                    argument is None
                    and node.target == torch.ops.aten.mean.dim
                    and isinstance(output, torch.Tensor)
                    and output.dtype == torch.float32
                    and node.args[1] == [-1]
                ):
                    # Lowering splits mean into a sum and division, erasing
                    # this argument. The static full-width reduction block
                    # establishes a searchable shape; the AST pass still
                    # requires explicit FP32 sum inputs and carries.
                    return _ResidentPlan(coarse, row, reduction.block_id, features)
                if not isinstance(argument, torch.fx.Node):
                    continue
                value = argument.meta.get("val")
                if not (
                    isinstance(value, torch.Tensor)
                    and value.ndim >= 1
                    and value.dtype == torch.float32
                    and (
                        value.shape[-1] == features
                        if isinstance(value.shape[-1], int)
                        # A row length that is no power of two is typed by
                        # the reduction dim's symbol instead of an integer.
                        else features & (features - 1) != 0
                        and value.shape[-1]._sympy_() == reduction.symbol()
                    )
                    and isinstance(output, torch.Tensor)
                    and output.dtype == torch.float32
                ):
                    continue
                dimensions = node.args[1]
                if isinstance(dimensions, (list, tuple)) and tuple(dimensions) in (
                    (-1,),
                    (value.ndim - 1,),
                ):
                    return _ResidentPlan(coarse, row, reduction.block_id, features)
        return None

    @classmethod
    def register_facts(
        cls, env: CompileEnvironment, device_ir: DeviceIR
    ) -> frozenset[CompilerHeuristicSpecializationFact]:
        plan = cls._plan(env, device_ir)
        if plan is None:
            return frozenset()
        spec = env.config_spec
        spec.cute_resident_reduction_blocks.add(plan.reduction_block)
        own, repeated = _row_loop_loads(env, device_ir, plan)
        spec.cute_resident_row_values |= own
        spec.cute_resident_repeated_loads |= repeated
        if _plan_blocks(spec, plan) and not _rows_subdivide_coarse(spec, plan):
            # One coarse index per CTA is the only coarse tile the resident
            # lowering schedules in this form (``_coarse_tile``), below the
            # occupancy floor a large grid gets
            # (``ConfigSpec.raise_grid_block_minimums``, which never exceeds
            # the default block size, so the default stays put).  Search it
            # when a resident family seeds that tile; other surfaces' floors
            # stay.  The seeds follow the plan's structural match: the
            # lowering proves each config, and a kernel it refuses searches
            # the tiles below the floor too.
            coarse = spec.block_sizes.block_id_lookup(plan.coarse_block)
            if (
                coarse.occupancy_floor is not None
                and coarse.autotuner_min == coarse.occupancy_floor[1]
                and cls._seeds_resident(env, device_ir)
            ):
                coarse.drop_occupancy_floor()
        if env.settings.disable_autotuner_heuristics:
            # No seed asks for the tile that fills the device.
            return frozenset({"input_tensor_metadata"})
        return cls.CACHE_SPECIALIZATION_FACTS

    @staticmethod
    def _stores_apart(
        env: CompileEnvironment, device_ir: DeviceIR, plan: _ResidentPlan
    ) -> bool:
        """Whether each tensor that the kernel stores lies apart from each one that it
        loads, and from that of every other store.  Behind the row loop two stores may
        have one tensor, where the lowering knows how far apart they are: two sums in the
        halves of one workspace, unless the config decides how long a half is::

            blocks = x.new_empty([2, (rows + block - 1) // block, n])
        """
        from ....device_ir import ForLoopGraphInfo

        accesses = host_tensor_accesses(device_ir, include_atomics=True)
        if accesses is None:
            return False
        apart = proven_apart(env, device_ir, accesses.tensors)
        if apart is None or any(
            frozenset((loaded, stored)) not in apart
            for loaded in accesses.loaded
            for _graph, stored, _node in accesses.stores
        ):
            return False
        in_row = {
            info.graph_id
            for info in device_ir.graphs
            if isinstance(info, ForLoopGraphInfo) and plan.row_block in info.block_ids
        }
        for left, right in itertools.combinations(accesses.stores, 2):
            (graph, name, one), (later, other, two) = left, right
            if name != other:
                if frozenset((name, other)) not in apart:
                    return False
                continue
            indices = [cast("list[object]", store.args[1]) for store in (one, two)]
            strides = accesses.tensors[name].stride()
            moved = [
                stride
                for stride, *index in zip(strides, *indices, strict=False)
                if index[0] != index[1]
            ]
            if {graph, later} & in_row or not moved or not all(map(_is_static, moved)):
                return False
        return True

    @classmethod
    def _admits_rows(
        cls, env: CompileEnvironment, device_ir: DeviceIR, plan: _ResidentPlan
    ) -> bool:
        """Whether the kernel has what the lowering needs whatever the config
        (``resident_reductions._plan``):

        * The rows are reduced in the row loop alone, by sums in fp32.  A maximum, a count
          of int64 or a sum of the carries behind the loop has no resident form.
        * The row loop carries something, all of it tensors of fp32 with a value for each
          feature, which a store behind it writes.  The code knows a bound of its rows
          (``_row_count_is_known``), and its indices are Int32.
        * It knows every call (``_is_unknown_call``), and where each store goes
          (``stores_where_loaded``).  None stands ahead of the row loop.
        * The stored tensors lie apart (``_stores_apart``).  Of two sums in one workspace
          the lowering looks at how far apart they lie.

        And its packets find every tensor where the trace has it
        (``tensors_lie_as_traced``).  The knobs stay searchable on the plan's structure.
        """
        from ....device_ir import ForLoopGraphInfo
        from ....inductor_lowering import ReductionLowering

        accesses = host_tensor_accesses(device_ir)
        if (
            accesses is None
            or env.index_dtype != torch.int32
            or not _row_count_is_known(env, device_ir, plan)
        ):
            return False
        feature = env.block_sizes[plan.reduction_block].symbol()
        loaded = stores_where_loaded(device_ir)

        def is_partial(value: object) -> bool:
            return (
                isinstance(value, torch.fx.Node)
                and _is_fp32(value)
                and block_dims(value.meta["val"], feature, plan.features) > 0
            )

        for info in device_ir.graphs:
            row = (
                isinstance(info, ForLoopGraphInfo) and plan.row_block in info.block_ids
            )
            ahead = False
            for node in reversed(info.graph.nodes):
                ahead |= _tracing_ops.is_for_loop_target(node.target)
                lowering = node.meta.get("lowering")
                if _is_unknown_call(node) or node in loaded:
                    return False
                if (
                    isinstance(lowering, ReductionLowering)
                    and lowering.block_index == plan.reduction_block
                    and not (
                        row and lowering.reduction_type == "sum" and _is_fp32(node)
                    )
                ):
                    return False
                if row and node.op == "output":
                    carried = cast("list[object]", node.args[0])
                    if not carried or not all(map(is_partial, carried)):
                        return False
                if (
                    not row
                    and node.target is language_store
                    and (ahead or not row_dims(node, feature, plan.features))
                ):
                    return False
        return tensors_lie_as_traced(env, device_ir, accesses) and cls._stores_apart(
            env, device_ir, plan
        )

    @classmethod
    def _seeds_resident(cls, env: CompileEnvironment, device_ir: DeviceIR) -> bool:
        """Whether a resident family's lattice has a seed for a row loop
        over a dim of its own: the base seeds, which the depth seeds follow
        (the serial output carrier needs a feature width the base seeds tile
        too, and the serial-row family offers none in this form), whether
        the kernel lets them be planted or not (``_admits_rows``): the
        coarse tile they schedule is searched either way.  No seed is
        planted with autotuner heuristics disabled, nor by a seed generator
        that fails (``compiler_seed_configs`` logs and skips it)."""
        if env.settings.disable_autotuner_heuristics:
            return False
        try:
            return bool(cls._seed_configs(env, device_ir, with_vector_rows=True))
        except Exception:
            log.debug(
                "%s failed while probing its seeds; the occupancy floor stays",
                cls.name,
                exc_info=True,
            )
            return False

    @classmethod
    def is_eligible(cls, env: CompileEnvironment, device_ir: DeviceIR) -> bool:
        return cls._plan(env, device_ir) is not None

    @classmethod
    def get_seed_config(
        cls, env: CompileEnvironment, device_ir: DeviceIR
    ) -> Config | None:
        seeds = cls.get_seed_configs(env, device_ir)
        return seeds[0] if seeds else None

    @classmethod
    def get_seed_configs(
        cls, env: CompileEnvironment, device_ir: DeviceIR
    ) -> list[Config] | None:
        plan = cls._plan(env, device_ir)
        if plan is None or not cls._admits_rows(env, device_ir, plan):
            return None
        return cls._seed_configs(env, device_ir, with_vector_rows=True)

    @classmethod
    def _seed_configs(
        cls, env: CompileEnvironment, device_ir: DeviceIR, *, with_vector_rows: bool
    ) -> list[Config] | None:
        """The lattice's seeds and their occupancy twins, with those of the
        entries derived from the row's length (``_vector_row_entries``,
        ``_tiled_entries``) when ``with_vector_rows``, the 4-wide twins of the
        8-wide entries for a kernel of 32-bit rows, and, for a row that none of
        them takes in 16-byte vectors, those of ``_any_length_entries``.

        The twins wait for ``with_vector_rows`` as the derived entries do.
        Without it the list is the lattice's own, whose one-row staged seeds
        ``pipeline_depth_seed_configs`` deepens, and none of those is
        8-wide where the shared memory holds four rows."""
        plan = cls._plan(env, device_ir)
        if plan is None:
            return None
        spec = env.config_spec
        if not _plan_blocks(spec, plan):
            return None
        seeds = []
        vector_rows = _vector_row_entries(plan.features) if with_vector_rows else []
        tiled = (
            _tiled_entries(plan.features, _staged_rows(env, device_ir, plan.features))
            if with_vector_rows and plan.features & (plan.features - 1)
            else []
        )
        # Each entry ends with whether its row group shrinks to the rows a
        # CTA's row loop runs (``_cta_rows``): the 8-wide entries' groups do,
        # and so do the tiled entries' at an occupancy-filling coarse tile;
        # the lattice's keep their size.
        # The thread counts derived from a row that is no power of two lead:
        # the lattice's give it many features per thread (9216 over 128
        # threads: 72 each, whose carries and row values leave the registers).
        lattice = [
            (coarse, threads, vector, rows, schedule, False)
            for coarse, threads, vector, rows, schedule in tiled
        ]
        lattice.extend(
            (coarse, threads, vector, rows, schedule, False)
            for coarse, threads, vector, rows, schedule in _SEED_LATTICE
            if plan.features % (threads * vector) == 0
        )
        lattice.extend(
            (coarse, threads, vector, rows, schedule, True)
            for coarse, threads, vector, rows, schedule in vector_rows
        )
        # The same thread/row/schedule choices at an occupancy-filling coarse
        # tile, after the lattice so the existing primaries keep their rank.
        # Through ``env``: callers hold the environment without entering it.
        coarse_size = env.block_sizes[plan.coarse_block].size
        coarse_count = (
            env.size_hint(coarse_size)
            if isinstance(coarse_size, (int, torch.SymInt))
            else 0
        )
        num_sm = _device_num_sm(env)
        for entries, fit in (
            (tiled, True),
            (_SEED_LATTICE, False),
            (vector_rows, True),
        ):
            for coarse, threads, vector, rows, schedule in entries:
                occupancy = _occupancy_coarse(coarse_count, coarse, num_sm)
                seed_vector = _seed_vector(plan.features, threads, vector)
                if occupancy is None or seed_vector is None:
                    continue
                if _coarse_tile(spec, plan, occupancy) not in (1, occupancy):
                    # The kernel does not allow the tile that fills the machine.
                    continue
                entry = (occupancy, threads, seed_vector, rows, schedule, fit)
                if entry not in lattice:
                    lattice.append(entry)
        staged_rows = _staged_rows(env, device_ir, plan.features)
        alone = _runs_one_row(env, plan)
        scheduled: list[tuple[int, int, int, int, str]] = []

        def add(
            coarse: int, threads: int, vector: int, rows: int, schedule: str, fit: bool
        ) -> None:
            coarse = _coarse_tile(spec, plan, coarse)
            cta_rows = _cta_rows(env, plan, coarse) if fit else None
            if cta_rows is not None:
                # The rows past a CTA's would only take masked staging; a split
                # of no rows still takes a group of one.
                rows = max(1, min(rows, cta_rows))
            if alone:
                rows, schedule = 1, "resident"
            elif schedule == "pipelined" and staged_rows is not None:
                # A stage holds the group that runs and the one fetched ahead of it.
                while rows > 1 and 2 * rows > staged_rows:
                    rows //= 2
                if 2 * rows > staged_rows:
                    return
            entry = (coarse, threads, vector, rows, schedule)
            if entry not in scheduled:
                scheduled.append(entry)

        for entry in lattice:
            add(*entry)
        packet = _packet_vector(device_ir, plan.features)
        if with_vector_rows and packet is not None:
            # The lattice's and the vector rows' 8-wide vectors are 16 bytes
            # of a 16-bit row.  A 32-bit row's are 4-wide, which ran it a
            # third faster (4096 fp32 features over 256 threads: 34.3 us
            # against 45.5 us): the same entries with them, after the
            # existing ones, which keep their rank.
            for coarse, threads, vector, rows, schedule in tuple(scheduled):
                if vector > packet:
                    add(coarse, threads, packet, rows, schedule, False)
            if all(vector < packet for _, _, vector, _, _ in scheduled):
                # Where their coarse tile leaves SMs idle, only the one that fills them:
                # 1.87x faster over 28 normalization backwards of 32 to 2048 rows.
                itemsize = _row_itemsize(device_ir, plan.features)
                for coarse, threads, vector, rows, schedule in _any_length_entries(
                    plan.features, itemsize
                ):
                    fill = _occupancy_coarse(coarse_count, coarse, num_sm) or coarse
                    add(fill, threads, vector, rows, schedule, True)
        # The same layouts with the row's second pass reading the row again
        # instead of holding its values in registers
        # (``cute_reduction_reloads`` "gmem"), where an estimate says that
        # the registers cannot hold them, after the existing seeds.  A staged
        # row keeps its layout: its second pass reads the stage (12800 fp32
        # features of layer_norm_bwd over 256 threads: 105.7 us against
        # 152.2 us).  An unstaged row reads global memory twice, which is
        # faster the more warps load at once (32768 fp32 features of
        # rms_norm_bwd in coarse tiles of 16 rows: 292 us over 256 threads,
        # 190 us over 1024): the most whole warps that tile the row in
        # 16-byte vectors.
        reloaded: list[tuple[int, int, int, int, str]] = []
        values = _feature_values(device_ir, plan.features) if with_vector_rows else None
        if values is not None:
            for coarse, threads, vector, rows, schedule in scheduled:
                if not _spills(plan.features, threads, values):
                    continue
                if schedule == "pipelined":
                    twin = (coarse, threads, vector, rows, schedule)
                else:
                    widest = _widest_threads(plan.features, packet or 4)
                    if widest is None:
                        continue
                    twin = (coarse, widest, packet or 4, rows, schedule)
                if twin not in reloaded:
                    reloaded.append(twin)
        for index, (coarse, threads, vector, rows, schedule) in enumerate(
            [*scheduled, *reloaded]
        ):
            block_sizes = {plan.coarse_block: coarse, plan.row_block: 1}
            if any(
                not min(item.min_size, item.max_size)
                <= block_sizes[item.block_id]
                <= item.max_size
                for item in spec.block_sizes
            ):
                continue
            reload = index >= len(scheduled)
            seeds.append(
                Config(
                    block_sizes=cast(
                        "list[int]", _seq_config_list(spec.block_sizes, block_sizes)
                    ),
                    num_threads=[
                        threads if item.block_id == plan.reduction_block else 1
                        for item in spec.num_threads
                    ],
                    cute_vector_widths=[
                        vector if item.block_id == plan.reduction_block else 1
                        for item in spec.cute_vector_widths
                    ],
                    cute_lane_layouts=["strided" for item in spec.cute_lane_layouts],
                    cute_reduction_reloads=[
                        "gmem"
                        if reload and item.block_id == plan.reduction_block
                        else "register"
                        for item in spec.cute_reduction_reloads
                    ],
                    cute_reduction_schedule=schedule,
                    cute_reduction_group_rows=rows,
                    cute_cluster_n=1,
                    pid_type="flat",
                )
            )
            if spec.cute_resident_repeated_loads and (
                reload or values is None or not _spills(plan.features, threads, values)
            ):
                # Once per block: RMSNorm's backward on a B200, fp32: 1.05x to
                # 1.28x faster than a load per row on 15 seeds of 4096 features,
                # 0.95x to 1.02x on 8 seeds of 256, so the search has both.  Not
                # into registers that a thread does not have.
                seeds[-1].config["cute_reduction_repeated_loads"] = "block"
            if schedule == "pipelined" and spec.cute_resident_row_values:
                # Faster on most seeds than one thread's copy into the stage
                # (LayerNorm's backward on a B200, 12800 bf16 features: 42.6 us
                # against 48.4 us; ``resident_reductions._RowValues``).
                seeds[-1].config["cute_reduction_row_values"] = "register"
        return seeds or None

    @classmethod
    def local_tree_seeds(
        cls, env: CompileEnvironment, device_ir: DeviceIR, seeds: Sequence[Config]
    ) -> list[Config]:
        """The resident seeds of ``seeds`` whose feature threads the local
        summation tree fits, in order: the tree pairs complete subtrees of a
        thread's lanes (``resident_reductions._local_tree_update``), a power
        of two of them.  A row whose length is no power of two also has
        thread counts that hold it otherwise (2560 features: 128 threads of
        20 lanes; 1000: 64 threads of four 4-wide vectors, the last of them
        in 58 threads), which the lowering refuses with the tree.
        """
        plan = cls._plan(env, device_ir)
        if plan is None:
            return []
        spec, block = env.config_spec, plan.reduction_block
        result = []
        for seed in seeds:
            if seed.config.get("cute_reduction_schedule") not in (
                "resident",
                "pipelined",
            ):
                continue
            threads = spec.num_threads.config_get(seed.num_threads, block, 0) or 1
            widths = cast("list[int]", seed.config["cute_vector_widths"])
            vector = spec.cute_vector_widths.config_get(widths, block, 1)
            lanes = plan.features // threads
            if plan.features % (threads * vector) == 0 and lanes & (lanes - 1) == 0:
                result.append(seed)
        return result

    @classmethod
    def pipeline_depth_seed_configs(
        cls, env: CompileEnvironment, device_ir: DeviceIR
    ) -> list[Config]:
        """Try deeper prefetch without increasing the resident row group.

        Reuse the typed feature/thread/vector lattice of the existing one-row
        pipeline seeds. A sixteen-row coarse tile amortizes the three-group
        prefill while keeping more producer CTAs available (one coarse index
        per CTA where the rows lie in a dim of their own, ``_coarse_tile``,
        whose row loop runs all of them). The AST matcher
        still proves every access and charges all four shared-memory slots.

        These are appended after every old compiler seed, including host-tail
        overlays and serial-row seeds; they never replace the default.
        """
        plan = cls._plan(env, device_ir)
        if plan is None or not cls._admits_rows(env, device_ir, plan):
            return []
        spec = env.config_spec
        if not _plan_blocks(spec, plan):
            return []
        # Four slots of one row.  Where the shared memory holds fewer, the 8-wide
        # entries' groups are halved to one row as well, and stay as they are.
        staged_rows = _staged_rows(env, device_ir, plan.features)
        if staged_rows is not None and staged_rows < 4:
            return []
        blocks = {plan.coarse_block: _coarse_tile(spec, plan, 16), plan.row_block: 1}
        if any(
            not item._fragment(spec).low
            <= blocks[item.block_id]
            <= item._fragment(spec).high
            for item in spec.block_sizes
        ):
            return []
        coarse_index = next(
            index
            for index, item in enumerate(spec.block_sizes)
            if item.block_id == plan.coarse_block
        )
        result = []
        # The lattice's seeds alone: the 8-wide entries' one-row twins (an
        # occupancy tile of one row) are not its one-row pipeline seeds, and
        # keep their prefetch.
        for seed in cls._seed_configs(env, device_ir, with_vector_rows=False) or ():
            if (
                seed.config["cute_reduction_schedule"] != "pipelined"
                or seed.config["cute_reduction_group_rows"] != 1
            ):
                continue
            seed_blocks = cast("list[int]", seed.config["block_sizes"])
            # An occupancy seed tiles fewer rows per CTA than the lattice;
            # deepening its prefetch must not undo that, but a four-deep ring
            # wants at least one row per slot.
            depth_blocks = blocks | {
                plan.coarse_block: min(
                    blocks[plan.coarse_block], max(seed_blocks[coarse_index], 4)
                )
            }
            values = deepcopy(seed.config) | {
                "block_sizes": _seq_config_list(spec.block_sizes, depth_blocks),
                "cute_reduction_pipeline_depth": 4,
                "cute_reduction_sequence": "scalar",
                "cute_min_blocks_per_mp": 0,
            }
            # SIMT has no PID search coordinate here. Omission already means
            # flat; keeping an explicit key would not survive strict transfer.
            values.pop("pid_type")
            variants = [values]
            if depth_blocks[plan.coarse_block] == 4 and (
                staged_rows is None or staged_rows >= 16
            ):
                # A four-row occupancy tile fills the four-deep ring as one
                # group: also hold the whole tile resident at once.
                variants.append(values | {"cute_reduction_group_rows": 4})
            for variant in variants:
                result.extend(_with_host_sums(spec, variant))
        return result

    @classmethod
    def serial_row_seed_configs(
        cls, env: CompileEnvironment, device_ir: DeviceIR
    ) -> list[Config]:
        """Keep a short serial row group on the full feature-thread lattice.

        Vectorized resident seeds couple a large coarse tile with row tile one.
        A small coarse tile and matching serial row tile trade fewer partial
        rows for more work in each producer CTA. This family uses one thread per
        feature and keeps all other axes serial; no vector or cluster schedule
        needs to be inferred from historical positional configurations.

        The assembler appends these after the old host-tail overlay, preserving
        its primary producer and every existing compiler seed in order.

        A thread has one feature, so this is plain code, without the needs of the
        resident lowering (``_admits_rows``).  But the thread runs its four rows one
        after another, so no row may write what another one loads or writes, nor hold
        inline asm that may write memory.
        """
        plan = cls._plan(env, device_ir)
        if (
            plan is None
            or not 32 <= plan.features <= MAX_THREADS_PER_BLOCK
            or not cls._stores_apart(env, device_ir, plan)
            or any(
                node.target is inline_asm_elementwise and is_impure_node(node)
                for info in device_ir.graphs
                for node in info.graph.nodes
            )
        ):
            return []
        spec = env.config_spec
        if not _plan_blocks(spec, plan) or not _rows_subdivide_coarse(spec, plan):
            # A row loop over a dim of its own does not lower this family
            # resident: its seed renders the scalar code, at four coarse
            # indices per CTA as at one (``_coarse_tile``).
            return []
        axes = {plan.coarse_block, plan.row_block, plan.reduction_block}
        blocks = dict.fromkeys((plan.coarse_block, plan.row_block), 4)
        threads = {
            plan.coarse_block: 1,
            plan.row_block: 1,
            plan.reduction_block: plan.features,
        }
        if (
            set(spec.num_threads.valid_block_ids()) != axes
            or not axes.issubset(spec.cute_vector_widths.valid_block_ids())
            or not axes.issubset(spec.cute_lane_layouts.valid_block_ids())
            or any(
                not item._fragment(spec).low
                <= blocks[item.block_id]
                <= item._fragment(spec).high
                for item in spec.block_sizes
            )
            or any(
                threads[item.block_id]
                not in (item._fragment(spec).search_values() or ())
                for item in spec.num_threads
            )
        ):
            return []
        values: dict[str, object] = {
            "block_sizes": _seq_config_list(spec.block_sizes, blocks),
            "num_threads": _seq_config_list(spec.num_threads, threads),
            "cute_vector_widths": _seq_config_list(
                spec.cute_vector_widths, dict.fromkeys(axes, 1)
            ),
            "cute_lane_layouts": _seq_config_list(
                spec.cute_lane_layouts, dict.fromkeys(axes, "strided")
            ),
            "cute_reduction_reloads": ["auto" for item in spec.cute_reduction_reloads],
            "cute_reduction_schedule": "resident",
            "cute_reduction_sequence": "scalar",
            "cute_reduction_group_rows": 1,
            "load_eviction_policies": spec.load_eviction_policies.default(),
            "cute_cluster_n": 1,
            "cute_min_blocks_per_mp": 0,
        }
        return _with_host_sums(spec, values)

    @classmethod
    def serial_output_modes(
        cls, env: CompileEnvironment, device_ir: DeviceIR
    ) -> list[tuple[str, bool]]:
        """The row schedules that ``serial_output_carrier`` is seeded with, and whether
        its output is packed: none for a kernel that the seeds refuse (``_admits_rows``),
        nor where the shared memory does not hold its two slots of three rows, or no
        second row runs."""
        plan = cls._plan(env, device_ir)
        if (
            plan is None
            or _runs_one_row(env, plan)
            or not cls._admits_rows(env, device_ir, plan)
        ):
            return []
        staged_rows = _staged_rows(env, device_ir, plan.features)
        if staged_rows is not None and staged_rows < 6:
            return []
        modes = [("serial", False), ("serial_deferred", False)]
        if cls._packs_output(env, device_ir):
            modes.append(("serial_deferred", True))
        return modes

    @classmethod
    def _packs_output(cls, env: CompileEnvironment, device_ir: DeviceIR) -> bool:
        """Whether a row ends in the store of a product of two fp32 values of each
        feature, which nothing else reads: the one that ``cute_reduction_pack_output``
        computes in packets (``resident_reductions._terminal_output_product``)."""
        from ....device_ir import ForLoopGraphInfo
        from ....inductor_lowering import ReductionLowering

        plan = cls._plan(env, device_ir)
        if plan is None:
            return False
        nodes = [
            node
            for info in device_ir.graphs
            if isinstance(info, ForLoopGraphInfo) and plan.row_block in info.block_ids
            for node in info.graph.nodes
        ]
        stores = [node for node in nodes if node.target is language_store]
        product: object = stores[-1].args[2] if stores else None
        while (
            isinstance(product, torch.fx.Node)
            and product.target is torch.ops.prims.convert_element_type.default
            and len(product.users) == 1
            and product.args[1] in (torch.float16, torch.bfloat16, torch.float32)
        ):
            product = product.args[0]
        if not isinstance(product, torch.fx.Node) or len(product.users) != 1:
            return False
        factors = product.args[:2]
        if product.target is torch.ops.aten.pow.Tensor_Scalar:
            factors = product.args[:1] if product.args[1] == 2 else ()
        elif product.target is not torch.ops.aten.mul.Tensor:
            factors = ()
        feature = env.block_sizes[plan.reduction_block].symbol()
        if (
            not factors
            or not all(map(_is_fp32, (product, *factors)))
            or not block_dims(product.meta["val"], feature, plan.features)
        ):
            return False
        # A row sweeps over its features again behind each sum of them.  The last sweep
        # has to end in the product and its store: no other store, and no sum over the
        # rows, is behind the product in that sweep, or in a later one.
        sweep: dict[torch.fx.Node, int] = {}
        for node in nodes:
            lowering = node.meta.get("lowering")
            sweep[node] = max(map(sweep.__getitem__, node.all_input_nodes), default=0)
            if (
                isinstance(lowering, ReductionLowering)
                and lowering.block_index == plan.reduction_block
            ):
                sweep[node] += 1
        behind = set(nodes[nodes.index(product) + 1 :])
        return all(
            sweep[node] + (node in behind) <= sweep[stores[-1]]
            for node in (*stores[:-1], *nodes[-1].all_input_nodes)
        )

    @classmethod
    def serial_output_carrier(
        cls, env: CompileEnvironment, device_ir: DeviceIR
    ) -> Config | None:
        """A short staged row group with one live row and a vector output.

        Every dimension is mapped by its structural block ID. The lowering
        independently proves uniform row masks, disjoint outputs, FP32 carries
        and the terminal product. This carrier never replaces an old seed.
        ``serial_output_modes`` says what it is seeded with, if anything.
        """
        plan = cls._plan(env, device_ir)
        if plan is None:
            return None
        spec = env.config_spec
        if (
            spec.target_device_capability is None
            or spec.target_device_capability[0] != 10
        ):
            return None
        if not _plan_blocks(spec, plan):
            return None
        blocks = {plan.coarse_block: _coarse_tile(spec, plan, 64), plan.row_block: 1}
        axes = {plan.coarse_block, plan.row_block, plan.reduction_block}
        if (
            plan.features % (256 * 2)
            or any(
                not item._fragment(spec).low
                <= blocks[item.block_id]
                <= item._fragment(spec).high
                for item in spec.block_sizes
            )
            or set(spec.num_threads.valid_block_ids()) != axes
        ):
            return None
        values = {
            "block_sizes": _seq_config_list(spec.block_sizes, blocks),
            "num_threads": _seq_config_list(
                spec.num_threads,
                {axis: 256 if axis == plan.reduction_block else 1 for axis in axes},
            ),
            "cute_vector_widths": _seq_config_list(
                spec.cute_vector_widths,
                {axis: 1 if axis == plan.coarse_block else 2 for axis in axes},
            ),
            "cute_lane_layouts": _seq_config_list(
                spec.cute_lane_layouts,
                {
                    axis: "blocked" if axis == plan.reduction_block else "strided"
                    for axis in axes
                },
            ),
            "cute_reduction_reloads": ["register" for _ in spec.cute_reduction_reloads],
            "cute_reduction_sequence": "scalar",
            "cute_reduction_schedule": "pipelined",
            "cute_reduction_pipeline_depth": 2,
            "cute_reduction_group_rows": 3,
            "cute_cluster_n": 1,
            "cute_min_blocks_per_mp": 1,
            "load_eviction_policies": spec.load_eviction_policies.default(),
        }
        if spec.cute_host_paired_sum_available:
            values["cute_host_paired_sum"] = "narrow"
        return Config.from_dict(values)
