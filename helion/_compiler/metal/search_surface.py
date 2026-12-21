"""The Metal backend's autotune search surface: its backend-specific config
keys (``BackendSearchSurface.config_keys``), the fields and seeds that put
them in the search where a kernel's matmuls have more than one lowering,
their normalization, and the fallback of a config that names no lowering
(:class:`MatmulFallback`)."""

from __future__ import annotations

import contextlib
import dataclasses
import math
from typing import TYPE_CHECKING
from typing import cast

from ...autotuner.config_fragment import EnumFragment
from ...autotuner.config_spec import DEFAULT_NUM_WARPS
from ...autotuner.config_spec import RangeNumStagesSpec
from ...autotuner.search_surface import BackendSearchSurface
from ...exc import BackendUnsupported
from ...exc import InvalidConfig
from ...runtime.config import Config
from ..backend import _largest_divisor_at_most
from ..emitter_protocols import RetryPolicy
from ._constants import MAX_THREADS_PER_THREADGROUP
from ._constants import SIMD_WIDTH
from .thread_counts import launch_threads

if TYPE_CHECKING:
    from collections.abc import Iterator
    from collections.abc import Mapping

    from ...autotuner.config_fragment import ConfigSpecFragment
    from ...autotuner.config_spec import ConfigSpec
    from .backend import MetalBackend

#: How a kernel's matmuls are lowered: on MPP's ``matmul2d`` (the default; a
#: config without the key means it), on 8x8 simdgroup-matrix fragments built
#: in registers (``fragment_mma``), or on the scalar contraction, each
#: thread forming the products at its own M, K and N and K's reduction
#: summing them (``matmul_ops``).
METAL_MATMUL = "metal_matmul"
METAL_MATMUL_CHOICES = ("mpp", "fragment", "scalar")


#: The most entries of a ``constant`` table a fragment element reads a value
#: computed from a small bit field from (``tabulate``), 0 for none: the
#: default.  A table replaces the field's decode with a load, which pays for
#: a 4-bit field's decode but not always for a byte's.
METAL_TABULATE = "metal_tabulate_max_entries"
METAL_TABULATE_CHOICES = (0, 16, 256)

#: Whether a fragment config builds each operand its loop doesn't change
#: (``mpp_matmul._hoist_invariant``: attention's scaled queries) into
#: fragments once, before the loop, rather than at each run
#: (``fragment_mma.codegen_fragment_hoist``).  More registers held across
#: the loop for less work in it; off, the default, as before the key.
METAL_FRAGMENT_HOIST = "metal_fragment_hoist"

#: The SIMD groups that split each fragment grid's rows
#: (``fragment_mma.row_split_refusal``): each runs the tiles, as a K split's
#: do, on its share of the rows, so a threadgroup holds that many times the
#: rows of one SIMD group's grid at the same registers per lane.  1, the
#: default, as before the key.
METAL_FRAGMENT_ROW_SPLIT = "metal_fragment_row_split"
METAL_FRAGMENT_ROW_SPLIT_CHOICES = (1, 2, 4, 8)

#: Whether a fragment config's runs load their device-view operands from
#: threadgroup tiles that every thread copies, coalesced, once per loop
#: body, rather than each lane loading its elements
#: (``fragment_mma.tile_side``).  A barrier pair per loop body for shared,
#: coalesced loads; off, the default, as before the key.
METAL_FRAGMENT_STAGE = "metal_fragment_stage"

#: Whether the SIMD groups that split a fragment grid's rows
#: (``metal_fragment_row_split``) share a matmul's computed rhs, a
#: dequantized weight, through one threadgroup tile: each builds some of a
#: step's B fragments, as it would for itself, into the tile, and all read
#: them back (``fragment_mma.can_share``), so each element is built once per
#: threadgroup, and the group keeps the lhs view as the MMA's A, its rows (M)
#: split, rather than the SIMD groups splitting the rhs's rows and each
#: reloading the lhs.  One barrier per K tile, over two alternating tiles;
#: off, the default, as before the key.
METAL_FRAGMENT_SHARE = "metal_fragment_share"

#: Whether an 8x8 fragment run whose operands share a 16-bit float dtype
#: (``float16`` or ``bfloat16``) keeps that dtype in its operand fragments
#: (``simdgroup_matrix<half/bfloat, 8, 8>``) and uses fragment-by-fragment MMA
#: order on few-row transposed views (``fragment_mma.run_form``) even when the
#: run is neither chained nor staged: halves fragment register footprint and
#: matches the operands' dtype without changing precision (the accumulator
#: stays ``float32``).  Off, the default, keeps ``simdgroup_float8x8`` on
#: non-natural 8x8 runs, as before the key.
METAL_FRAGMENT_NATIVE_DTYPE = "metal_fragment_native_dtype"

#: How an ``hl.barrier()`` between two roots orders them where each phase-1
#: tile reads only its own tile's phase-0 results (``tile_completion.py``):
#: ``"per_tile"``, the default, runs a tile's phase-1 task in the phase-0
#: task that completes the tile; ``"ticketed"`` launches the phase-1 tasks
#: as their own threadgroups, which wait for all of phase 0
#: (``ticketed_phases.py``).  Neither is faster everywhere: the per-tile
#: tail runs in the threadgroups that finish last, the ticketed one
#: everywhere at once.
METAL_BARRIER = "metal_barrier"
METAL_BARRIER_CHOICES = ("per_tile", "ticketed")

#: Whether a ``reduction_loops`` entry of None keeps a reduction over a row
#: wider than its threads persistent, each thread walking its share of the
#: row in lanes it holds in registers
#: (``MetalPersistentReductionStrategy.serialize_lanes``), rather than
#: rolling the row into chunks: a looped reduction reads its inputs again in
#: every pass, the lane walk reads each element once.  Only for a row of at
#: most :data:`LANE_WALK_MAX_LANES` lanes per thread
#: (:func:`lane_walk_blocks`), which rolls as before past it; off, the
#: default, as before the key: a None over such a row rolls.
METAL_LANE_WALK = "metal_lane_walk"

#: How an MPP op reads an operand that is the 4-bit view of packed bytes
#: beside an int8 operand (signed codes, ``mpp_matmul.stages_nibbles``).  0,
#: the default and the meaning of a config without the key, reads the view
#: itself, each SIMD group of the op loading its codes from device memory (as
#: before the key).  1 and 2 have every thread of the threadgroup copy its
#: share of each K tile's bytes into one threadgroup tile that all the op's
#: SIMD groups read, behind a barrier before and after each run, so a weight
#: byte leaves device memory once per tile rather than once per SIMD group's
#: rows: 1 expands the codes to int8 as it writes them, 2 writes the bytes as
#: they are, which the op reads as MPP's 4-bit type.  3 expands them to int8
#: in a K order of its own, each 32 codes' even positions before the odd ones,
#: which three operations per four codes write, and runs the op as each SIMD
#: group's own 16-row op stepping K by 32 over the tile, its activation built
#: in registers in the same K order (``mpp_matmul.steps_nibbles``); a tile it
#: doesn't fit (:func:`steps_fit`) takes 1 instead.
METAL_MPP_STAGE_NIBBLES = "metal_mpp_stage_nibbles"
METAL_MPP_STAGE_NIBBLES_CHOICES = (0, 1, 2, 3)
#: Valid ``metal_mpp_stage_nibbles`` values for centered unsigned 4-bit codes
#: ``(nib - 8)``: form 2 stages raw packed bytes for hardware two's-complement
#: ``int4b_format``, which cannot represent centered unsigned codes.
METAL_MPP_STAGE_NIBBLES_CENTERED_CHOICES = (0, 1, 3)
#: ``metal_mpp_stage_nibbles=3``'s op: each SIMD group's 16 rows, by a K step
#: of 32 codes; the tile's columns are the op's N, 32 or 64, the widths it
#: was validated at.
STEP_ROWS = 16
STEP_K = 32
STEP_COLUMNS = (32, 64)
#: The codes ``metal_mpp_stage_nibbles=3`` stages at a time over two tiles
#: (``metal_mpp_stage_buffers=2``): half a 256-code K tile, four steps, one
#: body of the rolled step loop.
STEP_HALF = 128

#: The threadgroup tiles a K loop of ops that stage a 4-bit view
#: (``metal_mpp_stage_nibbles``) alternates.  1, the default and the meaning
#: of a config without the key, copies each K tile into one tile, between a
#: barrier before and after each run; 2 copies each K tile into the tile the
#: previous run didn't read, from registers each thread read its chunks into
#: during the previous K tile, and reads the next K tile's (software
#: pipelining, ``msl_ast_walker._pipeline_nibble_stages``), so the loads are
#: in flight across the run and each run needs one barrier, before it.  Under
#: ``metal_mpp_stage_nibbles=3`` the two tiles hold the halves of each K tile
#: (:data:`STEP_HALF` codes), each written from registers read during the
#: previous half, one barrier per half.
METAL_MPP_STAGE_BUFFERS = "metal_mpp_stage_buffers"
METAL_MPP_STAGE_BUFFERS_CHOICES = (1, 2)

#: Dispatch the launch's threadgroup as one row of threads, ``(x * y * z, 1,
#: 1)``, each thread taking its place in the ``(x, y, z)`` layout (the
#: launcher's ``_thread_layout``) from its index in the row, which is its
#: index in the layout's own launch: the same threads in the same SIMD
#: groups, so every result is the same.  Only the GPU's placement of the
#: threadgroups differs.  On the M5 Max, with the
#: N tiles along the grid's x (``pid_type="xyz"``, ``loop_orders=[[1, 0]]``),
#: the stepped W4A8 GEMM over MG1.5's qkv projection at 128 rows ran 1.08x
#: as fast with the row as with its 8 x 16 layout, and 0.98-1.0x on the other
#: shapes; a 16 x 8 or 32 x 4 layout over the same grid gained nothing.
METAL_FLAT_THREADGROUP = "metal_flat_threadgroup"

#: How a persistent reduction's ``:`` dim that its threads walk in lanes
#: (``MetalPersistentReductionStrategy.serialize_lanes``) deals its positions:
#: True gives each thread a block of consecutive positions, ``t * E`` to
#: ``t * E + E - 1`` of its ``E`` lanes; False, the default and the meaning
#: of a config without the key, positions ``t``, ``t + threads``, ... as
#: before the key, so each lane's loads across the threads are consecutive.
#: Blocked, a thread's own elements are consecutive, which Metal loads
#: together where their addresses show it (a masked load keeps the positions
#: its mask doesn't bound, ``msl_ast_walker.select_masked_loads``).  On an
#: M4 Max, a one-token attention over a 128-wide head, each key's dot
#: product across a SIMD group's lanes (4 per thread), ran 1.2x as fast
#: blocked in a Llama 3.1 8B forward over 4096 cached tokens; strided loads
#: along a masked key ran as fast as blocked ones without the kept positions.
METAL_BLOCKED_SLICES = "metal_blocked_slices"

#: Whether each SIMD group combines the float ``hl.atomic_add`` calls of its
#: lanes that add to one address: in each round, the lanes that share the
#: first remaining lane's address sum their values, and one atomic adds each
#: sum and the other lanes' own values
#: (``msl_ast_walker._combined_atomic_add``).  A SIMD group's first
#: ``_COMBINE_ROUNDS`` addresses take one add each and every other lane adds
#: its own value, so a group never adds more often than before, after a
#: broadcast and a sum per round.  It is searched where the kernel has
#: atomic adds the lanes can combine, and the default where one of them may
#: give many lanes one address (``MetalKernelFacts.atomic_collisions``).
#: Off, and a config without the key, each lane adds as before.  The sums
#: reassociate a SIMD group's adds, as a reduction's tree does, beside
#: atomics whose order is free anyway; like any tree, a partial sum can
#: overflow where adding lane by lane to the target would not.
METAL_ATOMIC_COMBINE = "metal_atomic_combine"

#: Whether a later tile loop over the same tiles as an earlier one reads the
#: earlier loop's loads from registers rather than from memory
#: (``tile_stash``): the earlier loop keeps each value in a per-thread array,
#: and both loops are unrolled whole so its indices are constants.  Off, the
#: default and the meaning of a config without the key, the later loop loads
#: again, as before the key.  On an M5 Max, softmax over 4096 rows of 2176
#: fp16 values, a row of 128-element tiles per threadgroup on a SIMD group,
#: ran in 35.5 us stashed against 45.5 us reloading (MLX: 36.1 us).
METAL_TILE_STASH = "metal_tile_stash"

#: The most lanes per thread ``metal_lane_walk`` keeps a row in, at the
#: config's threadgroup budget: past it the row rolls, as a vocabulary-wide
#: one (202048 elements, 198 lanes on 1024 threads) does.  Each lane holds
#: its share of the row's values in registers.  Measured on Apple M4 Max and
#: M5 Max: a norm, residual add and second norm over a 6656 row holds 51
#: registers at 7 lanes on 1024 threads, 75 at 13 and 96 at 26, which spills
#: and still runs a 6656 RMSNorm fastest at 512 rows on the M4; SwiGLU with
#: an int8 quantize of its 19968 outputs, 20 lanes, runs 29% faster walked
#: than rolled at one row.
LANE_WALK_MAX_LANES = 32


@dataclasses.dataclass(frozen=True)
class MetalKernelFacts:
    """What ``MetalBackend.register_search_surface`` found in the kernel
    (``ConfigSpec.backend_facts``)."""

    #: Whether the kernel's matmuls lower on fragments (``fragment_mma``'s
    #: ``check_fragment_group``: K-loop accumulators, whole-K matmuls and
    #: per-K-tile products): all of its aten matmuls, and its ``hl.dot``
    #: calls when the fragment rules take every one of them
    #: (``mpp_matmul._takes_dots``); else the dots keep the scalar
    #: contraction.
    fragment_matmuls: bool = False
    #: Whether the kernel has matmuls, which the scalar contraction lowers
    #: under ``metal_matmul="scalar"``.
    scalar_matmuls: bool = False
    #: The sizes of the tables those matmuls' fragment elements would read
    #: (``tabulate.table_sizes``).
    table_sizes: frozenset[int] = frozenset()
    #: Whether SIMD groups can split those matmuls' K loops
    #: (``operand_elements.split_refusal``): a fragment config's ``num_warps``.
    fragment_splits: bool = False
    #: Whether SIMD groups can split an MPP config's K loops
    #: (``operand_elements.split_refusal`` over the MPP plan), no free
    #: ``hl.arange`` axis takes threads from the ``num_warps`` budget and
    #: ``thread_loops`` gives the launch, so that normalization sees an MPP
    #: config's launch as codegen does and, where its counts launch one SIMD
    #: group, ``num_warps`` changes nothing but the SIMD groups splitting its
    #: register runs' K loops (``mpp_registers.register_split``, which
    #: codegen runs only here); a reduction, which also would draw on it,
    #: refuses the split.
    register_splits: bool = False
    #: The K loops with a ``range_num_stages`` slot whose bounds are known
    #: only at runtime: they load a tile ahead only through their tile
    #: copies (``fragment_mma.pipeline_tile_copies``), so 2 stages need
    #: ``metal_fragment_stage``.
    tile_pipelined_loops: frozenset[int] = frozenset()
    #: Whether a fragment operand is invariant in its loop, which
    #: ``metal_fragment_hoist`` builds before it.
    fragment_hoists: bool = False
    #: The block those matmuls' grid rows lie over when SIMD groups can
    #: split them (``fragment_mma.row_split_refusal``), which
    #: ``metal_fragment_row_split`` splits; else None.
    fragment_row_block: int | None = None
    #: The row block's static extent, which an op over it cuts the block to
    #: (:func:`op_dim`); None when it is known only at runtime.
    fragment_row_extent: int | None = None
    #: Whether a fragment operand is a device view that
    #: ``metal_fragment_stage`` can load from a threadgroup tile
    #: (``fragment_mma.can_stage``).
    fragment_staging: bool = False
    #: Whether a fragment matmul's computed rhs is one the SIMD groups
    #: splitting the rows can share (``metal_fragment_share``,
    #: ``fragment_mma.can_share``).
    fragment_sharing: bool = False
    #: Under ``metal_fragment_share``, the block the grid rows lie over then,
    #: every matmul's M (``fragment_mma.row_block``), and its static extent
    #: (None when known only at runtime), as ``fragment_row_block`` and
    #: ``fragment_row_extent`` give them unshared; None when not every
    #: matmul can share or their M blocks differ.
    fragment_share_rows: tuple[int, int | None] | None = None
    #: Every fragment matmul's N block, K block (None for one over a ``:`` K,
    #: ``fragment_mma.whole_k``, whose extent ``fragment_share_rows``
    #: checks) and the K positions an index of its K block holds
    #: (``MppGroup.k_factor``), whose config tiles decide whether a shared
    #: run takes the 16x16 atom (``_fit_share``).
    fragment_share_tiles: tuple[tuple[int, int | None, int], ...] = ()
    #: Whether the kernel's ``hl.barrier()`` separates two roots, one per
    #: phase, which ``metal_barrier`` can order per tile.
    tile_barrier: bool = False
    #: Whether the matmuls' fragment runs can take the M5's 16x16 atom
    #: (``fragment_mma.nax_refusal``): the GPU runs it and each group's
    #: operands are both half or both bfloat, so the tiles decide.
    fragment_nax: bool = False
    #: Whether a fragment matmul has matching 16-bit float operands
    #: (``float16`` or ``bfloat16``) on a non-chained run, which
    #: ``metal_fragment_native_dtype`` can hold in 16-bit 8x8 fragments.
    fragment_native_dtype: bool = False
    #: The tunable tiles of each device loop, the grid's first (empty when it
    #: has none), when the kernel's matmuls lower on MPP's cooperative ops or
    #: on fragments, whose launches take whole SIMD groups (:func:`fit_threads`),
    #: and its loops form one nest; else ``()``.
    thread_loops: tuple[tuple[int, ...], ...] = ()
    #: The product of each of those loops' literal-size tiles (a
    #: ``block_size=`` the config can't change), which have no count and run
    #: one thread per element.
    literal_threads: tuple[int, ...] = ()
    #: Those tiles a reduction contracts after their loop, which shrink to
    #: one thread (``blocks_reduced_after_loop``).
    reduced_after_loop: frozenset[int] = frozenset()
    #: The K-loop MPP matmuls that stage one operand per K tile (a value the
    #: Scalar layout computes, a dequantized weight) beside a device view:
    #: ``(tall, narrow, k)`` blocks, the view's side (whose threads share
    #: the staged tile), the staged operand's other side, and K
    #: (``staged_matmul_heuristic``).
    staged_matmuls: tuple[tuple[int, int, int], ...] = ()
    #: Whether MPP plans the kernel's matmuls staging none of their operands
    #: in threadgroup tiles, whose memory a large tile would overflow
    #: (``mpp_matmul_heuristic``).
    mpp_unstaged: bool = False
    #: Whether, where SIMD groups can split an MPP config's K loops
    #: (``register_splits``), every MPP matmul's op takes a register run
    #: (``mpp_registers.takes_register_runs``), which an MPP config
    #: launching one SIMD group splits (``fragment_matmul_heuristic``'s MPP
    #: twins).
    register_runs: bool = False
    #: The K-loop matmuls the fragment lowering takes: ``(m, n, k)`` blocks
    #: of each (``fragment_matmul_heuristic``).
    fragment_blocks: tuple[tuple[int, int, int], ...] = ()
    #: The most K positions an index of those matmuls' K blocks holds: the
    #: parts of a K held as per-thread parts (``MppGroup.k_factor``: 2 for
    #: two 4-bit codes to a byte), else 1.
    fragment_k_factor: int = 1
    #: The loops whose indices set those matmuls' output columns
    #: (``fragment_mma.column_loops``), which ``nax_matmul_heuristic``'s seed
    #: runs before the loop it is nested in.
    fragment_column_loops: frozenset[int] = frozenset()
    #: The MPP matmuls whose rhs is the 4-bit view of signed codes beside an
    #: int8 lhs, which ``metal_mpp_stage_nibbles`` can stage
    #: (``mpp_matmul.nibble_stageable``): ``(m, n, k)`` blocks of each
    #: (``nibble_stage_heuristic``).
    nibble_matmuls: tuple[tuple[int, int, int], ...] = ()
    #: For each entry of ``nibble_matmuls``: ``(m_extent, n_extent,
    #: rows_unobserved)`` with static extents (None when dynamic), so
    #: :func:`steps_fit` and ``nibble_stage_heuristic`` compute the exact op
    #: dims codegen does (:func:`step_op_dims`).
    nibble_extents: tuple[tuple[int | None, int | None, bool], ...] = ()
    #: Whether every nibble-stageable matmul reads centered unsigned 4-bit codes
    #: ``(nib - 8)`` rather than two's-complement ``((nib ^ 8) - 8)``, where
    #: form 2 (raw bytes) can stage none of them.
    nibble_centered: bool = False
    #: The reduction dims codegen can walk in lanes when they stay persistent
    #: (``MetalBackend.create_reduction_strategy``): a static extent, which
    #: fixes the lanes at codegen, and, beside other reduction dims (a padded
    #: twin counts), none of them contracted: a conservative stand-in for the
    #: lane fold's refusal of a contracted dim beside another
    #: (``MetalPersistentReductionStrategy.fold_lanes``), since bind can't
    #: tell the twins yet (``backend._lane_walk_rows``).
    lane_walk_rows: frozenset[int] = frozenset()
    #: The kernel's reduction dims, which a persistent strategy walks in
    #: lanes when its threads are fewer than its positions:
    #: ``metal_blocked_slices`` deals those lanes, and changes nothing where
    #: none walks.
    slice_reductions: frozenset[int] = frozenset()
    #: Whether the kernel has ``hl.atomic_add`` calls that
    #: ``metal_atomic_combine`` can combine per SIMD group
    #: (``backend._atomic_adds``).
    atomic_adds: bool = False
    #: Whether one of them may give many lanes of a SIMD group one address,
    #: so ``metal_atomic_combine``'s default is on: one whose index is not
    #: made of tiles and slices (a value read or computed, a scalar), or
    #: whose target's layout does not rule out that two indices name one
    #: element (``atomic_ops.lane_distinct``).
    atomic_collisions: bool = False
    #: Whether the kernel's row grid walks one extent in two or more sibling
    #: tile loops (``sibling_row_loop_blocks``), whose later loops may read
    #: an earlier one's loads from registers: ``metal_tile_stash``.  Static
    #: shapes only, where the loops' bounds are literals.
    tile_stash: bool = False


def op_dim(size: int, extent: int | None, edge: int = 8) -> int:
    """An op's M or N over a block of ``size`` whose loop has the static
    ``extent`` (``mpp_matmul.op_dims``; None for one known only at runtime,
    or an op that keeps its block): 8 for a block of 1, else the block cut
    to the extent rounded up to ``edge``, the rows and columns of the op's
    fragments (16 on the M5's 16x16 fragment atom)."""
    if size == 1:
        return 8
    if extent is None:
        return size
    # A zero-trip loop still gets an op MPP accepts.
    return min(size, -(-max(extent, 1) // edge) * edge)


def kernel_facts(config_spec: ConfigSpec) -> MetalKernelFacts:
    """The spec's :class:`MetalKernelFacts`; empty ones when
    ``register_search_surface`` recorded none."""
    facts = config_spec.backend_facts
    if facts is None:
        return MetalKernelFacts()
    assert isinstance(facts, MetalKernelFacts)
    return facts


def metal_tabulate_max_entries(config: Mapping[str, object]) -> int:
    """The config's ``metal_tabulate_max_entries``, 0 when it has none."""
    value = config.get(METAL_TABULATE, METAL_TABULATE_CHOICES[0])
    assert isinstance(value, int)
    return value


def metal_fragment_hoist(config: Mapping[str, object]) -> bool:
    """The config's ``metal_fragment_hoist``, False when it has none."""
    return config.get(METAL_FRAGMENT_HOIST, False) is True


def metal_fragment_stage(config: Mapping[str, object]) -> bool:
    """The config's ``metal_fragment_stage``, False when it has none."""
    return config.get(METAL_FRAGMENT_STAGE, False) is True


def metal_fragment_share(config: Mapping[str, object]) -> bool:
    """The config's ``metal_fragment_share``, False when it has none."""
    return config.get(METAL_FRAGMENT_SHARE, False) is True


def metal_fragment_native_dtype(config: Mapping[str, object]) -> bool:
    """The config's ``metal_fragment_native_dtype``, False when it has none."""
    return config.get(METAL_FRAGMENT_NATIVE_DTYPE, False) is True


def metal_fragment_row_split(config: Mapping[str, object]) -> int:
    """The config's ``metal_fragment_row_split``, 1 when it has none."""
    value = config.get(METAL_FRAGMENT_ROW_SPLIT, 1)
    assert isinstance(value, int)
    return value


def metal_barrier(config: Mapping[str, object]) -> object:
    """The config's ``metal_barrier``, ``"per_tile"`` when it names none."""
    return config.get(METAL_BARRIER, METAL_BARRIER_CHOICES[0])


def metal_matmul(config: Mapping[str, object]) -> object:
    """The config's ``metal_matmul``, ``"mpp"`` when it has none."""
    return config.get(METAL_MATMUL, METAL_MATMUL_CHOICES[0])


def metal_mpp_stage_nibbles(config: Mapping[str, object]) -> int:
    """The config's ``metal_mpp_stage_nibbles``, 0 when it has none."""
    value = config.get(METAL_MPP_STAGE_NIBBLES, METAL_MPP_STAGE_NIBBLES_CHOICES[0])
    assert isinstance(value, int)
    return value


def _nibble_choices(config_spec: ConfigSpec) -> tuple[int, ...]:
    """Allowed ``metal_mpp_stage_nibbles`` values for ``config_spec``."""
    return (
        METAL_MPP_STAGE_NIBBLES_CENTERED_CHOICES
        if kernel_facts(config_spec).nibble_centered
        else METAL_MPP_STAGE_NIBBLES_CHOICES
    )


def step_op_dims(
    block_m: int,
    block_n: int,
    m_extent: int | None,
    n_extent: int | None,
    unobserved: bool,
) -> tuple[int, int, bool]:
    """The ``(op_m, op_n, single_m_tile)`` a stepped 4-bit op sees at codegen
    (matching ``mpp_matmul.op_dims`` with ``edge=8``) from tile sizes and
    static extents (None when dynamic)."""
    m = op_dim(block_m, m_extent if unobserved else None, 8)
    n = op_dim(block_n, n_extent if unobserved else None, 8)
    if m % 16 and n % 16:
        if m != block_m:
            m += 8
        elif n != block_n:
            n += 8
    single_m = m_extent is not None and m_extent <= block_m
    return m, n, single_m


def step_grid(
    m: int, n: int, groups: int, *, single_m_tile: bool = False
) -> tuple[int, int, int] | None:
    """The ``(sg_m, sg_n, atom_n)`` SIMD-group grid of a stepped 4-bit op
    (``metal_mpp_stage_nibbles=3``) over an ``m x n`` tile on ``groups`` SIMD
    groups, or None when no grid fits.

    The tile's column count ``n`` and each op's ``atom_n`` must lie in
    :data:`STEP_COLUMNS`.  Prefer splitting N across two SIMD groups
    (``sg_n = 2``) when it fits the tile's rows, so fewer SIMD groups sit idle
    on small M; allow a partial M grid (``m < STEP_ROWS * sg_m``) only when
    one tile covers the whole M dimension (``single_m_tile``).
    """
    if m <= 0 or groups <= 0 or n not in STEP_COLUMNS:
        return None
    for sg_n in (2, 1):
        if groups % sg_n or n % sg_n:
            continue
        atom_n = n // sg_n
        if atom_n not in STEP_COLUMNS:
            continue
        sg_m = groups // sg_n
        cap = STEP_ROWS * sg_m
        if m == cap or (single_m_tile and m < cap):
            return (sg_m, sg_n, atom_n)
    return None


def steps_fit(config_spec: ConfigSpec, config: Mapping[str, object]) -> bool:
    """Whether ``metal_mpp_stage_nibbles=3`` fits *config*'s tile of every
    matmul with a 4-bit operand (``MetalKernelFacts.nibble_matmuls``): a
    SIMD-group grid (:func:`step_grid`) of :data:`STEP_ROWS` rows and
    :data:`STEP_COLUMNS` columns per op, and K blocks of whole
    :data:`STEP_HALF`-code halves, as far as the config's block sizes say; a
    block of the kernel's own fixed size, which the config doesn't hold,
    codegen checks (``mpp_matmul._acc_expr``)."""
    sizes = config.get("block_sizes")
    if not (isinstance(sizes, (list, tuple)) and all(type(v) is int for v in sizes)):
        return True
    # Threads of the config's own lay the tile out over other SIMD groups than
    # num_warps: codegen checks the grid it gets (``mpp_matmul._acc_expr``),
    # while N and K are checked here at any thread count.
    threads = config.get("num_threads")
    own_threads = isinstance(threads, (list, tuple)) and any(threads)
    warps = tile_warps(config_spec, config)
    blocks = config_spec.block_sizes
    tunable = set(blocks.valid_block_ids())

    def size(block_id: int) -> object:
        index = blocks.block_id_to_index(block_id) if block_id in tunable else None
        if index is None or index >= len(sizes):
            return None
        return sizes[index]

    facts = kernel_facts(config_spec)
    extents = facts.nibble_extents or ((None, None, False),) * len(facts.nibble_matmuls)
    for (m, n, k), (m_ext, n_ext, unobs) in zip(
        facts.nibble_matmuls, extents, strict=True
    ):
        rows, columns, codes = size(m), size(n), size(k)
        if isinstance(codes, int) and codes % STEP_HALF:
            return False
        if isinstance(rows, int) and isinstance(columns, int):
            eff_m, eff_n, single_m = step_op_dims(rows, columns, m_ext, n_ext, unobs)
            if eff_n not in STEP_COLUMNS:
                return False
            if (
                not own_threads
                and step_grid(eff_m, eff_n, warps, single_m_tile=single_m) is None
            ):
                return False
        elif isinstance(columns, int):
            eff_n = op_dim(columns, n_ext if unobs else None, 8)
            n_cands = (
                (eff_n, eff_n + 8) if eff_n != columns and eff_n % 16 else (eff_n,)
            )
            if not any(c in STEP_COLUMNS for c in n_cands):
                return False
        elif not own_threads and isinstance(rows, int):
            fits_any = False
            for col in STEP_COLUMNS:
                eff_m, eff_n, single_m = step_op_dims(rows, col, m_ext, n_ext, unobs)
                if step_grid(eff_m, eff_n, warps, single_m_tile=single_m) is not None:
                    fits_any = True
                    break
            if not fits_any:
                return False
    return True


def metal_mpp_stage_buffers(config: Mapping[str, object]) -> int:
    """The config's ``metal_mpp_stage_buffers``, 1 when it has none."""
    value = config.get(METAL_MPP_STAGE_BUFFERS, METAL_MPP_STAGE_BUFFERS_CHOICES[0])
    assert isinstance(value, int)
    return value


def metal_flat_threadgroup(config: Mapping[str, object]) -> bool:
    """The config's ``metal_flat_threadgroup``, False when it has none."""
    return config.get(METAL_FLAT_THREADGROUP, False) is True


def metal_blocked_slices(config: Mapping[str, object]) -> bool:
    """The config's ``metal_blocked_slices``, False when it has none."""
    return config.get(METAL_BLOCKED_SLICES, False) is True


def metal_atomic_combine(config: Mapping[str, object]) -> bool:
    """The config's ``metal_atomic_combine``, False when it has none."""
    return config.get(METAL_ATOMIC_COMBINE, False) is True


def metal_tile_stash(config: Mapping[str, object]) -> bool:
    """The config's ``metal_tile_stash``, False when it has none."""
    return config.get(METAL_TILE_STASH, False) is True


def metal_lane_walk(config: Mapping[str, object]) -> bool:
    """The config's ``metal_lane_walk``, False when it has none."""
    return config.get(METAL_LANE_WALK, False) is True


def lane_walk_blocks(
    config_spec: ConfigSpec, config: Mapping[str, object] | None = None
) -> set[int]:
    """The reduction dims ``metal_lane_walk`` can keep persistent: those a
    ``reduction_loops`` slot may roll, which codegen can walk in lanes
    (``MetalKernelFacts.lane_walk_rows``) and no override keeps persistent
    already (``ReductionLoopSpec.override_persistent``), whose rows are
    wider than the reduction threads that roll them, within
    :data:`LANE_WALK_MAX_LANES` lanes per thread at *config*'s threadgroup
    budget (``num_warps`` SIMD groups, at most a threadgroup), or at a whole
    threadgroup without one.  The budget is the most threads the row can
    take; where the tiles take some of them, codegen walks more lanes, up to
    its own bound (``MetalPersistentReductionStrategy.fold_lanes``)."""
    threads = MAX_THREADS_PER_THREADGROUP
    if config is not None:
        threads = min(threads, SIMD_WIDTH * tile_warps(config_spec, config))
    rollable = config_spec.rollable_reduction_block_ids()
    walkable = kernel_facts(config_spec).lane_walk_rows
    blocks = set()
    for spec in config_spec.reduction_loops:
        threshold, _ = spec._limits(config_spec)
        if (
            spec.block_id in rollable
            and spec.block_id in walkable
            and not spec.override_persistent
            and threshold is not None
            and threshold < spec.size_hint <= LANE_WALK_MAX_LANES * threads
        ):
            blocks.add(spec.block_id)
    return blocks


def lowers_on_fragments(config_spec: ConfigSpec) -> bool:
    """Whether the kernel's matmuls lower on fragments
    (``MetalKernelFacts.fragment_matmuls``)."""
    return kernel_facts(config_spec).fragment_matmuls


#: The row counts of M at which a K held as parts gets fragment seeds
#: (:func:`parts_unseeded`); the top is ``fragment_matmul_heuristic``'s
#: ``MAX_ROWS``, the few-row seeds' bound.
PARTS_SEED_ROWS = range(2, 33)


def parts_unseeded(config_spec: ConfigSpec) -> bool:
    """Whether the kernel's fragment matmuls hold their K as parts
    (``MetalKernelFacts.fragment_k_factor``, two 4-bit codes to a byte) at
    a row count of M outside :data:`PARTS_SEED_ROWS`, over M blocks the
    search tunes, where no fragment seed serves.  At one row the matmul is
    a mat-vec of codes: the scalar lowering decodes each code into its one
    product, and a fragment run's element loops cost the same at any row
    count up to the atom's.  Past 32 rows MPP's threadgroup tiles decode a
    code once for all of a tile's rows, where each SIMD group's fragment run
    decodes its own; its seeds, which then compile, spend a slow kernel's
    tuning budget (``fragment_matmul_heuristic`` gives the measurements).  A
    run sharing its rhs decodes it once for the threadgroup too, and
    ``share_matmul_heuristic`` seeds it there.  A literal M block is the
    kernel's own choice, and its seeds stay.  The search still draws
    fragment configs from ``metal_matmul``."""
    facts = kernel_facts(config_spec)
    if facts.fragment_k_factor == 1 or not facts.fragment_blocks:
        return False
    tunable = set(config_spec.block_sizes.valid_block_ids())
    return all(
        m in tunable
        and config_spec.block_sizes.block_id_lookup(m).size_hint not in PARTS_SEED_ROWS
        for m, _, _ in facts.fragment_blocks
    )


def matmul_choices(config_spec: ConfigSpec) -> tuple[str, ...]:
    """The ``metal_matmul`` values that lower the kernel's matmuls: MPP's,
    fragments' where they apply (:func:`lowers_on_fragments`) and the scalar
    contraction's where the kernel has matmuls."""
    facts = kernel_facts(config_spec)
    return tuple(
        choice
        for choice, applies in zip(
            METAL_MATMUL_CHOICES,
            (True, facts.fragment_matmuls, facts.scalar_matmuls),
            strict=True,
        )
        if applies
    )


class MatmulFallback(RetryPolicy):
    """A config that names no ``metal_matmul`` (the default config, or one
    written before the key was searched) takes the first lowering that
    compiles it, in :func:`matmul_choices`' order: MPP's, fragments' on one
    SIMD group (a fragment config's ``num_warps`` splits its K loops), then
    the scalar contraction's.  ``generate_ast`` generates the kernel again
    under the next one, from the config as given, when a pass whose
    matmuls a cooperative lowering planned raises ``BackendUnsupported``;
    the last one's error propagates, caused by the first's.  A config that
    names a lowering keeps it and fails with its error, as the search's
    drawn configs do: the search draws every lowering itself.  Its default
    config, which leaves the key out, falls back like any other."""

    signals = (BackendUnsupported,)

    def __init__(self) -> None:
        self._first: BaseException | None = None
        self._config: Config | None = None

    @contextlib.contextmanager
    def scope(self) -> Iterator[None]:
        # Each pass plans afresh; a pass that fails before planning leaves
        # no plan and no refusal.
        backend = _metal_backend()
        backend.mpp_plan, backend.mpp_plan_refused = None, False
        yield

    def repair(
        self, signal: BaseException, config: Config, *, caller_graphs: bool
    ) -> Config | None:
        from ..compile_environment import CompileEnvironment

        backend = _metal_backend()
        if caller_graphs or (self._first is None and METAL_MATMUL in config.config):
            return None
        plan, refused = backend.mpp_plan, backend.mpp_plan_refused
        backend.mpp_plan, backend.mpp_plan_refused = None, False
        choices = matmul_choices(CompileEnvironment.current().config_spec)
        current = metal_matmul(config)
        # A pass that failed before planning, or whose matmuls all took the
        # scalar contraction, failed for a reason no other lowering changes.
        planned = refused or (plan is not None and bool(plan.by_matmul))
        if self._first is None:
            if not planned:
                return None
            self._first, self._config = signal, config
        index = choices.index(current) if current in choices else len(choices)
        rest = choices[index + 1 :] if planned else ()
        if not rest:
            if signal is not self._first:
                signal.__cause__ = self._first
            return None
        # From the config as given: a fragment pass's num_warps=1 is its own.
        assert self._config is not None
        fallback = {**self._config.config, METAL_MATMUL: rest[0]}
        if rest[0] == "fragment":
            fallback["num_warps"] = 1
        return Config.from_dict(fallback)


def _metal_backend() -> MetalBackend:
    from ..compile_environment import CompileEnvironment
    from .backend import MetalBackend

    backend = CompileEnvironment.current().backend
    assert isinstance(backend, MetalBackend)
    return backend


def fragment_tiles(config_spec: ConfigSpec, config: Mapping[str, object]) -> bool:
    """Whether a config's tiles run on one SIMD group's 32 threads: a
    fragment config of a kernel whose matmuls lower on fragments, whose
    ``num_warps`` SIMD groups each run the tiles, splitting its K loops
    (:func:`fragment_split`)."""
    return metal_matmul(config) == "fragment" and lowers_on_fragments(config_spec)


def fragment_split(config_spec: ConfigSpec, config: Mapping[str, object]) -> int:
    """The SIMD groups that split each K loop of a kernel's fragment runs
    (``fragment_mma``): a fragment config's ``num_warps`` where the tiles
    take one SIMD group (:func:`fragment_tiles`), else 1.  Each runs the
    tiles on every ``num_warps``-th K tile."""
    if not fragment_tiles(config_spec, config):
        return 1
    return int(cast("int", config.get("num_warps", 1)))


def tile_warps(config_spec: ConfigSpec, config: Mapping[str, object]) -> int:
    """The SIMD groups whose threads a launch lays the tiles out over:
    ``num_warps``, or one where the tiles take one SIMD group
    (:func:`fragment_tiles`)."""
    if fragment_tiles(config_spec, config):
        return 1
    return int(cast("int", config.get("num_warps", DEFAULT_NUM_WARPS)))


def _table_choices(config_spec: ConfigSpec) -> tuple[int, ...]:
    """The ``metal_tabulate_max_entries`` that generate different code for
    the kernel: 0, and each cap that admits a table a smaller one doesn't."""
    sizes = kernel_facts(config_spec).table_sizes
    choices = [0]
    for cap in METAL_TABULATE_CHOICES[1:]:
        if any(choices[-1] < size <= cap for size in sizes):
            choices.append(cap)
    return tuple(choices)


#: The ``num_warps`` of the split fragment seeds: SIMD groups splitting a K
#: loop pay off where few threadgroups run, as a few-row matmul with few
#: output columns has; the search moves it from there.
SPLIT_SEED = 4

#: The ``metal_fragment_row_split`` of the row-split seeds: four or eight
#: SIMD groups hold four or eight times one SIMD group's rows at its
#: registers per lane, as fast attention kernels do (eight over 64 rows ran
#: fastest on a few-row attention and on ``examples/attention.py``,
#: whose search from four alone did not reach it); the search moves them.
ROW_SPLIT_SEEDS = (4, 8)

#: The least tile of the row-split seeds' other matmul blocks where the
#: fragment runs can take the M5's 16x16 atom (``fragment_mma.nax_refusal``):
#: two 16-wide blocks of N, one 32-deep step of K.  The atom takes no
#: smaller tile, and the search steps one knob at a time: from the default
#: tiles and the 8x8 seeds it reached no 16x16-atom config on attention
#: (bf16, 48 heads of 2048 x 128 on a 40-core M5 Max: 9.1 ms at 128 rows
#: over 8 SIMD groups, 32-wide key tiles, q built before the key loop, the
#: query block fastest; 28 ms on the best 8x8 config; torch's SDPA 8.5 ms).
NAX_SEED_TILE = 32

#: The row split of the one 16x16-atom seed that stages its device-view
#: operands, loading each K tile one ahead (``range_num_stages`` 2).  The
#: SIMD groups that load their own elements re-read the tiles every other
#: SIMD group reads, with no load ahead: on bf16 attention (48 heads of
#: S x 128, 40-core M5 Max, held at temperature) that ran 47 TFLOP/s at
#: S = 1024 but 30 at 4096 and 28 at 8192, where torch's SDPA ran 35 and 36;
#: staged with the load ahead over 8 SIMD groups, 45, 37 and 38 (1.05x
#: torch's).  Staged without the load ahead it ran 2x slower, and staged
#: over 4 SIMD groups, slower still at 8192 (347 ms against 174).
NAX_STAGE_SPLIT = 8

#: The ``range_num_stages`` a loop over fragment runs takes: 0 and 1 load
#: each K tile's operands in its iteration, 2 one tile ahead
#: (``fragment_mma.prefetch_loads``).
FRAGMENT_STAGES = (0, 1, 2)


class FragmentNumStagesSpec(RangeNumStagesSpec):
    """``range_num_stages`` of a K loop over fragment runs, with Triton's
    meaning: 2 stages issue the next tile's loads before this tile's work.
    The search tries 0 and 2 (1 is 0's code).  Registered after
    ``CompileEnvironment._pin_range_num_stages_for_aliasing``, it is never
    pinned: a fragment run never loads a tensor the kernel writes from a view
    (the planner stages such a view, and ``check_fragment_group`` refuses a
    staged operand's loads of one), so no load it moves can alias a store."""

    # An enum where Triton's slot is an integer range: 1 would repeat 0.
    # pyrefly: ignore [bad-override]
    def _fragment(self, base: ConfigSpec) -> EnumFragment:
        return EnumFragment((0, 2))

    def _normalize(self, name: str, value: object) -> int:
        value = super()._normalize(name, value)
        if value not in FRAGMENT_STAGES:
            raise InvalidConfig(
                f"{name} must be one of {FRAGMENT_STAGES} on a Metal fragment "
                f"K loop, got {value!r}"
            )
        return value


def fragment_stages(
    config_spec: ConfigSpec, config: Mapping[str, object], block: int
) -> int:
    """The config's ``range_num_stages`` for the loop over ``block``."""
    values = config.get("range_num_stages", [])
    assert isinstance(values, list)
    stages = config_spec.range_num_stages.config_get(values, block, 0)
    assert isinstance(stages, int)
    return stages


def _launch(
    config_spec: ConfigSpec, config: Mapping[str, object], budget: int
) -> tuple[list[int], int, int]:
    """A matmul config's tile sizes per count, the product of its
    literal-size tiles (a fixed ``block_size=``, one thread per element)
    and the threads its counts launch under ``budget``
    (``thread_counts.launch_threads``)."""
    facts = kernel_facts(config_spec)
    spec = config_spec.num_threads
    blocks = config["block_sizes"]
    threads = config.get("num_threads", [0] * len(spec))
    assert isinstance(blocks, list) and isinstance(threads, list)
    # A tile over a size-1 dimension runs on one thread.
    sizes = [
        1
        if item.size_hint == 1
        else int(config_spec.block_sizes.config_get(blocks, item.block_ids[0], 1))
        for item in spec
    ]
    # Literal-size tiles take their threads first, one per element.
    literal = math.prod(facts.literal_threads)
    launch = literal * math.prod(
        launch_threads(
            [[spec.block_id_to_index(b) for b in loop] for loop in facts.thread_loops],
            sizes,
            threads,
            budget,
            fixed=facts.literal_threads,
            to_one={spec.block_id_to_index(b) for b in facts.reduced_after_loop},
        )
    )
    return sizes, literal, launch


def mpp_one_simdgroup(config_spec: ConfigSpec, config: Mapping[str, object]) -> bool:
    """Whether an MPP config's counts, all explicit, launch one SIMD group:
    a launch ``num_warps`` doesn't change, whose ``num_warps`` SIMD groups
    split the register runs' K loops (``mpp_registers.register_split``)."""
    threads = config.get("num_threads")
    if (
        metal_matmul(config) != "mpp"
        or not isinstance(threads, list)
        or len(threads) != len(config_spec.num_threads)
        or not all(isinstance(t, int) and t > 0 for t in threads)
    ):
        return False
    return _launch(config_spec, config, MAX_THREADS_PER_THREADGROUP)[2] == SIMD_WIDTH


def fit_threads(config_spec: ConfigSpec, config: dict[str, object]) -> None:
    """Give a matmul config a threadgroup its matmuls run on: tiles over
    exactly one SIMD group for a fragment run, which each of the
    ``num_warps`` SIMD groups splitting its K loop runs, whole SIMD groups
    and at most ``MAX_THREADS_PER_THREADGROUP`` for MPP's cooperative ops
    (``mpp_matmul.check_mpp_launch``).

    ``num_warps`` alone doesn't give it: ``num_threads`` sets the
    threadgroup (``thread_counts.launch_threads``), so the search's
    ``[0, 0, 4]`` under one SIMD group launches 128 threads, ``[16, 32, 8]``
    2048 under any ``num_warps``, and ``[2, 2, 1]`` 4.  A config whose counts
    launch a threadgroup its matmuls take keeps them.  Another's are made
    explicit, each at most its block, and fitted to the budget,
    ``min(1024, 32 * num_warps)`` (32 for a fragment run): its explicit
    counts kept (the widest halved while they pass the budget), the auto
    ones filling what is left in block order, and the smallest count below
    its block grown while the threadgroup falls short.  All explicit, the
    counts launch as given.  A config with every count on auto, as the
    default config has, is left as it is.  Literal-size tiles (a fixed
    ``block_size=``) have no count and take one thread per element first;
    the counts fit what they leave.

    K tiles past ``MAX_STEPS`` are left as they are: codegen refuses them,
    which costs a codegen rather than a compile.  So is a wide MPP tile at
    too few SIMD groups, which needs ``num_warps`` raised."""
    if metal_matmul(config) == "scalar":
        # The scalar contraction runs on any threadgroup.
        return
    spec = config_spec.num_threads
    # Normalization leaves out counts that are all auto.
    threads = config.get("num_threads", [0] * len(spec))
    assert isinstance(threads, list)
    if not any(t > 0 for t in threads):
        # Every count on auto, as in the default config: left as it is.
        return
    budget = min(
        MAX_THREADS_PER_THREADGROUP, SIMD_WIDTH * tile_warps(config_spec, config)
    )
    sizes, literal, launch = _launch(config_spec, config, budget)
    if metal_matmul(config) == "fragment":
        if launch == SIMD_WIDTH:
            return
    elif launch % SIMD_WIDTH == 0 and launch <= MAX_THREADS_PER_THREADGROUP:
        return
    if budget % literal:
        # No counts fit beside the literal tiles; codegen says why.
        return
    budget //= literal
    counts = [
        _largest_divisor_at_most(b, t) if t > 0 else 0
        for t, b in zip(threads, sizes, strict=True)
    ]
    while math.prod(c for c in counts if c) > budget:
        widest = max(range(len(counts)), key=counts.__getitem__)
        counts[widest] = _largest_divisor_at_most(sizes[widest], counts[widest] - 1)
    left = budget // math.prod(c for c in counts if c)
    for i, size in enumerate(sizes):
        if not counts[i]:
            counts[i] = _largest_divisor_at_most(size, left)
            left //= counts[i]
    full: set[int] = set()
    while (total := math.prod(counts)) < budget:
        room = [i for i in range(len(counts)) if counts[i] < sizes[i] and i not in full]
        if not room:
            break
        smallest = min(room, key=counts.__getitem__)
        grown = _largest_divisor_at_most(
            sizes[smallest], counts[smallest] * min(2, budget // total)
        )
        if grown == counts[smallest]:
            full.add(smallest)
        counts[smallest] = grown
    config["num_threads"] = counts


def fits_row_split(
    facts: MetalKernelFacts, block: int, split: int, share: bool = False
) -> bool:
    """Whether ``split`` SIMD groups each take whole 8-row fragments of the
    grid rows an op over a row block of ``block`` holds
    (``fragment_mma.fragment_grid``): the block cut to the row block's
    extent (:func:`op_dim`), not the block itself; under
    ``metal_fragment_share`` (``share``), whole 16-row blocks of M
    (``fragment_share_rows``), which the 16x16 atom a shared run takes needs
    (``fragment_mma.nax_refusal``)."""
    if share:
        assert facts.fragment_share_rows is not None
        rows = op_dim(block, facts.fragment_share_rows[1], 16) // 16
    else:
        rows = op_dim(block, facts.fragment_row_extent) // 8
    return rows > 0 and rows % split == 0


def rows_fastest(config_spec: ConfigSpec, block: int) -> list[list[int]] | None:
    """The default ``loop_orders`` with ``block``'s dim of its loop first,
    the dim its tiles' program ids run fastest over, or None when no
    searched loop order holds it."""
    orders = [[*range(len(item.block_ids))] for item in config_spec.loop_orders]
    for order, item in zip(orders, config_spec.loop_orders, strict=True):
        if block in item.block_ids:
            first = item.block_ids.index(block)
            order.remove(first)
            order.insert(0, first)
            return orders
    return None


def _fit_row_split(config_spec: ConfigSpec, config: dict[str, object]) -> None:
    """Lower a searched config's ``metal_fragment_row_split`` to the most
    SIMD groups that take whole 8-row fragments of its rows
    (:func:`fits_row_split`), dropping it at 1, so the search's mutations of
    the block or the split don't land on configs codegen refuses."""
    facts = kernel_facts(config_spec)
    block_id = facts.fragment_row_block
    share = metal_fragment_share(config) and facts.fragment_share_rows is not None
    if share:
        # The rows a shared rhs's groups split (``fragment_mma.can_share``).
        assert facts.fragment_share_rows is not None
        block_id = facts.fragment_share_rows[0]
    split = config.get(METAL_FRAGMENT_ROW_SPLIT)
    blocks = config.get("block_sizes")
    if (
        block_id is None
        or block_id not in config_spec.block_sizes.valid_block_ids()
        or not isinstance(split, int)
        or not isinstance(blocks, list)
    ):
        # No row block, or a literal-size one, which codegen checks.
        return
    size = int(cast("int", config_spec.block_sizes.config_get(blocks, block_id, 1)))
    fits = [
        w
        for w in METAL_FRAGMENT_ROW_SPLIT_CHOICES
        if w <= split and fits_row_split(facts, size, w, share)
    ]
    best = max(fits, default=1)
    if share and best == 1:
        # No split leaves each SIMD group whole 16-row blocks of M: unshared,
        # the rows lie over the other block again.
        config.pop(METAL_FRAGMENT_SHARE, None)
        _fit_row_split(config_spec, config)
    elif best == 1:
        config.pop(METAL_FRAGMENT_ROW_SPLIT, None)
    else:
        config[METAL_FRAGMENT_ROW_SPLIT] = best


def _fit_share(config_spec: ConfigSpec, config: dict[str, object]) -> None:
    """Drop a searched config's ``metal_fragment_share`` where codegen would
    refuse it, before :func:`_fit_row_split` fits the split to the rows it
    leaves: without a row split, where not every matmul can share, or off
    the 16x16 atom (``fragment_mma.nax_refusal``): the GPU's or the
    operands', or a matmul's N tile not whole 16-column blocks or its K
    tile one the atom refuses (``fragment_mma.k_tile_refusal``, in the op's
    K positions: the matmul's ``k_factor`` per index of a K held as parts;
    a ``:`` K's, ``fragment_share_rows`` checks)."""
    # fragment_mma imports this module.
    from .fragment_mma import ATOM_NAX
    from .fragment_mma import k_tile_refusal

    facts = kernel_facts(config_spec)
    if not metal_fragment_share(config):
        return
    blocks = config.get("block_sizes")
    valid = config_spec.block_sizes.valid_block_ids()

    def size(block: int) -> int | None:
        if block not in valid or not isinstance(blocks, list):
            return None
        return int(cast("int", config_spec.block_sizes.config_get(blocks, block, 1)))

    tiles = [
        (size(n), None if k is None else size(k), factor)
        for n, k, factor in facts.fragment_share_tiles
    ]
    if (
        metal_fragment_row_split(config) == 1
        or not facts.fragment_nax
        or facts.fragment_share_rows is None
        or any(n is not None and n % 16 for n, _, _ in tiles)
        or any(
            k is not None and k_tile_refusal(k * factor, ATOM_NAX)
            for _, k, factor in tiles
        )
    ):
        config.pop(METAL_FRAGMENT_SHARE, None)


def _fit_stages(config_spec: ConfigSpec, config: dict[str, object]) -> None:
    """Lower a searched config's 2 stages to 0 on the K loops that load a
    tile ahead only through their tile copies
    (``MetalKernelFacts.tile_pipelined_loops``) when it stages nothing, so
    the search's draws of the slots and ``metal_fragment_stage`` don't land
    on configs codegen refuses."""
    loops = kernel_facts(config_spec).tile_pipelined_loops
    stages = config.get("range_num_stages")
    if not loops or metal_fragment_stage(config) or not isinstance(stages, list):
        return
    for block in loops:
        index = config_spec.range_num_stages.block_id_to_index(block)
        if stages[index] >= 2:
            stages[index] = 0


def _fit_mpp_tiles(config_spec: ConfigSpec, config: dict[str, object]) -> None:
    """Raise an MPP config's N block (else its M block) to 16 where a
    matmul's M and N would both be under 16, which ``matmul2d`` refuses
    (``mpp_matmul``'s tile check).  The search's floor of 8
    (``MetalBackend.min_dot_search_size``), which the fragment and scalar
    lowerings take, draws such tiles; a provided config with them compiled
    under the floor of 16, which raised both blocks, and compiles still.  A
    block past its loop's extent counts as its block; the op cuts it and
    pads the other dim (``mpp_matmul.op_dims``).  A dim whose tile the
    config doesn't say (a block of the kernel's own fixed size) counts as
    under 16."""
    blocks = config.get("block_sizes")
    if metal_matmul(config) != "mpp" or not isinstance(blocks, list):
        return
    sizes = config_spec.block_sizes
    valid = set(sizes.valid_block_ids())

    def dim(block: int | None, static: int | None) -> int | None:
        """The matmul dim's tile: a searched block's size, a whole dim's
        extent, None when unknown here (a block of the kernel's own fixed
        size, which the config doesn't hold, or a dynamic extent)."""
        if block is None:
            return static
        if block in valid:
            return int(cast("int", sizes.config_get(blocks, block, 1)))
        return None

    for fact in config_spec.matmul_facts:
        dims = (
            dim(fact.m_block_id, fact.static_m),
            dim(fact.n_block_id, fact.static_n),
        )
        if any(d is not None and d >= 16 for d in dims):
            continue
        # Both under 16, as far as the config says: raise a searched block,
        # as the floor of 16 did.
        for block in (fact.n_block_id, fact.m_block_id):
            if (
                block is not None
                and block in valid
                and int(cast("int", sizes.config_get(blocks, block, 1))) < 16
                and sizes.block_id_lookup(block)._fragment(config_spec).high >= 16
            ):
                blocks[sizes.block_id_to_index(block)] = 16
                break


def floored(config_spec: ConfigSpec, config: Mapping[str, object]) -> Config | None:
    """``config`` with every block under its default's floor raised to it
    (``BlockSizeSpec.default_floor``: a matmul's M and N, which the search
    takes down to 8, ``MetalBackend.min_dot_search_size``), or None where
    no block is under: the tiles the floor of 16 gave the config."""
    blocks = config.get("block_sizes")
    if not isinstance(blocks, list):
        return None
    raised = list(blocks)
    for index, spec in enumerate(config_spec.block_sizes):
        size = raised[index] if index < len(raised) else None
        if isinstance(size, int) and size < spec.default_floor:
            raised[index] = spec.default_floor
    if raised == blocks:
        return None
    return Config.from_dict({**config, "block_sizes": raised})


def _keep_floor_steps(config_spec: ConfigSpec, config: dict[str, object]) -> None:
    """Give a provided config whose 4-bit MPP steps (:func:`steps_fit`)
    don't fit its blocks under their default's floor the floor's blocks
    (:func:`floored`) where the steps fit them: under the floor of 16 the
    config had them, and compiled.  The search's own draws stage the codes
    whole instead (``MetalSearchSurface.normalize_after_sequences``); a
    refusal codegen finds is retried at the floor (``MetalRetry``)."""
    if metal_mpp_stage_nibbles(config) != 3 or steps_fit(config_spec, config):
        return
    raised = floored(config_spec, config)
    if raised is not None and steps_fit(config_spec, raised.config):
        config["block_sizes"] = raised.config["block_sizes"]


class MetalSearchSurface(BackendSearchSurface):
    config_keys = frozenset(
        {
            METAL_MATMUL,
            METAL_TABULATE,
            METAL_FRAGMENT_HOIST,
            METAL_FRAGMENT_ROW_SPLIT,
            METAL_FRAGMENT_STAGE,
            METAL_FRAGMENT_SHARE,
            METAL_FRAGMENT_NATIVE_DTYPE,
            METAL_BARRIER,
            METAL_LANE_WALK,
            METAL_MPP_STAGE_NIBBLES,
            METAL_MPP_STAGE_BUFFERS,
            METAL_FLAT_THREADGROUP,
            METAL_BLOCKED_SLICES,
            METAL_ATOMIC_COMBINE,
            METAL_TILE_STASH,
        }
    )

    def extra_fields(self, config_spec: ConfigSpec) -> dict[str, ConfigSpecFragment]:
        """``metal_matmul`` where more than one lowering applies
        (:func:`matmul_choices`); ``metal_tabulate_max_entries`` where the
        kernel's fragment elements would read a table;
        ``metal_fragment_hoist`` where a fragment operand is invariant in its
        loop; ``metal_fragment_row_split`` where SIMD groups can split the
        fragment grids' rows; ``metal_fragment_stage`` where a fragment
        operand is a device view a threadgroup tile can hold;
        ``metal_fragment_share`` where every matmul's computed rhs can be
        shared on the 16x16 atom; ``metal_fragment_native_dtype`` where a
        non-chained fragment matmul's operands share float16 or bfloat16;
        ``metal_barrier`` where an
        ``hl.barrier()`` separates two roots; ``metal_lane_walk`` where
        a reduction's row is wider than its threads and narrow enough to
        walk in lanes (:func:`lane_walk_blocks`); ``metal_blocked_slices``
        where a reduction dim may be walked in lanes; ``metal_atomic_combine``
        where the kernel has atomic adds; ``metal_tile_stash`` where a row
        grid of static shapes walks one extent in sibling tile loops; and
        ``metal_mpp_stage_nibbles`` and ``metal_flat_threadgroup`` where an
        MPP matmul's operand is the 4-bit view of signed codes beside an int8
        operand."""
        fields: dict[str, ConfigSpecFragment] = {}
        if kernel_facts(config_spec).tile_barrier:
            fields[METAL_BARRIER] = EnumFragment(METAL_BARRIER_CHOICES)
        if lane_walk_blocks(config_spec):
            fields[METAL_LANE_WALK] = EnumFragment((False, True))
        if kernel_facts(config_spec).slice_reductions:
            fields[METAL_BLOCKED_SLICES] = EnumFragment((False, True))
        if kernel_facts(config_spec).atomic_adds:
            # The first choice is the default.
            on = kernel_facts(config_spec).atomic_collisions
            fields[METAL_ATOMIC_COMBINE] = EnumFragment((on, not on))
        if kernel_facts(config_spec).tile_stash:
            fields[METAL_TILE_STASH] = EnumFragment((False, True))
        if kernel_facts(config_spec).nibble_matmuls:
            fields[METAL_MPP_STAGE_NIBBLES] = EnumFragment(_nibble_choices(config_spec))
            fields[METAL_MPP_STAGE_BUFFERS] = EnumFragment(
                METAL_MPP_STAGE_BUFFERS_CHOICES
            )
            fields[METAL_FLAT_THREADGROUP] = EnumFragment((False, True))
        choices = matmul_choices(config_spec)
        if len(choices) == 1:
            return fields
        fields[METAL_MATMUL] = EnumFragment(choices)
        if not lowers_on_fragments(config_spec):
            return fields
        if len(tables := _table_choices(config_spec)) > 1:
            fields[METAL_TABULATE] = EnumFragment(tables)
        if kernel_facts(config_spec).fragment_hoists:
            fields[METAL_FRAGMENT_HOIST] = EnumFragment((False, True))
        if kernel_facts(config_spec).fragment_row_block is not None:
            fields[METAL_FRAGMENT_ROW_SPLIT] = EnumFragment(
                METAL_FRAGMENT_ROW_SPLIT_CHOICES
            )
        if kernel_facts(config_spec).fragment_staging:
            fields[METAL_FRAGMENT_STAGE] = EnumFragment((False, True))
        facts = kernel_facts(config_spec)
        if (
            facts.fragment_sharing
            and facts.fragment_nax
            and facts.fragment_share_rows
            and facts.fragment_row_block is not None
        ):
            # On the 16x16 atom only (``fragment_mma._share_tile``), and where
            # SIMD groups can split the rows.
            fields[METAL_FRAGMENT_SHARE] = EnumFragment((False, True))
        if facts.fragment_native_dtype:
            fields[METAL_FRAGMENT_NATIVE_DTYPE] = EnumFragment((False, True))
        return fields

    def flatten_missing_field_default(
        self, config_spec: ConfigSpec, key: str, config: dict[str, object]
    ) -> tuple[bool, object]:
        """A config without ``metal_atomic_combine`` adds lane by lane,
        whatever the field's default."""
        if key == METAL_ATOMIC_COMBINE:
            return True, False
        return super().flatten_missing_field_default(config_spec, key, config)

    def trim_reference_config(self, config_spec: ConfigSpec, config: Config) -> None:
        """The default config leaves ``metal_matmul``, ``metal_barrier``,
        ``metal_tabulate_max_entries``, ``metal_lane_walk``,
        ``metal_mpp_stage_nibbles``, ``metal_flat_threadgroup``,
        ``metal_blocked_slices``, an off ``metal_atomic_combine``,
        ``metal_tile_stash`` and unstaged ``range_num_stages`` out, as before
        they were searched: a config without them means MPP, a per-tile
        barrier where one applies, no tables, rolled wide rows, 4-bit views
        read in place, the layout's own threadgroup, strided slice lanes, a
        lane's own atomic adds, tile loops that load again and no
        prefetch."""
        if not metal_lane_walk(config.config):
            config.config.pop(METAL_LANE_WALK, None)
        if not metal_blocked_slices(config.config):
            config.config.pop(METAL_BLOCKED_SLICES, None)
        if not metal_atomic_combine(config.config):
            config.config.pop(METAL_ATOMIC_COMBINE, None)
        if not metal_tile_stash(config.config):
            config.config.pop(METAL_TILE_STASH, None)
        if metal_mpp_stage_nibbles(config.config) == 0:
            config.config.pop(METAL_MPP_STAGE_NIBBLES, None)
        if metal_mpp_stage_buffers(config.config) == 1:
            config.config.pop(METAL_MPP_STAGE_BUFFERS, None)
        if not metal_flat_threadgroup(config.config):
            config.config.pop(METAL_FLAT_THREADGROUP, None)
        if metal_matmul(config.config) == METAL_MATMUL_CHOICES[0]:
            config.config.pop(METAL_MATMUL, None)
        if metal_barrier(config.config) == METAL_BARRIER_CHOICES[0]:
            config.config.pop(METAL_BARRIER, None)
        if metal_tabulate_max_entries(config.config) == 0:
            config.config.pop(METAL_TABULATE, None)
        if not metal_fragment_hoist(config.config):
            config.config.pop(METAL_FRAGMENT_HOIST, None)
        if metal_fragment_row_split(config.config) == 1:
            config.config.pop(METAL_FRAGMENT_ROW_SPLIT, None)
        if not metal_fragment_stage(config.config):
            config.config.pop(METAL_FRAGMENT_STAGE, None)
        if not metal_fragment_share(config.config):
            config.config.pop(METAL_FRAGMENT_SHARE, None)
        if not metal_fragment_native_dtype(config.config):
            config.config.pop(METAL_FRAGMENT_NATIVE_DTYPE, None)
        stages = config.config.get("range_num_stages", [])
        assert isinstance(stages, list)
        if not any(stages):
            config.config.pop("range_num_stages", None)

    def _featured_fragment_seeds(self, config_spec: ConfigSpec) -> list[Config]:
        """Seeds splitting the grid rows over each of ROW_SPLIT_SEEDS SIMD
        groups (largest first), the row block raised to a fragment row each
        at least, that take whole fragments of its rows
        (:func:`fits_row_split`), else, where none does or the kernel has no
        row block, one on one SIMD group where an operand stages; each
        staging device-view operands, loading their tiles a tile ahead and
        building invariant ones before their loops, each where it can.

        Where the runs can take the M5's 16x16 atom (``fragment_nax``), each
        row-split seed is one the atom takes instead, where the rows give
        each SIMD group 16: a 16-row block for each, the matmuls' other
        blocks :data:`NAX_SEED_TILE` at least, invariant operands built
        before their loops, and the row block's loop dim fastest, so
        neighbouring threadgroups read the same tiles of the other operands
        (attention's k and v; 11.2 ms with the batch-head dim fastest).
        Device-view operands stage (:data:`NAX_STAGE_SPLIT`) only on the
        most SIMD groups and where a K loop loads a tile ahead; elsewhere
        each lane loads its own elements."""
        seeds: list[Config] = []
        facts = kernel_facts(config_spec)
        slots = len(config_spec.range_num_stages)
        spec = config_spec.block_sizes
        block = facts.fragment_row_block
        tunable = spec.valid_block_ids()
        nax_kernel = facts.fragment_nax and block is not None and block in tunable
        # Each seed's row split, block sizes (None: the default's) and
        # whether the 16x16 atom takes it.
        splits: list[tuple[int, list[int] | None, bool]] = []
        if block is not None:
            for row_split in ROW_SPLIT_SEEDS[::-1]:
                if block not in tunable:
                    # A literal-size tile (a fixed ``block_size=``) has no
                    # block to raise; codegen checks its rows.
                    splits.append((row_split, None, False))
                    continue
                index = spec.block_id_to_index(block)
                # The 16x16 atom's seed first, else (rows too few for 16
                # a SIMD group) the 8x8 atom's.
                for nax in (True, False) if nax_kernel else (False,):
                    blocks = list(
                        cast("list[int]", config_spec.default_config()["block_sizes"])
                    )
                    blocks[index] = max(blocks[index], (16 if nax else 8) * row_split)
                    rows = op_dim(blocks[index], facts.fragment_row_extent)
                    if nax:
                        if rows % (16 * row_split):
                            continue
                        for other in {b for g in facts.fragment_blocks for b in g}:
                            if other != block and other in tunable:
                                at = spec.block_id_to_index(other)
                                blocks[at] = max(blocks[at], NAX_SEED_TILE)
                    if fits_row_split(facts, blocks[index], row_split):
                        splits.append((row_split, blocks, nax))
                        break
        if not splits and facts.fragment_staging:
            splits.append((1, None, False))
        for row_split, blocks, nax in splits:
            seed = Config(metal_matmul="fragment", num_warps=1)
            if row_split > 1:
                seed.config[METAL_FRAGMENT_ROW_SPLIT] = row_split
            if blocks is not None:
                seed.config["block_sizes"] = blocks
            if facts.fragment_staging and (
                not nax or (slots and row_split == NAX_STAGE_SPLIT)
            ):
                seed.config[METAL_FRAGMENT_STAGE] = True
                if slots:
                    seed.config["range_num_stages"] = [2] * slots
            if facts.fragment_hoists:
                seed.config[METAL_FRAGMENT_HOIST] = True
            if nax:
                assert block is not None
                orders = rows_fastest(config_spec, block)
                if orders is not None:
                    seed.config["loop_orders"] = orders
            seeds.append(seed)
        return seeds

    def seed_configs(self, config_spec: ConfigSpec) -> list[Config]:
        """Fragment configs in the initial population beside MPP's default,
        one per table cap that changes the code (the key left out at 0), each
        with and without loading its K loops' operands a tile ahead where it
        can (``range_num_stages`` slots), on one SIMD group per threadgroup
        and, where its K loops split, on :data:`SPLIT_SEED` SIMD groups
        splitting them, plus ``metal_fragment_native_dtype=True`` seeds on
        non-NAX kernels with matching 16-bit fragment operands.  The scalar
        contraction needs no seed: the search
        draws it from ``metal_matmul`` as it draws the others.

        A slow kernel's budget can cut the initial population after a few
        configs, so each lowering's strongest guess comes first: the seed that
        turns on every fragment feature the kernel takes (the largest row
        split, with staging and hoisting), then MPP's default, then the other
        fragment seeds.  Listed last, the featured seeds went unmeasured on
        attention at 8192 keys (1258 ms against the 2295 ms the cut kept), and
        MPP's default, which the search adds after every seed, on a grouped
        GEMM of 8192-square groups.

        A K held as parts gets fragment seeds at 2 to 32 rows of a tunable M
        block only (:func:`parts_unseeded`).

        Last, a kernel with a row ``metal_lane_walk`` can keep persistent
        gets the default config with those rows walked in lanes on a whole
        threadgroup (:meth:`_lane_walk_seed`)."""
        lane_walk = self._lane_walk_seed(config_spec)
        if not lowers_on_fragments(config_spec) or parts_unseeded(config_spec):
            return lane_walk
        featured = self._featured_fragment_seeds(config_spec)
        # MPP's default: the default config, which leaves ``metal_matmul`` out.
        default = config_spec.default_config()
        seeds = [*featured[:1], default, *featured[1:]]
        slots = len(config_spec.range_num_stages)
        splits = (1, SPLIT_SEED) if kernel_facts(config_spec).fragment_splits else (1,)
        for num_warps in splits:
            for cap in _table_choices(config_spec):
                for stages in (0, 2) if slots else (0,):
                    seed = Config(metal_matmul="fragment", num_warps=num_warps)
                    if cap:
                        seed.config[METAL_TABULATE] = cap
                    if stages:
                        seed.config["range_num_stages"] = [stages] * slots
                    seeds.append(seed)
        facts = kernel_facts(config_spec)
        if facts.fragment_hoists:
            # One seed building its invariant operands before their loops.
            seeds.append(
                Config(metal_matmul="fragment", num_warps=1, metal_fragment_hoist=True)
            )
        if facts.fragment_native_dtype and not facts.fragment_nax:
            for num_warps in splits:
                seeds.append(
                    Config(
                        metal_matmul="fragment",
                        num_warps=num_warps,
                        metal_fragment_native_dtype=True,
                    )
                )
        return [*seeds, *lane_walk]

    def _lane_walk_seed(self, config_spec: ConfigSpec) -> list[Config]:
        """The default config with the rows ``metal_lane_walk`` can keep
        persistent walked in lanes on a whole threadgroup, the fewest lanes
        per thread, where the kernel has such a row; else none."""
        blocks = lane_walk_blocks(config_spec)
        if not blocks:
            return []
        seed = config_spec.default_config()
        loops = seed.config.get("reduction_loops")
        assert isinstance(loops, list)
        seed.config["reduction_loops"] = [
            None if spec.block_id in blocks else loop
            for spec, loop in zip(config_spec.reduction_loops, loops, strict=False)
        ]
        seed.config["num_warps"] = MAX_THREADS_PER_THREADGROUP // SIMD_WIDTH
        seed.config[METAL_LANE_WALK] = True
        return [seed]

    def keeps_wide_persistent_reduction(
        self, config_spec: ConfigSpec, config: Mapping[str, object], block_id: int
    ) -> bool:
        # ``metal_lane_walk`` keeps the rows of lane_walk_blocks persistent;
        # every other row wider than its threads rolls, as before the key.
        return metal_lane_walk(config) and block_id in lane_walk_blocks(
            config_spec, config
        )

    def normalize_after_sequences(
        self, config_spec: ConfigSpec, config: dict[str, object], *, fix_invalid: bool
    ) -> None:
        super().normalize_after_sequences(config_spec, config, fix_invalid=fix_invalid)
        if not fix_invalid:
            _keep_floor_steps(config_spec, config)
        if metal_mpp_stage_nibbles(config) == 3 and not steps_fit(config_spec, config):
            # Stepping K over the tile takes each SIMD group's 16 rows; any
            # other tile stages the codes as int8 for the whole threadgroup's
            # op.
            if not fix_invalid:
                raise InvalidConfig(
                    f"{METAL_MPP_STAGE_NIBBLES}=3 needs {STEP_ROWS} rows of each "
                    f"4-bit matmul's tile per SIMD group, {STEP_COLUMNS} columns "
                    f"and K blocks of whole {STEP_HALF}-code halves"
                )
            config[METAL_MPP_STAGE_NIBBLES] = 1

    def normalize_knobs(
        self, config_spec: ConfigSpec, config: dict[str, object], *, fix_invalid: bool
    ) -> None:
        for key, choices in (
            (METAL_MATMUL, METAL_MATMUL_CHOICES),
            (METAL_BARRIER, METAL_BARRIER_CHOICES),
            (METAL_TABULATE, METAL_TABULATE_CHOICES),
            (METAL_FRAGMENT_ROW_SPLIT, METAL_FRAGMENT_ROW_SPLIT_CHOICES),
            (METAL_MPP_STAGE_NIBBLES, METAL_MPP_STAGE_NIBBLES_CHOICES),
            (METAL_MPP_STAGE_BUFFERS, METAL_MPP_STAGE_BUFFERS_CHOICES),
        ):
            if key not in config:
                continue
            value = config[key]
            # By type too: 16.0 == 16, and False == 0.
            if value in choices and type(value) is type(choices[0]):
                continue
            if not fix_invalid:
                raise InvalidConfig(
                    f"{key} must be one of {choices}, got {config[key]!r}"
                )
            del config[key]
        for key in (
            METAL_FRAGMENT_HOIST,
            METAL_FRAGMENT_STAGE,
            METAL_FRAGMENT_SHARE,
            METAL_FRAGMENT_NATIVE_DTYPE,
            METAL_LANE_WALK,
            METAL_FLAT_THREADGROUP,
            METAL_BLOCKED_SLICES,
            METAL_ATOMIC_COMBINE,
            METAL_TILE_STASH,
        ):
            value = config.get(key)
            if value is not None and not isinstance(value, bool):
                if not fix_invalid:
                    raise InvalidConfig(f"{key} must be a bool, got {value!r}")
                del config[key]
        # Only atomic adds combine: elsewhere the key changes nothing.
        if not kernel_facts(config_spec).atomic_adds:
            config.pop(METAL_ATOMIC_COMBINE, None)
        # MPP's own ops stage 4-bit views, and only staged views alternate
        # tiles: a config without them drops the keys, so it renders and
        # caches as one that never named them.
        if metal_matmul(config) != "mpp":
            config.pop(METAL_MPP_STAGE_NIBBLES, None)
        elif (
            kernel_facts(config_spec).nibble_centered
            and config.get(METAL_MPP_STAGE_NIBBLES) == 2
        ):
            if fix_invalid:
                config[METAL_MPP_STAGE_NIBBLES] = 1
            elif config.get(METAL_MATMUL) == "mpp":
                raise InvalidConfig(
                    f"{METAL_MPP_STAGE_NIBBLES} must be one of "
                    f"{METAL_MPP_STAGE_NIBBLES_CENTERED_CHOICES} for centered "
                    "4-bit codes, got 2"
                )
        if not metal_mpp_stage_nibbles(config):
            config.pop(METAL_MPP_STAGE_BUFFERS, None)
        if metal_matmul(config) != "fragment":
            # Tables are read, operands hoisted and rows split by fragment
            # runs only.
            config.pop(METAL_TABULATE, None)
            config.pop(METAL_FRAGMENT_HOIST, None)
            config.pop(METAL_FRAGMENT_ROW_SPLIT, None)
            config.pop(METAL_FRAGMENT_STAGE, None)
            config.pop(METAL_FRAGMENT_SHARE, None)
            config.pop(METAL_FRAGMENT_NATIVE_DTYPE, None)
        if metal_matmul(config) == "fragment" and (
            "num_warps" not in config
            or (fix_invalid and not kernel_facts(config_spec).fragment_splits)
        ):
            # A fragment config's num_warps is the SIMD groups that split
            # its K loops (``fragment_split``).  One that leaves it out gets
            # 1, as fragment configs ran before K loops split, rather than
            # the default.  Where the K loops can't split
            # (``operand_elements.split_refusal``) the search's fragment configs
            # take 1, and a config setting another value fails, saying why.
            config["num_warps"] = 1
        if fix_invalid and config.get("num_warps", 1) != 1:
            # SIMD groups split the rows or the K loops, not both
            # (``fragment_mma.row_split_refusal``), and a split K loop stages
            # nothing: the search's configs keep the K split, and a user's
            # config fails, saying why.
            config.pop(METAL_FRAGMENT_ROW_SPLIT, None)
            config.pop(METAL_FRAGMENT_STAGE, None)
            config.pop(METAL_FRAGMENT_SHARE, None)

    def normalize_before_sequences(
        self, config_spec: ConfigSpec, config: dict[str, object], *, fix_invalid: bool
    ) -> None:
        """Metal reads ``range_num_stages`` on fragment runs only, one entry
        per K loop that can load a tile ahead.  Before it took the key, a
        Metal config's ``range_num_stages`` (a Triton config's per-loop
        stages, pasted or cached) was dropped as a key of another backend; a
        config that doesn't lower on fragments still drops it, so it keeps
        loading whatever its length and values.  A fragment config, new with
        the key, must give one entry per such loop: the search's repairs
        drop a wrong length, and a user's config is refused."""
        stages = config.get("range_num_stages")
        if stages is None:
            return
        if metal_matmul(config) != "fragment":
            del config["range_num_stages"]
            return
        slots = len(config_spec.range_num_stages)
        if isinstance(stages, list) and len(stages) == slots:
            return
        if not fix_invalid:
            raise InvalidConfig(
                f"range_num_stages must have one entry per Metal fragment K loop "
                f"that can load a tile ahead ({slots}), got {stages!r}"
            )
        del config["range_num_stages"]

    def normalize_finalize(
        self,
        config_spec: ConfigSpec,
        config: dict[str, object],
        *,
        fix_invalid: bool,
        provided_keys: set[str],
    ) -> None:
        if not config_spec.range_num_stages:
            # A kernel without fragment K loops keeps its configs as they
            # were before Metal took the key: the sequence pass gives it an
            # empty range_num_stages, which this drops.
            config.pop("range_num_stages", None)
        if METAL_LANE_WALK in config and not _walks_lanes(config_spec, config):
            # The key changes nothing where no row it keeps holds a None:
            # one config, not two, per rolled form.
            del config[METAL_LANE_WALK]
        if METAL_BLOCKED_SLICES in config and not _deals_slices(config_spec, config):
            # No reduction dim stays persistent to deal: the key changes
            # nothing, so one config, not two.
            del config[METAL_BLOCKED_SLICES]
        _fit_mpp_tiles(config_spec, config)
        if fix_invalid:
            _fit_share(config_spec, config)
            _fit_row_split(config_spec, config)
            _fit_stages(config_spec, config)
        if fix_invalid and kernel_facts(config_spec).thread_loops:
            fit_threads(config_spec, config)
        if (
            "num_warps" not in provided_keys
            and kernel_facts(config_spec).register_splits
            and mpp_one_simdgroup(config_spec, config)
        ):
            # An MPP config whose counts launch one SIMD group splits its
            # register runs' K loops over its num_warps SIMD groups
            # (``mpp_registers.register_split``), where the kernel lets them
            # split and nothing else of the launch draws on num_warps
            # (``register_splits``).  One that leaves num_warps out gets 1,
            # as such configs ran before, rather than the default.  Last, so
            # the counts read are the ones codegen reads: flat, whole, and
            # past the clamp of bounded blocks and fit_threads.
            config["num_warps"] = 1


def _deals_slices(config_spec: ConfigSpec, config: Mapping[str, object]) -> bool:
    """Whether a reduction dim of *config* may stay persistent, whose lanes
    ``metal_blocked_slices`` deals: one ``reduction_loops`` doesn't roll."""
    loops = config.get("reduction_loops")
    rolled = {
        spec.block_id
        for spec, loop in zip(
            config_spec.reduction_loops,
            loops if isinstance(loops, list) else [],
            strict=False,
        )
        if loop is not None
    }
    return any(b not in rolled for b in kernel_facts(config_spec).slice_reductions)


def _walks_lanes(config_spec: ConfigSpec, config: Mapping[str, object]) -> bool:
    """Whether ``metal_lane_walk`` keeps a row of *config* persistent: it is
    on, and a row of :func:`lane_walk_blocks` holds a None."""
    if not metal_lane_walk(config):
        return False
    loops = config.get("reduction_loops")
    if not isinstance(loops, list):
        return False
    blocks = lane_walk_blocks(config_spec, config)
    return any(
        loop is None and spec.block_id in blocks
        for spec, loop in zip(config_spec.reduction_loops, loops, strict=False)
    )


METAL_SEARCH_SURFACE = MetalSearchSurface()
