"""The tcgen05 compute mode of ``cute_mma_dag`` over the region tree.

The simple shape (one innermost loop carrying fragments, then an epilogue)
is rendered by :mod:`cute_mma_dag_tcgen05`; this module lowers the rest of
the matched programs (the region programs: nested and sequential loops,
hoisted operand tiles, fresh accumulators seeded from loads, vector carries
with row / column reductions and vector / scalar stores) with the same
primitives:

- Fragments live in tensor memory (one row per epilogue thread); vectors
  are one fp32 register per epilogue thread, the value of the thread's row
  (a column reduction relays its sums into that layout through the
  scratch tile); scalars are replicated.
- Innermost loops stage their per-iteration operand tiles through a TMA
  ring of ``stages`` slots (``md_full{L}`` barriers); a loop's other tiles
  land once per iteration in single slots (``md_sf{L}``), loop-invariant
  tiles once per CTA.  Sibling loops' frames overlap in shared memory.
- Every MMA batch commits to one barrier (``md_cb``); ``md_cn`` counts the
  commits and ``mbar_wait(md_cb, (md_cn + 1) & 1)`` waits for the latest.
  At most one commit is outstanding: a batch is issued only after the
  previous one was waited, so the parity never aliases.
- A *streamed* ring loop (``streamed_ring_loops``: a top-level K loop whose
  body is one MMA batch accumulating into tensor-memory carries over ring
  tiles, nothing reading the accumulators) runs as a pipeline instead:
  every slot has an ``md_empty{L}`` barrier the batch that read it commits
  to, iteration ``i`` waits for the batch ``stages`` iterations back (not
  the previous one) before its passes, and warp 0 refills the slot the
  previous batch read once that batch alone is done -- the passes of one
  iteration overlap the tensor core's work on the previous.  The loop's
  commits on ``md_cb`` go unwaited; the loop exit waits on the last slot's
  ``md_empty`` (one phase outstanding at most) and ``md_cb`` is then exact.
  Under ``cute_mma_dag_pass_warps='mma'`` a streamed loop with operand
  passes is warp-specialized (``emit_ws_loop``): the config's warps run the
  passes alone -- wait ``md_full``, rewrite the slot, fence, arrive on the
  slot's ``md_ready{L}`` (one arrival per pass thread) -- and one more warp
  (``md_warp == warps``, the launch adds it) waits ``md_full`` and
  ``md_ready``, issues the batch, commits ``md_empty`` and refills the ring;
  no CTA barrier and no ``md_cb`` commit in the loop (the exit's
  ``md_empty`` wait drains it), so the pass of one iteration overlaps the
  tensor core's work on the previous.  The MMA warp runs the rest of the
  render predicated off -- ``md_epi`` is false for it, and every other
  pass or packet drain over the config's threads runs under
  ``pass_guard`` (``md_tidx < threads``: the warp owns no packet) -- and
  takes part in every CTA barrier, which stay outside the guards.
- Per-loop running counters (``md_rk{L}``: iterations so far, across
  re-entries) give the ring slot, its phase and the staging parity.
- A fragment chain (a store or reduce value, a derived value, a dot's
  accumulator) may read a vector of the program: a row vector of its
  fragment's row geometry is the thread's own register, anything else is
  relaid through the scratch (``frag_vec``).
- ``MmaDagPlan.cluster`` > 1 splits a full-slice fragment axis over a
  thread-block cluster (the trailing grid dim is the rank): every base and
  TMA coordinate along the axis starts at the rank's slice, and a row
  reduction along it exchanges the CTAs' partial sums through distributed
  shared memory (``emit_cluster_allreduce``: a cluster-scope mbarrier
  ``md_clb`` with one arrival per peer per round, double-buffered exchange
  copies behind the vector scratch, peers' values added in rank order so
  every CTA holds the same sum; cluster barriers after the barrier init
  and before the exit keep remote accesses inside every CTA's lifetime).
- Under the split epilogue a row has two threads (warps w and w + 4, half
  of the columns each).  A row reduction along the split axis then needs
  the fixup grid (``emit_fixup_exchange``): each thread's partial is one of
  the round's, a tile's first half ahead of its second, so every thread of
  the row combines the same values in column order and holds the row's
  vectors in its own register (``region_split_exchange``).
"""

from __future__ import annotations

import dataclasses
import math
from typing import TYPE_CHECKING
from typing import cast

import torch

from ..compile_environment import CompileEnvironment
from .cute_mma_dag import AXIS_LOOP
from .cute_mma_dag import AXIS_RDIM
from .cute_mma_dag import AXIS_ROOT
from .cute_mma_dag import MMA_DAG_CLUSTER_MAX
from .cute_mma_dag import MMA_DAG_DERIVED_EXCHANGE
from .cute_mma_dag import MMA_DAG_DERIVED_KEY
from .cute_mma_dag import MMA_DAG_EPILOGUE_KEY
from .cute_mma_dag import MMA_DAG_EPILOGUE_ROW
from .cute_mma_dag import MMA_DAG_EPILOGUE_SPLIT
from .cute_mma_dag import MMA_DAG_EPILOGUE_STREAMED
from .cute_mma_dag import MMA_DAG_EXCHANGE_AUTO
from .cute_mma_dag import MMA_DAG_LOADS_TMA
from .cute_mma_dag import MMA_DAG_LOOKAHEAD_KEY
from .cute_mma_dag import MMA_DAG_LOOKAHEAD_OFF
from .cute_mma_dag import MMA_DAG_LOOKAHEAD_ON
from .cute_mma_dag import MMA_DAG_PASS_WARPS_KEY
from .cute_mma_dag import MMA_DAG_PASS_WARPS_MMA
from .cute_mma_dag import MMA_DAG_PERSISTENT_KEY
from .cute_mma_dag import MMA_DAG_SPLIT_CLUSTER
from .cute_mma_dag import MMA_DAG_SPLIT_FIXUP
from .cute_mma_dag import MMA_DAG_SPLIT_GRID
from .cute_mma_dag import MMA_DAG_SPLIT_KEY
from .cute_mma_dag import MMA_DAG_SPLIT_PAIR
from .cute_mma_dag import MMA_DAG_STAGES_KEY
from .cute_mma_dag import MMA_DAG_STORE_KEY
from .cute_mma_dag import MMA_DAG_STORE_STAGED
from .cute_mma_dag import ROUTE_CONVERT
from .cute_mma_dag import ROUTE_DERIVED
from .cute_mma_dag import ROUTE_DIRECT
from .cute_mma_dag import ROUTE_EXCHANGE
from .cute_mma_dag import ROUTE_INPLACE
from .cute_mma_dag import ROUTE_SYNC
from .cute_mma_dag import Carry
from .cute_mma_dag import Derived
from .cute_mma_dag import Dot
from .cute_mma_dag import Loop
from .cute_mma_dag import Reason
from .cute_mma_dag import Reduce
from .cute_mma_dag import Step
from .cute_mma_dag import Store
from .cute_mma_dag import VecOp
from .cute_mma_dag import VecStore
from .cute_mma_dag import _decline
from .cute_mma_dag import _is_call
from .cute_mma_dag import async_route_reason
from .cute_mma_dag import async_tile_reason
from .cute_mma_dag import cluster_split_axis
from .cute_mma_dag import mma_dag_ctas_per_sm
from .cute_mma_dag import padded_folded_rows
from .cute_mma_dag import streamed_loop_subject
from .cute_mma_dag_emitter_base import _RUNTIME
from .cute_mma_dag_emitter_base import SCALAR_STORES
from .cute_mma_dag_emitter_base import _broadcast
from .cute_mma_dag_emitter_base import _reduce_combine
from .cute_mma_dag_emitter_base import _shape
from .cute_mma_dag_tcgen05 import _PRIMS
from .cute_mma_dag_tcgen05 import _RT
from .cute_mma_dag_tcgen05 import _SWIZZLE_BY_ROW_BYTES
from .cute_mma_dag_tcgen05 import ATOM_32B_SWIZZLE
from .cute_mma_dag_tcgen05 import ATOM_MAX_BYTES
from .cute_mma_dag_tcgen05 import FIXUP_WORKSPACE_PARAM
from .cute_mma_dag_tcgen05 import PASS_BARRIER_ID
from .cute_mma_dag_tcgen05 import REGION_EPILOGUE
from .cute_mma_dag_tcgen05 import REGION_EXCHANGE
from .cute_mma_dag_tcgen05 import REGION_LOOP
from .cute_mma_dag_tcgen05 import SLAB_ALIGNMENT
from .cute_mma_dag_tcgen05 import TCGEN05_EPILOGUE_WARPS
from .cute_mma_dag_tcgen05 import TCGEN05_LD_COLS
from .cute_mma_dag_tcgen05 import TCGEN05_MAX_ROWS
from .cute_mma_dag_tcgen05 import TCGEN05_MAX_TMEM_COLS
from .cute_mma_dag_tcgen05 import TCGEN05_SLOT_ALIGN
from .cute_mma_dag_tcgen05 import TMA_MAX_MAPS
from .cute_mma_dag_tcgen05 import TMA_STORE_THREAD
from .cute_mma_dag_tcgen05 import AuxTile
from .cute_mma_dag_tcgen05 import RegisterCarryFacts
from .cute_mma_dag_tcgen05 import SlotGeometry
from .cute_mma_dag_tcgen05 import StreamedLoopFacts
from .cute_mma_dag_tcgen05 import Tcgen05ExchangeFacts
from .cute_mma_dag_tcgen05 import Tcgen05Facts
from .cute_mma_dag_tcgen05 import Tcgen05MmaDagEmitter
from .cute_mma_dag_tcgen05 import Tcgen05Plan
from .cute_mma_dag_tcgen05 import Tcgen05SmemItem
from .cute_mma_dag_tcgen05 import Tcgen05Tile
from .cute_mma_dag_tcgen05 import Tcgen05TileFacts
from .cute_mma_dag_tcgen05 import TmaSpec
from .cute_mma_dag_tcgen05 import _align
from .cute_mma_dag_tcgen05 import _NoNest
from .cute_mma_dag_tcgen05 import _PassEvaluator
from .cute_mma_dag_tcgen05 import _tma_dims
from .cute_mma_dag_tcgen05 import derived_frag_axes
from .cute_mma_dag_tcgen05 import derived_items
from .cute_mma_dag_tcgen05 import falls_back_to_threads
from .cute_mma_dag_tcgen05 import fits_tensor_map
from .cute_mma_dag_tcgen05 import pair_items
from .cute_mma_dag_tcgen05 import produced_nodes
from .cute_mma_dag_tcgen05 import resident_slots
from .cute_mma_dag_tcgen05 import tcgen05_atom_bytes
from .cute_mma_dag_tcgen05 import tcgen05_thread_cols
from .cute_mma_dag_tcgen05 import tcgen05_tmem_cols
from .cute_mma_dag_tcgen05 import tensor_memory_staged_reason
from .cute_warp_mma_gemm import _swizzled_chunk
from .math_templates import float_literal

if TYPE_CHECKING:
    from collections.abc import Callable
    from collections.abc import Collection
    from collections.abc import Mapping
    from collections.abc import Sequence

    from torch.fx.node import Node

    from ..generate_ast import GenerateAST
    from .cute_mma_dag import Access
    from .cute_mma_dag import Axis
    from .cute_mma_dag import CuteMmaDagFacts
    from .cute_mma_dag import LoopFacts
    from .cute_mma_dag import MmaDagPlan
    from .cute_mma_dag import MmaDagProgram
    from .cute_mma_dag import Operand
    from .cute_mma_dag import RowLimit
    from .cute_mma_dag_emitter_base import Coords
    from .cute_mma_dag_tcgen05_vertical import VerticalChainFacts

# The epilogue warps' own barrier (cross-warp vector reductions inside the
# ``md_epi`` blocks; the CTA barrier would hang the store warps).
EPILOGUE_BARRIER_ID = 1
# Entries of one warp's vector scratch (the TMEM lane count: a vector never
# exceeds the fragment rows it is relaid into).
SCRATCH_ENTRIES = 128
# The row counts of a single CTA's tcgen05 MMA, and the leading rows of a
# 128-row result that a 64-row one keeps in the same tensor-memory lanes
# (rows 16-31 of a 64-row result sit in the second warp's lanes).
MMA_ROWS = 128
MMA_HALF_ROWS = 64
MMA_FEW_ROWS = 16
# Boxes of a lookahead loop's ring refill past which the epilogue warps
# share their issue (``emit_ahead_iteration``).
SPREAD_REFILL_BOXES = 4
# Scratch copies behind the epilogue warps' for the cluster exchange of row
# sums along a cluster-split axis: one buffer of ``SCRATCH_ENTRIES`` rows per
# round parity per CTA of the largest cluster, into which every peer pushes
# its partial sums (a peer may still read round ``k`` while round ``k + 1``
# is published into the other buffer; by round ``k + 2`` every peer has
# passed round ``k + 1``, which it does after reading round ``k``).
CLUSTER_EXCHANGE_COPIES = 2 * MMA_DAG_CLUSTER_MAX
# Bytes of a partial's record in the fixup workspace (``emit_fixup_exchange``:
# the launch's tag above the fp32 bits) and the u32 counters per row tile
# behind the records (its tickets).
FIXUP_RECORD_BYTES = 8
FIXUP_COUNTERS = 1
# A fixup round inside a loop runs once per iteration.  Its records alternate
# between two slabs by the iteration's parity, so a CTA that is a round ahead
# of a peer writes beside the record that peer still reads, and the tag
# carries the round's count modulo ``1 << FIXUP_ITERATION_BITS`` in the
# record's top bits, so the record a slab holds from two iterations back is
# not taken for this one's (``emit_fixup_exchange``).
FIXUP_LOOP_SLABS = 2
FIXUP_ITERATION_BITS = 2
# 16-bit operands take the F16 MMA kind, fp32 operands the TF32 kind (the
# tensor core truncates to tf32 as Triton's dot does on this target).
OPERAND_DTYPES = (torch.bfloat16, torch.float16, torch.float32)
# The pair split's dealloc barrier (``Tcgen05RegionMmaDagEmitter.render``).
PAIR_BARRIER_BYTES = 8
# Rows of a row tile the pair split takes (``region_config_reason``).
TCGEN05_PAIR_ROWS = 128
# The most lines of one ring tile a thread prefetches per iteration
# (``Tcgen05RegionMmaDagEmitter.emit_ring_prefetch``).
RING_PREFETCH_MAX_LINES = 16
ITEM_TILE = "tile"
ITEM_RAW = "raw"
ITEM_EXCHANGE = "exchange"
ITEM_STAGING = "staging"
ITEM_SCRATCH = "scratch"
# A derived value's 2-D tile input riding its loop's ring (``AuxTile``).
ITEM_AUX = "aux"
_OPERAND_DTYPE_NAMES = {
    torch.bfloat16: "cutlass.BFloat16",
    torch.float16: "cutlass.Float16",
    torch.float32: "cutlass.Float32",
}


# ---------------------------------------------------------------------------
# Admission
# ---------------------------------------------------------------------------


def region_program_reason(program: MmaDagProgram) -> str | None:
    """Why the region renderer cannot lower ``program`` (None: it can)."""
    for loop in program.loops:
        if not loop.innermost and any(
            store.loop == loop.index and store.source == "carry_in"
            for store in program.stores
        ):
            return "a carry snapshot in an outer loop"
    for dot in program.dots:
        if dot.a.dtype != dot.b.dtype or dot.a.dtype not in OPERAND_DTYPES:
            return f"a dot over {dot.a.dtype} x {dot.b.dtype} operands"
        # (MN-major tf32 tiles -- an operand with K along its rows -- are
        # read under the 32-byte-unit swizzle on either side: the widened
        # transposed half tile of se_block dw's A as the fp32 B tiles.  A
        # tile read K-major by another dot takes that layout for both
        # readers: ``tile_mn_major``.)
        for operand in (dot.a, dot.b):
            load = operand.load
            if (
                load is not None
                and load.row_map is not None
                and not fits_tensor_map(load)
            ):
                # The other tiles without a map take the synchronous pass,
                # whose lane loads address a row by one stride and apply no
                # row limit.
                return "a folded operand tile that no tensor map can describe"
            if (
                load is not None
                and load.row_map is not None
                and any(
                    part.position not in _tma_dims(load) for part in load.row_map.parts
                )
            ):
                # No box steps along a tensor dim of one element
                # (``mapped_box``): the warp mode runs these tiles.
                return "a folded operand tile over a tensor dim of one element"
            if (
                load is not None
                and load.row_map is not None
                and folded_boxes(load) is None
            ):
                # (``folded_boxes``: no part that a box could span, or a
                # tile whose boxes and their rows both change with the
                # config.)
                return "a folded operand tile without tensor-map boxes of a fixed form"
            if (
                load is not None
                and padded_folded_rows(load)
                and folded_boxes(load) != (0, 0)
            ):
                # Padded rows are one box, the tile's first rows
                # (``mapped_box``): boxes of the leading parts would stack
                # past the rows of a whole tile.
                return "a folded operand tile of padded rows that is not one box"
    return None


def folded_boxes(access: Access) -> tuple[int, int] | None:
    """How the rows of a row-mapped operand tile fall into tensor-map boxes
    (``mapped_box``): ``(rows of one box, boxes)``, with the one that is the
    same under every config and 0 for the other, ``(0, 0)`` for a tile that
    is one box.  None: no part that a box could span (a table on the
    fastest part), or the two both change with the config.

    One box spans the trailing parts whose dims nest in the tensor's order
    and whose indices are their own; each index combination of the parts
    ahead of them is a box.  A part's extent is the tensor's (a slice, a
    tile) or a block size multiple (``RowPart.flex``)."""
    row_map = access.row_map
    assert row_map is not None
    parts = row_map.parts
    positions = {dim: position for position, dim in enumerate(_tma_dims(access))}
    covered = 0
    last = 0
    for part in reversed(parts):
        position = positions.get(part.position)
        if position is None or part.table is not None or position <= last:
            break
        last = position
        covered += 1
    if covered == 0:
        return None
    if covered == len(parts):
        return 0, 0
    leading, trailing = parts[: len(parts) - covered], parts[len(parts) - covered :]
    if not any(part.flex for part in trailing):
        return math.prod(part.extent for part in trailing), 0
    if not any(part.flex for part in leading):
        return 0, math.prod(part.extent for part in leading)
    return None


def box_limit(access: Access, limit: RowLimit) -> bool:
    """Whether the tensor-map boxes of a row-mapped tile apply ``limit``
    themselves: the tile mask of a part that reads its index through a
    table (``RowLimit.part``).  Every element of such a part is a box of
    its own (``mapped_box`` spans no table part) whose rows the limit keeps
    or drops together, and the box of a dropped element can sit off the
    tensor, where it lands as zeros (``region_tma_coords``)."""
    row_map = access.row_map
    assert row_map is not None
    return limit.part >= 0 and row_map.parts[limit.part].table is not None


def pass_limits(access: Access) -> tuple[RowLimit, ...]:
    """The row limits of a row-mapped tile that only a pass over the landed
    tile can apply: all but its ``box_limit``s."""
    if access.row_map is None:
        return ()
    return tuple(
        limit for limit in access.row_map.limits if not box_limit(access, limit)
    )


def region_lookahead(program: MmaDagProgram) -> tuple[int, int] | None:
    """The (loop index, dot slot) ``cute_mma_dag_lookahead='on'`` runs one
    iteration ahead (None: no subject): the program's one loop, innermost
    with a TMA ring, whose body is one dot over loaded tiles without an
    accumulator (a fresh result every iteration, no operand pass) followed
    by derived values only -- the score of one head and the carry folding
    it -- with no store, reduction, vector, carry copy or tile input riding
    the ring in the loop, and the dot's result read nowhere else.  The
    emitter then alternates the result between two tensor-memory slots and
    two commit barriers by iteration parity (``emit_lookahead_loop``)."""
    if len(program.loops) != 1 or not program.loops[0].innermost:
        return None
    loop = program.loops[0]
    if not program.loop_has_ring(loop.index):
        return None
    if not loop.steps or not isinstance(loop.steps[0], Dot):
        return None
    dot = loop.steps[0]
    if any(isinstance(step, Dot) for step in loop.steps[1:]):
        return None
    if not all(isinstance(step, Derived) for step in loop.steps[1:]):
        return None
    if dot.acc is not None or dot.acc_slot is not None or dot.acc_frag is not None:
        return None
    for operand in (dot.a, dot.b):
        load = operand.load
        if operand.kind == "frag" or load is None:
            return None
        if operand.pointwise or load.dtype != operand.dtype:
            return None
        if load.row_map is not None and load.row_map.limits:
            # (The twin-slot loop runs no pass: nothing would zero the rows
            # a limit drops.)
            return None
    if program.vec_slots or program.reduces or program.scans:
        return None
    if any(store.loop == loop.index for store in program.stores):
        return None
    if copied_carries(program):
        return None
    for step in program.derived:
        if step.loop == loop.index and any(
            program.ring_derived_load(step, access) for access in step.loads
        ):
            return None
        if dot.node in step.frags and step.loop != loop.index:
            return None
    if any(store.frag is dot.node for store in program.stores):
        return None
    for other in program.dots:
        if other is dot:
            continue
        if other.acc_frag is dot.node or any(
            operand.frag is dot.node for operand in (other.a, other.b)
        ):
            return None
    for carry in loop.carries:
        if carry.init_frag is dot.node or program.resolve(carry.output) is dot.node:
            return None
    return loop.index, dot.slot


def region_ahead_loops(program: MmaDagProgram) -> tuple[int, ...]:
    """The ring loops whose leading dot ``cute_mma_dag_lookahead='on'``
    issues one iteration ahead, with the previous iteration's last batch
    (``Tcgen05RegionMmaDagEmitter.emit_ahead_iteration``): top-level
    innermost ring loops off the streamed and the twin-slot schedules whose
    body is a fresh dot over loaded tiles -- no accumulator, no operand
    pass, no row limit -- then one block of epilogue work that alone reads
    the dot's result, ahead of a later batch (the scores of an online
    softmax, read into registers before the weights' dot).  The dot of
    iteration ``i + 1`` then goes out behind the batch of iteration ``i``,
    under that batch's commit: one commit round trip an iteration instead
    of two.  Its tiles ride the ring one slot early (slot ``j`` holds them
    for iteration ``j + 1`` beside the other tiles of iteration ``j``), so
    the two batches read one slot and its refill follows their commit.

    The loop stores nothing and reads no derived tile input; the dot's
    result is no carry, no operand and no accumulator, and a derived value
    sharing its tensor-memory columns stays in the block's registers
    (``derived_needs_tmem``): the columns belong to the dot issued ahead
    from the block's end."""
    found = region_lookahead(program)
    streamed = streamed_loop_candidates(program)
    result = []
    for loop in program.loops:
        if (
            loop.parent >= 0
            or not loop.innermost
            or loop.index in streamed
            or (found is not None and found[0] == loop.index)
            or not program.loop_has_ring(loop.index)
        ):
            continue
        blocks = region_block_steps(program, list(loop.steps))
        if len(blocks) < 2 or blocks[0][0] or len(blocks[0][1]) != 1:
            continue
        if not blocks[-1][1]:
            continue
        dot = blocks[0][1][0]
        if dot.acc is not None or dot.acc_slot is not None or dot.acc_frag is not None:
            continue
        loop_dots = [d for d in program.dots if d.loop == loop.index]
        plain = True
        for other in loop_dots:
            for operand in (other.a, other.b):
                load = operand.load
                if load is None:
                    plain = plain and other is not dot
                    continue
                if operand.pointwise or load.dtype != operand.dtype or load.windows:
                    plain = False
                if pass_limits(load):
                    # (A limit the boxes apply needs no pass: the tile mask
                    # of a page loop.)
                    plain = plain and not program.is_ring(other, operand)
        if not plain:
            continue
        if any(store.loop == loop.index for store in program.stores) or any(
            step.loop == loop.index and step.loads for step in program.derived
        ):
            continue
        node = dot.node
        if any(
            program.resolve(carry.output) is node or carry.init_frag is node
            for carry in loop.carries
        ) or any(
            other.acc_frag is node or other.a.frag is node or other.b.frag is node
            for other in program.dots
        ):
            continue
        work, batch = blocks[1]
        readers: list[Step] = [
            *(d for d in program.derived if node in d.frags),
            *(s for s in program.stores if s.frag is node),
            *(r for r in program.reduces if r.frag is node),
        ]
        if any(reader not in work for reader in readers):
            continue
        shared = [d for d in program.derived if d.slot == dot.slot]
        if any(
            derived not in work
            or any(
                program.resolve(carry.output) is derived.node
                or carry.init_frag is derived.node
                for carry in loop.carries
            )
            or any(other.acc_frag is derived.node for other in program.dots)
            or any(
                other not in batch
                for other in program.dots
                if other.a.frag is derived.node or other.b.frag is derived.node
            )
            or any(
                reader not in work
                for reader in (
                    *(d for d in program.derived if derived.node in d.frags),
                    *(s for s in program.stores if s.frag is derived.node),
                    *(r for r in program.reduces if r.frag is derived.node),
                )
            )
            for derived in shared
        ):
            continue
        result.append(loop.index)
    return tuple(result)


def region_split_reason(program: MmaDagProgram) -> str | None:
    """Why the split epilogue (``cute_mma_dag_epilogue='split'``: warps 4-7
    take the second half of every row's columns) has no subject in this
    region program (None: it has).  A fragment reduction sums a thread's
    whole row (its lane halves meet by one shuffle) and a vector relayout
    reads the row's elements through the scratch: both need the row in
    one warp, so programs with vectors keep the row layout (fail closed)
    -- except where the row's halves can meet in the split's exchange
    round (``region_split_exchange``)."""
    if not (program.vec_slots or program.reduces or program.scans):
        return None
    if region_split_exchange(program):
        return None
    return "a fragment reduction or a vector of the program needs whole rows"


def region_split_exchange(program: MmaDagProgram) -> bool:
    """Whether the split epilogue of this program meets its rows' halves in
    the exchange round of a split axis (the fixup grid's workspace: every
    thread of a row's warp pair is one more partial of the round): the
    reductions are root row reductions of fragments along the one axis a
    split may take (``cluster_split_axis``), and every vector is a row
    vector of the fragments' one row axis -- the thread's own register in
    both warps of the pair, never relaid through the scratch.  Such a
    program takes the split only on the fixup grid
    (``mma_dag_epilogue_reason``)."""
    if not program.reduces or program.scans:
        return False
    axis = cluster_split_axis(program)
    if axis is None:
        return False
    row_axes = {rows for rows, _cols in program.slots}
    if len(row_axes) != 1 or axis in row_axes:
        return False
    for step in program.reduces:
        if step.vec is not None or step.frag is None or step.orient != "rows":
            return False
        if (
            step.loop >= 0
            or program.slots[program.frag_slots[step.frag]][1] is not axis
        ):
            return False
    if any(loop.vec_carries for loop in program.loops):
        return False
    return all(slot.axis in row_axes for slot in program.vec_slots)


def region_split_rounds(program: MmaDagProgram) -> bool:
    """Whether a split of this program exchanges in rounds: some fragment's
    rows are reduced along the axis a split may take (``cluster_split_axis``;
    the emitter's ``split_reduces`` under a split of that axis)."""
    axis = cluster_split_axis(program)
    return axis is not None and any(
        step.frag is not None
        and step.orient == "rows"
        and program.slots[program.frag_slots[step.frag]][1] is axis
        for step in program.reduces
    )


def region_pair(program: MmaDagProgram) -> tuple[Dot, Operand] | None:
    """The dot and its B operand that the pair split
    (``cute_mma_dag_split = "pair"``) runs as ``cta_group::2`` MMAs over two
    adjacent row tiles (None: no subject).

    The two CTAs of a pair hold the two row tiles of one N tile.  The
    tensor core reads A from both CTAs' shared memory by rows and B by
    columns, so each CTA stages its own rows of A and half of the N tile's
    columns of B, and its tensor memory receives its rows of the result:
    everything behind the K loop (the epilogue, the split's exchange round,
    the stores) is the one-CTA program's.  The subject is the program whose
    one dot accumulates in a plain K loop (``streamed_loop_candidates``)
    over two loaded 16-bit tiles with no pass, with the dot's rows on a root
    tile axis and its columns -- the contiguous dim of the B tile -- on the
    split axis; nothing else may read the ring (no derived value in the
    loop), since a CTA holds half of the B tile, and the loop's bound is
    the same for every row tile, since one CTA issues the MMAs of both.
    A program with a root guard, a runtime-range loop or a row-mapped tile
    (``MmaDagProgram.region_forms``) has none: the leader would issue for
    a peer whose guard is false, and half a tile is a column offset of a
    contiguous one.  This is the program's half; what the bound tensors add
    (a source TMA cannot stage) is ``pair_operands_direct``."""
    if program.region_forms:
        return None
    if len(program.dots) != 1 or len(program.loops) != 1:
        return None
    dot = program.dots[0]
    if dot.loop not in streamed_loop_candidates(program):
        return None
    if program.loops[dot.loop].tile_end is not None:
        # A bound that follows the row tile gives the two CTAs of a pair
        # different trip counts, and the leader issues the MMAs of both.
        return None
    if any(step.loop == dot.loop for step in program.derived):
        return None
    for operand in (dot.a, dot.b):
        load = operand.load
        if operand.kind != "load" or load is None:
            return None
        if (
            operand.pointwise
            or load.dtype != operand.dtype
            or load.windows
            # (rows that an index picks, or at an offset, are staged by a
            # pass, not by TMA into the ring)
            or load.gather is not None
            or operand.dtype not in (torch.bfloat16, torch.float16)
            or not program.is_ring(dot, operand)
        ):
            return None
    split = cluster_split_axis(program)
    if split is None or dot.cols is not split or dot.rows.kind != AXIS_ROOT:
        return None
    a_rows, a_cols, _a_major = operand_geometry(program, dot.a)
    b_rows, b_cols, _b_major = operand_geometry(program, dot.b)
    if b_cols is not split or b_rows is split or split in (a_rows, a_cols):
        return None
    if cast("Access", dot.a.load).fake is cast("Access", dot.b.load).fake:
        # (One tensor on both sides may share one tile: ``tile_key``.)
        return None
    return dot, dot.b


def pair_operands_direct(env: CompileEnvironment, dot: Dot) -> bool:
    """Whether both operand tiles of the pair split's dot (``region_pair``)
    take the direct TMA route into the ring for the bound tensors, as the
    planner's routes read them (``async_route_reason`` without a config,
    and ``fits_tensor_map``).  A base that is not proven 16-byte aligned,
    a stride off the 16-byte grid or a source that no tensor map describes
    (more dims than one holds, the stride 0 of an expanded row) takes the
    synchronous pass, which reads global memory per CTA
    and is the one-CTA grid's: ``plan_tcgen05_regions`` refuses the pair on
    it.  The facts carry the answer (``Tcgen05Facts.pair_direct``) for the
    normalization, which falls back to the one-CTA grid, and for the seeds;
    the split's choices stay the program's."""
    return all(
        async_route_reason(env, operand) is None
        and fits_tensor_map(cast("Access", operand.load))
        for operand in (dot.a, dot.b)
    )


def operand_geometry(
    program: MmaDagProgram, operand: Operand
) -> tuple[Axis, Axis, bool]:
    """``(rows, cols, k_major)`` of the operand's shared tile as the tensor
    core reads it: the natural orientation.  An fp32 B operand the matcher
    stores transposed for the warp mode (``[N, K]``: ``ldmatrix`` cannot
    read fp32 MN-major) is natural here, read MN-major under the 32-byte
    unit swizzle (``ATOM_32B_SWIZZLE``)."""
    if operand.transposed_tile:
        return operand.cols, operand.rows, False
    return operand.rows, operand.cols, not operand.trans


def source_geometry(operand: Operand) -> tuple[Axis, Axis]:
    """``(rows, cols)`` of a load operand's source tile as TMA fetches it
    (the contiguous dim last): the natural orientation."""
    if operand.transposed_tile:
        return operand.cols, operand.rows
    return operand.rows, operand.cols


def tile_key(program: MmaDagProgram, operand: Operand) -> tuple[object, ...]:
    """The sharing key of an operand's shared tile: the pointwise chain key,
    except that a load read through views and at most a dtype cast shares
    one tile with every other such read of the same source (``dL`` straight
    and transposed hold the same bytes)."""
    load = operand.load
    if load is None:
        # A fragment's tile is its pointwise chain: a fragment read straight
        # and transposed shares one tile (dqkg's dA, the K-major A of the dq
        # dot and the MN-major A of the dk dot), which ``tile_mn_major``
        # puts under the 32-byte-unit swizzle.
        return operand.chain_key
    if operand.aux_loads:
        return operand.chain_key
    from ...language import view_ops
    from .cute_mma_dag import _is_swap_permute

    value = program.resolve(operand.value)
    while value is not load.node and (
        _is_swap_permute(value)
        or (
            value.op == "call_function"
            and value.target
            in (view_ops.subscript, torch.ops.prims.convert_element_type.default)
        )
    ):
        value = program.resolve(cast("Node", value.args[0]))
    if value is not load.node:
        return operand.chain_key
    # Two loads of one tensor at the same subscripts are one tile (for a
    # row-mapped access the row map holds the folded dims' indices: the
    # page tiles of two loops are tiles of their own).
    return (
        "plain",
        load.fake,
        load.subscripts,
        load.strides,
        operand.rows_pos,
        operand.dtype,
        load.row_map,
    )


def tile_mn_major(program: MmaDagProgram, operand: Operand) -> bool:
    """Whether the shared tile ``operand`` reads is read MN-major by any of
    its readers.  One tile serves every operand of its key (``tile_key``:
    dqkg's dA is the K-major A of the dq dot and, transposed, the MN-major
    A of the dk dot) and has one layout, so a 32-bit tile takes the
    32-byte-unit swizzle an MN-major tf32 read needs as soon as one reader
    is MN-major -- a K-major descriptor reads that layout as well
    (``shared_operand_dots``).  The layout of the first reader alone put
    dA under the 16-byte-unit swizzle, which the dk dot's MN-major
    descriptor read as zeros: full_gla's dk lost its intra-chunk term."""
    # (Keys hold fake tensors: membership compares them by identity, as the
    # item and consumer maps of ``region_items`` do.)
    mn_major_keys = {
        tile_key(program, other)
        for dot in program.dots
        for other in (dot.a, dot.b)
        if not operand_geometry(program, other)[2]
    }
    return tile_key(program, operand) in mn_major_keys


def register_carries(program: MmaDagProgram) -> tuple[int, ...]:
    """The slots of the loop carries that may live in the epilogue warps'
    registers instead of tensor memory: a carry of one innermost loop whose
    body output is a derived value in the carry's own slot, and whose slot
    no dot writes (result or accumulator) or reads (operand, accumulator)
    and no carry copy reads: every reader is epilogue work (derived values,
    stores, reductions, the seed of a later carry), so the value never
    needs the tensor-memory round trip -- gated dqkw's dW = dW - dot(...)
    cost a tcgen05.ld, a tcgen05.st and two waits in every tile_dv
    iteration.  Whether a carry is resident at a config is the register
    budget's call (``register_carry_facts``, ``resident_slots``): the
    carry's row is live throughout its loop."""
    carried: dict[int, list[Loop]] = {}
    for loop in program.loops:
        for carry in loop.carries:
            carried.setdefault(carry.slot, []).append(loop)
    derived_by_node = {step.node: step for step in program.derived}
    # The slots a dot or a carry copy touches stay in tensor memory.
    tmem: set[int] = {source for _loop, _carry, source in copied_carries(program)}
    for dot in program.dots:
        tmem.add(dot.slot)
        if dot.acc_slot is not None:
            tmem.add(dot.acc_slot)
        if dot.acc_frag is not None:
            tmem.add(program.frag_slots[dot.acc_frag])
        for operand in (dot.a, dot.b):
            if operand.frag is not None:
                tmem.add(program.frag_slots[operand.frag])
    result: list[int] = []
    for slot, loops in carried.items():
        if len(loops) != 1 or not loops[0].innermost or slot in tmem:
            continue
        (carry,) = [carry for carry in loops[0].carries if carry.slot == slot]
        output = derived_by_node.get(program.resolve(carry.output))
        if output is None or output.slot != slot or output.loop != loops[0].index:
            continue
        result.append(slot)
    return tuple(sorted(result))


def register_carry_facts(program: MmaDagProgram) -> tuple[RegisterCarryFacts, ...]:
    """``register_carries`` with the register-budget live sets of the
    derived values in each carry's loop (and the loops nested in it) that
    neither read nor write the carry: their inputs' rows, their own and
    the carry's (``Tcgen05Facts.derived_cols`` counts the others)."""
    loops = {
        carry.slot: loop.index
        for loop in program.loops
        for carry in loop.carries
        if carry.slot in register_carries(program)
    }
    result = []
    for slot, loop in sorted(loops.items()):
        live: list[tuple[int, ...]] = []
        live_frags: list[tuple[tuple[int, int], ...]] = []
        for step in program.derived:
            if loop not in program.enclosing_loops(step.loop) or step.slot == slot:
                continue
            slots = [program.frag_slots[frag] for frag in step.frags]
            if slot in slots:
                continue
            live.append(
                (
                    *(program.slots[s][1].index for s in slots),
                    step.cols.index,
                    program.slots[slot][1].index,
                )
            )
            live_frags.append(
                (
                    *(
                        (program.slots[s][0].index, program.slots[s][1].index)
                        for s in slots
                    ),
                    (step.rows.index, step.cols.index),
                    (program.slots[slot][0].index, program.slots[slot][1].index),
                )
            )
        result.append(
            RegisterCarryFacts(
                slot=slot, live=tuple(live), live_frags=tuple(live_frags)
            )
        )
    return tuple(result)


def tmem_slots(program: MmaDagProgram) -> tuple[int, ...]:
    """The fragment slots that live in tensor memory: dot results and
    accumulators, carries, and the derived values that leave their block
    (``derived_crosses``); the other derived values stay in the epilogue
    registers of the block computing them (a tile-only one is recomputed in
    every block that reads it).  Gated wy_dL's ``dLL = dA * beta * kk * L``
    is read by its two reductions only: in registers it leaves the chain's
    peak live set at dA + kk, 128 columns instead of 192 (256 allocated),
    two CTAs per SM instead of one."""
    slots: set[int] = set()
    for dot in program.dots:
        slots.add(dot.slot)
        if dot.acc_slot is not None:
            slots.add(dot.acc_slot)
    for loop in program.loops:
        slots.update(carry.slot for carry in loop.carries)
    for derived in program.derived:
        if derived_crosses(program, derived):
            slots.add(derived.slot)
    # (A register carry -- ``register_carries`` -- leaves the set at the
    # configs whose budget admits it: ``resident_slots`` at plan time.)
    return tuple(sorted(slots))


def dot_prepares(dot: Dot) -> bool:
    """The dot's accumulator slot is written by the epilogue warps before
    the issue: a rescale (the dot accumulates onto a pointwise DAG over a
    fragment) or a fragment accumulated into another slot."""
    from .matmul_utils import strip_new_vars

    return dot.acc_frag is not None and (
        (dot.acc is not None and strip_new_vars(dot.acc) is not dot.acc_frag)
        or dot.slot != dot.acc_slot
    )


Block = tuple[list[Step], list[Dot]]


def region_block_steps(program: MmaDagProgram, steps: Sequence[Step]) -> list[Block]:
    """``steps`` (one segment: no loops) as blocks of epilogue-warp work
    followed by a batch of dots issued together (see the simple emitter's
    ``loop_blocks``; vector steps read no tensor memory).  Work that reads
    the pending batch's results waits for the next block -- and so does,
    in program order, every step behind it -- while later independent
    dots still join the batch (one commit round trip instead of two).
    The placement depends on the program alone: the emitter renders it,
    and ``derived_crosses`` reads it to decide which derived values leave
    their block."""
    blocks: list[Block] = []
    work: list[Step] = []
    dots: list[Dot] = []
    produced: set[int] = set()
    batch_reads: set[int] = set()
    deferred: list[Step] = []
    deferred_reads: set[int] = set()
    deferred_writes: set[int] = set()

    def vectors(nodes: Sequence[Node]) -> set[int]:
        # Fragment and vector slots are disjoint scheduler resources.
        return {len(program.slots) + program.vec_leaves[node] for node in nodes}

    def flush() -> None:
        nonlocal \
            work, \
            dots, \
            produced, \
            batch_reads, \
            deferred, \
            deferred_reads, \
            deferred_writes
        if work or dots:
            blocks.append((work, dots))
        work, dots, produced, batch_reads = deferred, [], set(), set()
        deferred, deferred_reads, deferred_writes = [], set(), set()

    for step in steps:
        if isinstance(step, Store) and step.source == "carry_in":
            continue
        if isinstance(step, Dot):
            reads = {
                program.frag_slots[op.frag]
                for op in (step.a, step.b)
                if op.kind == "frag" and op.frag is not None
            }
            if step.acc_slot is not None and (
                dot_prepares(step) or step.acc_frag not in produced_nodes(dots)
            ):
                reads.add(step.acc_slot)
            reads |= vectors(step.acc_vecs)
            if (
                reads & produced
                or reads & deferred_writes
                or step.slot in deferred_reads
                or step.slot in deferred_writes
            ):
                flush()
            dots.append(step)
            produced.add(step.slot)
            batch_reads |= reads
            continue
        if isinstance(step, Derived):
            reads = {program.frag_slots[frag] for frag in step.frags}
            reads |= vectors(step.vecs)
            writes = step.slot
        elif isinstance(step, Store):
            reads = {program.frag_slots[step.frag]}
            writes = -1
        elif isinstance(step, Reduce):
            reads = {program.frag_slots[step.frag]} if step.frag is not None else set()
            reads |= vectors(step.vecs)
            writes = len(program.slots) + step.slot
        elif isinstance(step, VecOp):
            reads = vectors(step.vecs)
            writes = len(program.slots) + step.slot
        elif isinstance(step, VecStore):
            reads = vectors((step.vec,))
            writes = -1
        else:
            raise AssertionError(step)
        if (
            (reads & produced)
            or writes in batch_reads
            or writes in produced
            or deferred
        ):
            # Behind the batch (or behind deferred work it may depend on:
            # program order among the deferred steps is kept).
            deferred.append(step)
            deferred_reads |= reads
            if writes >= 0:
                deferred_writes.add(writes)
        else:
            work.append(step)
    flush()
    if work:
        blocks.append((work, []))
    return blocks


def derived_crosses(program: MmaDagProgram, derived: Derived) -> bool:
    """Whether a derived value is read beyond the block computing it: a dot
    takes it (accumulator or operand), a loop carries it (its output, or
    its seed: the carry takes the slot over or evaluates a value over it
    at the loop's entry), another derived value reads it, or a store /
    reduction in another region does."""
    node = derived.node
    for loop in program.loops:
        if any(
            program.resolve(carry.output) is node or carry.init_frag is node
            for carry in loop.carries
        ):
            return True
    for dot in program.dots:
        if dot.acc_frag is node or any(
            operand.frag is node for operand in (dot.a, dot.b)
        ):
            return True
    if any(node in other.frags for other in program.derived):
        return True
    readers: list[Step] = [
        *(store for store in program.stores if store.frag is node),
        *(reduce for reduce in program.reduces if reduce.frag is node),
    ]
    if any(reader.loop != derived.loop for reader in readers):  # type: ignore[attr-defined]
        return True
    # A reader of the same region behind a nested loop sits in another
    # segment (the blocks are built per segment): crossing as well.  Within
    # the segment the blocks are the emitter's (``region_block_steps``): a
    # value over fragments whose reader sits in another block crosses --
    # its registers do not reach that block, and a recomputation there
    # would read input slots that the blocks between may have rewritten
    # (a derived value whose store a later dot batch deferred was recomputed
    # after another value had taken its input's slot); a tile-only value is
    # recomputed where read (its inputs are loads).
    steps = program.body if derived.loop < 0 else program.loops[derived.loop].steps
    start = next(i for i, step in enumerate(steps) if step is derived)
    first = start
    while first > 0 and not isinstance(steps[first - 1], Loop):
        first -= 1
    last = start
    while last + 1 < len(steps) and not isinstance(steps[last + 1], Loop):
        last += 1
    block_of: dict[int, int] = {}
    for index, (work, dots) in enumerate(
        region_block_steps(program, steps[first : last + 1])
    ):
        for step in [*work, *dots]:
            block_of[id(step)] = index
    for reader in readers:
        end = next(i for i, step in enumerate(steps) if step is reader)
        if any(isinstance(step, Loop) for step in steps[start:end]):
            return True
        if derived.frags and block_of[id(reader)] != block_of[id(derived)]:
            return True
    return False


def aux_tile_loads(program: MmaDagProgram) -> list[tuple[Derived, Access]]:
    """The derived values' 2-D tile inputs that ride their loop's ring (the
    warp planner's ``ring_derived_load`` rule: the derived value sits in an
    innermost loop the tile varies with) and whose columns are contiguous,
    once per (tile, loop); the planner fetches them by TMA when the source
    proves aligned, else the lanes load their pairs from global memory.
    A tile a ring operand of the same loop already brings in (the same load,
    in the operand's dtype, in the source orientation: wy_dL's ``v`` and
    ``k``, rewritten in place into ``beta * v`` / ``beta * k`` after the
    reads) is read from that operand's tile instead (``aux_shared_operand``)
    and takes no item.  A root derived value's tile at the root fragment
    coordinates (a carry seed ``2 * g * s``, an epilogue mask) is staged
    the same way, once per CTA with the root group (``root_aux_load``):
    the per-lane loads of a thread-per-row layout touch one sector per
    lane per load, eight times the bytes of the 16-byte chunks a staged
    row is read in."""
    result: list[tuple[Derived, Access]] = []
    seen: set[tuple[Node, int]] = set()
    for derived in program.derived:
        for access in derived.loads:
            # A loop's ring tile, or an epilogue value's loop-invariant tile
            # (the residual term of a state-space kernel), staged once in the
            # fixed region with the root's staged tiles: it lands during the
            # loops instead of after the last MMA.
            if (
                len(access.tile_dims) == 2
                and access.tile_dim_strides[1] == 1
                and (
                    program.ring_derived_load(derived, access)
                    or root_aux_load(derived, access)
                    or (derived.loop < 0 and not access.loops)
                )
                and (access.node, derived.loop) not in seen
                and aux_shared_operand(program, derived, access) is None
            ):
                seen.add((access.node, derived.loop))
                result.append((derived, access))
    return result


def root_aux_load(derived: Derived, access: Access) -> bool:
    """A root derived value's 2-D tile input at its own fragment coordinates
    (both tile dims the value's axes, loop-invariant: one TMA per CTA)."""
    return derived.loop < 0 and access.tile_dims == (derived.rows, derived.cols)


def aux_shared_operand(
    program: MmaDagProgram, derived: Derived, access: Access
) -> tuple[Dot, Operand] | None:
    """The operand whose tile holds ``access``'s load as loaded (same load
    node, the load's dtype, rows and columns the access's axes) and is valid
    while ``derived`` runs: a ring operand of the derived's own loop, or an
    unrewritten (no pointwise chain) staged tile of that loop, of a loop
    enclosing it, or hoisted at the root (gated dqkw's row sums read q and
    k, the staged B operands of the tile_d loop's dq / dk_as dots)."""
    positions = access.tile_positions
    rows, cols = access.dims[positions[0]], access.dims[positions[1]]
    frames = {-1, *program.enclosing_loops(derived.loop)}
    for dot in program.dots:
        for operand in (dot.a, dot.b):
            load = operand.load
            if (
                load is None
                or load.node is not access.node
                or load.dtype != operand.dtype
                or operand.transposed_tile
                or operand.rows is not rows
                or operand.cols is not cols
            ):
                continue
            if dot.loop == derived.loop and program.is_ring(dot, operand):
                return dot, operand
            if (
                not operand.pointwise
                and not program.is_ring(dot, operand)
                and program.operand_frame(dot, operand) in frames
            ):
                return dot, operand
    return None


def hoisted_exchange_loop(
    program: MmaDagProgram, dot: Dot, operand: Operand
) -> int | None:
    """The top-level loop ahead of which the exchange tile of ``operand``
    (a fragment operand of ``dot``, a loop's dot) is written once, or None
    when the tile is written where the dot runs.  A fragment defined at the
    root and read by a loop's dot has one value for every iteration, and
    so has the operand: the matcher admits a pointwise chain over it only
    when the chain's aux loads do not vary below the fragment's frame
    (dqkw's ``where(causal, dattn, 0)``, gated ``* L``, feeds dq and dk_as
    in every tile_d iteration; wy's ``T`` feeds the dots of two loops)."""
    if operand.frag is None or dot.loop < 0:
        return None
    if program.operand_frame(dot, operand) != -1:
        return None
    return program.enclosing_loops(dot.loop)[-1]


def copied_carries(program: MmaDagProgram) -> list[tuple[Loop, Carry, int]]:
    """``(loop, carry, output slot)`` of the carries whose body output is
    computed in another slot (``Apow = dot(Apow, Apow)`` lands in a fresh
    slot): the region emitter copies it into the carry's slot at the
    iteration's end, unless the two share their columns."""
    result = []
    for loop in program.loops:
        for carry in loop.carries:
            out = program.resolve(carry.output)
            if out is carry.placeholder:
                continue
            source = program.frag_slots[out]
            if source != carry.slot:
                result.append((loop, carry, source))
    return result


def streamed_loop_candidates(program: MmaDagProgram) -> frozenset[int]:
    """The loops the streamed ring schedule may render (the program-level
    half of ``streamed_ring_loops``; the plan decides the rest): top-level
    innermost loops carrying fragments (no vector carries, no carry copied
    from another slot) whose body is exactly one MMA batch -- dots over
    load operands or pass chains (``program.pass_chains``) accumulating
    into their own slots -- and nothing else: no snapshot or body store,
    reduction, vector op, nested loop or other derived value.  (The plan
    admits the loop only when the pass route absorbs the chains.)"""
    copied = {loop.index for loop, _carry, _slot in copied_carries(program)}
    chain_steps = {
        step.node for chain in program.pass_chains.values() for step in chain
    }
    result = set()
    for loop in program.loops:
        index = loop.index
        if (
            not loop.innermost
            or loop.parent >= 0
            or loop.vec_carries
            or not loop.carries
            or index in copied
            or any(store.loop == index for store in program.stores)
        ):
            continue
        steps = [
            step
            for step in loop.steps
            if not (isinstance(step, Derived) and step.node in chain_steps)
        ]
        blocks = region_block_steps(program, steps)
        if len(blocks) != 1 or blocks[0][0] or not blocks[0][1]:
            continue
        if all(
            dot.loop == index
            and dot.acc is not None
            and not dot_prepares(dot)
            and all(
                operand.kind == "load" or program.chain_root(operand) is not None
                for operand in (dot.a, dot.b)
            )
            for dot in blocks[0][1]
        ):
            result.add(index)
    return frozenset(result)


def streamed_ring_loops(
    program: MmaDagProgram, tc: Tcgen05Plan, absorbed: Collection[Node]
) -> frozenset[int]:
    """The ring loops the emitter streams (see the module doc): the
    candidates whose ring is TMA-fed, whose every operand tile rides the
    ring (direct, converted or rewritten in place, or written by the
    derived pass -- so every derived value of the loop is absorbed), whose
    accumulators hold tensor-memory columns and whose aux tiles are not
    rewritten after their reads."""
    result = set()
    for loop in program.loops:
        index = loop.index
        if (
            index not in streamed_loop_candidates(program)
            or not tc.ring_tx.get(index)
            or not tc.ring_tiles.get(index)
            or any(tile.rewritten for tile in tc.aux_tiles.get(index, ()))
        ):
            continue
        if any(
            isinstance(step, Derived) and step.node not in absorbed
            for step in loop.steps
        ):
            continue
        ok = True
        for step in loop.steps:
            if not isinstance(step, Dot):
                continue
            if step.slot not in tc.tmem_slots:
                ok = False
            for operand in (step.a, step.b):
                tile = tc.tiles.get((step.node, operand.role))
                if tile is None or not tile.ring:
                    ok = False
        if ok:
            result.add(index)
    return frozenset(result)


def region_flat(
    program: MmaDagProgram,
) -> tuple[list[tuple[int, Step | tuple[str, Loop]]], dict[int, tuple[int, int]]]:
    """The region emitter's flat program order: the steps with every loop
    body inlined between an ``("entry", loop)`` position (the carry inits,
    in the enclosing region) and an ``("exit", loop)`` position (the end of
    an iteration: the copies of outputs computed in another slot, in the
    loop), each with its region -- a loop index, or ``-1 - k`` for the
    k-th root segment between the loops -- and each loop's (entry, exit)
    positions."""
    ordered: list[tuple[int, Step | tuple[str, Loop]]] = []
    spans: dict[int, tuple[int, int]] = {}
    segment = 0

    def walk(steps: Sequence[Step], region: int) -> None:
        nonlocal segment
        for step in steps:
            here = region if region >= 0 else -1 - segment
            if isinstance(step, Loop):
                entry = len(ordered)
                ordered.append((here, ("entry", step)))
                walk(step.steps, step.index)
                ordered.append((step.index, ("exit", step)))
                spans[step.index] = (entry, len(ordered) - 1)
                segment += 1
            else:
                ordered.append((here, step))

    walk(program.body, -1)
    return ordered, spans


def region_live_slots(program: MmaDagProgram) -> tuple[tuple[int, ...], ...]:
    """The slot sets live at each position of ``region_flat`` -- the
    region emitter's own liveness, finer than the planner's
    ``mma_dag_live_slots`` (the warp emitter's register budget):

    - a step reads its inputs before it writes its result (an exchange's
      tcgen05.ld precedes the MMA, a derived value's loads its store), so
      a read at a position is live through the position before it, a
      write from its position on;
    - a hoisted exchange (``hoisted_exchange_loop``) and a carry's seed
      (``init_frag``) are read ahead of the loop's entry, where the inits
      write the carries;
    - a carry whose output is computed in another slot
      (``copied_carries``) is live from the entry to its last read in the
      body and again from the exit, where the copy rewrites it: its
      columns are free in between, so the output may take them and the
      copy vanishes (wy's Apow: 128 TMEM columns instead of 192; the
      aliased carry is placed by ``region_tmem_layout``);
    - every other carry is live from the entry to the exit and on to its
      phi's readers.

    A slot may have several live intervals."""
    ordered, spans = region_flat(program)
    intervals: dict[int, list[list[int]]] = {}

    def define(slot: int, position: int) -> None:
        own = intervals.setdefault(slot, [])
        if own and own[-1][1] >= position - 1:
            own[-1][1] = max(own[-1][1], position)
        else:
            own.append([position, position])

    def use(slot: int, position: int) -> None:
        own = intervals.get(slot)
        if own:
            own[-1][1] = max(own[-1][1], position - 1)

    copied = {
        (loop.index, carry.slot): source
        for loop, carry, source in copied_carries(program)
    }
    for index, (_region, step) in enumerate(ordered):
        if isinstance(step, tuple):
            kind, loop = step
            if kind == "entry":
                for carry in loop.carries:
                    if carry.init_frag is not None:
                        use(program.frag_slots[program.resolve(carry.init_frag)], index)
                for carry in loop.carries:
                    define(carry.slot, index)
            else:
                for carry in loop.carries:
                    source = copied.get((loop.index, carry.slot))
                    if source is None:
                        use(carry.slot, index)
                    else:
                        use(source, index)
                    define(carry.slot, index)
            continue
        if isinstance(step, Dot):
            for operand in (step.a, step.b):
                if operand.frag is not None:
                    loop_index = hoisted_exchange_loop(program, step, operand)
                    at = index if loop_index is None else spans[loop_index][0]
                    use(program.frag_slots[program.resolve(operand.frag)], at)
            if step.acc_frag is not None:
                use(program.frag_slots[step.acc_frag], index)
            define(step.slot, index)
        elif isinstance(step, Derived):
            for leaf in step.frags:
                use(program.frag_slots[leaf], index)
            define(step.slot, index)
        elif isinstance(step, (Store, Reduce)) and step.frag is not None:
            use(program.frag_slots[step.frag], index)
    return tuple(
        tuple(
            sorted(
                slot
                for slot, own in intervals.items()
                if any(first <= index <= last for first, last in own)
            )
        )
        for index in range(len(ordered))
    )


def _walk_depends(program: MmaDagProgram, pending: list[Node], earlier: Dot) -> bool:
    """Whether any node in ``pending`` transitively reaches ``earlier.node``
    through derived, reduction, or vector ops (without crossing dots)."""
    derived_by_node = {step.node: step for step in program.derived}
    reduce_by_node = {step.node: step for step in program.reduces}
    vec_by_node = {step.node: step for step in program.vec_ops}
    seen: set[Node] = set()
    while pending:
        node = program.resolve(pending.pop())
        if node is earlier.node:
            return True
        if node in seen:
            continue
        seen.add(node)
        derived = derived_by_node.get(node)
        if derived is not None:
            pending.extend(derived.frags)
            pending.extend(derived.vecs)
        reduce = reduce_by_node.get(node)
        if reduce is not None:
            if reduce.frag is not None:
                pending.append(reduce.frag)
            pending.extend(reduce.vecs)
        vec = vec_by_node.get(node)
        if vec is not None:
            pending.extend(vec.vecs)
    return False


def step_depends(program: MmaDagProgram, later: Dot | Derived, earlier: Dot) -> bool:
    """Whether ``later`` reads ``earlier``'s result (through fragments,
    accumulators or derived chains): the block builder then flushes the
    pending batch ahead of it, so the two never share a batch."""
    if isinstance(later, Derived):
        pending = [*later.frags, *later.vecs]
    else:
        pending = [
            operand.frag for operand in (later.a, later.b) if operand.frag is not None
        ]
        if later.acc_frag is not None:
            pending.append(later.acc_frag)
        pending.extend(later.acc_vecs)
    return _walk_depends(program, pending, earlier)


def _exchange_depends(program: MmaDagProgram, later: Dot, earlier: Dot) -> bool:
    """Whether ``later`` reads ``earlier``'s result in a way that unconditionally
    forces ``region_block_steps`` to flush the pending batch ahead of ``later``
    under every config (operand fragments, a prepared accumulator, accumulator
    vectors, or derived chains over ``earlier``'s fragment).

    Unlike ``step_depends``, plain in-place accumulation onto an accumulator
    (``not dot_prepares(later)``) is excluded because ``region_block_steps``
    may issue both dots in the same MMA batch with no commit wait between them,
    and absorbing pass-chain steps cannot remove any fragment-reading flush.
    """
    pending = [
        operand.frag for operand in (later.a, later.b) if operand.frag is not None
    ]
    if later.acc_frag is not None and dot_prepares(later):
        pending.append(later.acc_frag)
    pending.extend(later.acc_vecs)
    return _walk_depends(program, pending, earlier)


def exchange_phases(program: MmaDagProgram) -> dict[tuple[object, ...], int]:
    """The batch phase of the exchange tiles written inside a loop body
    (tile key -> phase); tiles of different phases of one loop share their
    bytes.  A tile's exchange is written in the block of its first consumer
    dot behind the previous batch's commit wait, and read by that batch's
    MMAs only, so two tiles may share bytes only when every consumer of the
    later one has a batch-flushing dependency (``_exchange_depends``) on every
    consumer of the earlier one: plain in-place accumulations into the same
    slot can share one batch with no commit wait between them and therefore
    keep distinct bytes.  The
    tiles are grouped in order of their first consumer: a tile that
    depends on every tile of every group opens a new phase; one that
    depends on every tile of every group but the last joins the last;
    any other keeps its own bytes.  wy's chain: Apow's two tiles (the
    squaring MMA) in phase 0, the squared Apow's and T's tiles (the
    accumulate MMA, which reads the squaring's result) in phase 1 -- 32 KB
    instead of 64.  Tiles read by several loops, by nested loops' dots or
    exchanged once ahead of the loop (``hoisted_exchange_loop``) take no
    phase."""
    consumers: dict[tuple[object, ...], list[Dot]] = {}
    loops: dict[tuple[object, ...], set[int]] = {}
    hoisted: set[tuple[object, ...]] = set()
    order: dict[Node, int] = {}
    for loop in program.loops:
        for position, step in enumerate(loop.steps):
            if isinstance(step, Dot):
                order[step.node] = position
    for dot in program.dots:
        for operand in (dot.a, dot.b):
            if operand.kind != "frag":
                continue
            key = tile_key(program, operand)
            consumers.setdefault(key, []).append(dot)
            loops.setdefault(key, set()).add(dot.loop)
            if hoisted_exchange_loop(program, dot, operand) is not None:
                hoisted.add(key)
    phases: dict[tuple[object, ...], int] = {}
    for loop in program.loops:
        keys = [
            key
            for key, where in loops.items()
            if where == {loop.index} and key not in hoisted
        ]
        keys.sort(key=lambda key: min(order[dot.node] for dot in consumers[key]))
        groups: list[list[tuple[object, ...]]] = []

        def after(later: tuple[object, ...], earlier: tuple[object, ...]) -> bool:
            return all(
                _exchange_depends(program, y, x)
                for x in consumers[earlier]
                for y in consumers[later]
            )

        for key in keys:
            before = [all(after(key, other) for other in group) for group in groups]
            if all(before):
                groups.append([key])
            elif groups and all(before[:-1]):
                groups[-1].append(key)
            else:
                continue
            phases[key] = len(groups) - 1
    return phases


def raw_overlays_tile(operand: Operand) -> bool:
    """Whether a converted operand's raw source tile lands on its own
    tile's bytes instead of a tile of its own: a 16-bit source widened into
    an fp32 (tf32) tile is half the tile's size, and the region emitter's
    widening pass reads every raw packet into registers behind a CTA
    barrier before any thread writes (``emit_convert_pass``), so the raw
    tile needs no bytes of its own -- 8 KB per ring slot of wy's w / u
    loops at C = 64."""
    load = operand.load
    return (
        load is not None and load.dtype.itemsize == 2 and operand.dtype == torch.float32
    )


def staging_copies(program: MmaDagProgram, store: Store) -> int:
    """Copies of a staged store's buffer.  A store in an innermost loop is
    double-buffered: the next iteration stages in while the TMA store of
    this one still reads.  A store in a loop with nested loops stages once
    per outer iteration, with a whole inner loop between the drain and the
    next stage-in -- the store thread waits for its groups' reads ahead of
    that stage-in (``emit_blocks``) and one buffer serves (gated dqkw's dW
    / dq / dk_as at [128, 32, 32, 64, 128]: 40 -> 20 KB of staging).  A
    root store drains within its segment: one buffer."""
    if store.loop >= 0 and program.loops[store.loop].innermost:
        return 2
    return 1


def region_items(
    program: MmaDagProgram,
) -> list[tuple[Tcgen05SmemItem, object]]:
    """The shared-memory items of ``program`` in a fixed order with their
    program payloads (the facts keep the items, the plan the payloads)."""
    items: list[tuple[Tcgen05SmemItem, object]] = []
    seen: set[tuple[object, ...]] = set()
    segments = root_segments(program)
    phases = exchange_phases(program)
    # An exchange tile lives in the frame of the loop whose dots read it
    # (sibling frames overlap), in the root frame when several loops do;
    # one read only by the root dots of one segment overlays the loop
    # frames.  In a loop frame the item's segment is the tile's batch
    # phase (``exchange_phases``): the phases of one loop overlay each
    # other.
    consumers: dict[tuple[object, ...], set[int]] = {}
    exchange_segments: dict[tuple[object, ...], set[int]] = {}
    for dot in program.dots:
        for operand in (dot.a, dot.b):
            if operand.kind == "frag":
                key = tile_key(program, operand)
                consumers.setdefault(key, set()).add(dot.loop)
                exchange_segments.setdefault(key, set()).add(segments.get(dot.node, -1))
    for dot in program.dots:
        for operand in (dot.a, dot.b):
            key = tile_key(program, operand)
            if key in seen:
                continue
            seen.add(key)
            rows_axis, cols_axis, _k_major = operand_geometry(program, operand)
            rows, cols = rows_axis.index, cols_axis.index
            es = operand.dtype.itemsize
            if operand.kind == "load":
                load = operand.load
                assert load is not None
                ring = program.is_ring(dot, operand)
                frame = program.operand_frame(dot, operand)
                items.append(
                    (
                        Tcgen05SmemItem(
                            ITEM_TILE, frame, rows, cols, es, 0 if ring else 1
                        ),
                        (dot, operand),
                    )
                )
                if load.dtype != operand.dtype and not raw_overlays_tile(operand):
                    # A root raw tile is converted in the prologue: dead
                    # once the loops run.  (A raw tile widened into an fp32
                    # tile lands on the tile's own bytes: no item.)
                    src_rows, src_cols = source_geometry(operand)
                    items.append(
                        (
                            Tcgen05SmemItem(
                                ITEM_RAW,
                                frame,
                                src_rows.index,
                                src_cols.index,
                                load.dtype.itemsize,
                                0 if ring else 1,
                                0 if frame < 0 else -1,
                            ),
                            (dot, operand),
                        )
                    )
            else:
                regions = consumers[key]
                frame = next(iter(regions)) if len(regions) == 1 else -1
                segment = phases.get(key, -1)
                if regions == {-1} and len(exchange_segments[key]) == 1:
                    segment = next(iter(exchange_segments[key]))
                items.append(
                    (
                        Tcgen05SmemItem(
                            ITEM_EXCHANGE,
                            frame,
                            rows,
                            cols,
                            es,
                            1,
                            segment,
                            pass_ring=program.chain_root(operand) is not None,
                        ),
                        (dot, operand),
                    )
                )
    # The tiles the derived passes read, by (load, loop): their aux items
    # stay in the layout under the pass route.
    pass_sources = {
        (access.node, step.loop)
        for chain in program.pass_chains.values()
        for step in chain
        for access in step.loads
    }
    slots_in_tmem = tmem_slots(program)
    for derived, access in aux_tile_loads(program):
        positions = access.tile_positions
        # A root tile overlays the loop frames (like a root raw tile settled
        # in the prologue) only when every root value reading it is computed
        # once, in the prologue segment ahead of every loop, into its
        # tensor-memory slot; a register-only value is recomputed wherever
        # it is read (``region_blocks``) and a later segment's reader finds
        # the frames live, so such a tile lives across the loops.
        root = derived.loop < 0
        segment = -1
        if root and all(
            segments.get(other.node, -1) == 0 and other.slot in slots_in_tmem
            for other in program.derived
            if other.loop < 0 and any(load.node is access.node for load in other.loads)
        ):
            segment = 0
        items.append(
            (
                Tcgen05SmemItem(
                    ITEM_AUX,
                    derived.loop,
                    access.dims[positions[0]].index,
                    access.dims[positions[1]].index,
                    access.dtype.itemsize,
                    1 if root else 0,
                    segment,
                    pass_source=(access.node, derived.loop) in pass_sources,
                ),
                (derived, access),
            )
        )
    for store in program.stores:
        # A root store's staging buffer drains within its segment.
        rows, cols = program.slots[program.frag_slots[store.frag]]
        items.append(
            (
                Tcgen05SmemItem(
                    ITEM_STAGING,
                    store.loop,
                    rows.index,
                    cols.index,
                    store.access.dtype.itemsize,
                    staging_copies(program, store),
                    segments.get(store.access.node, -1) if store.loop < 0 else -1,
                ),
                store,
            )
        )
    if region_needs_scratch(program):
        # One vector (at most the TMEM lane count of entries) per epilogue
        # warp; a program a cluster may split adds the exchange buffers of
        # the row sums along the split axis.
        copies = TCGEN05_EPILOGUE_WARPS
        if cluster_split_axis(program) is not None:
            copies += CLUSTER_EXCHANGE_COPIES
        items.append(
            (
                Tcgen05SmemItem(ITEM_SCRATCH, -1, -1, -1, 4, copies),
                None,
            )
        )
    return items


def region_live_rows(program: MmaDagProgram) -> Access | None:
    """The store whose row limits say which fragment rows exist, where the
    rows past them are dead: nothing the kernel stores depends on them.

    A query tile of a paged-attention batch folds ``q_block`` tokens of one
    sequence into its rows; the rows of the tokens past the sequence's last
    load as zero and their outputs are dropped (``RowLimit``).  Every
    fragment and vector of such a program runs along that one row axis, no
    dot contracts over it and no reduction crosses it, so a dead row
    feeds dead rows alone -- and an epilogue warp none of whose rows
    exists has no work: no tensor-memory read, no softmax, no exchange
    write (``Tcgen05RegionMmaDagEmitter.epi_header``).  A decode row of a
    mixed batch is one token of a 16- or 32-token tile: three of its four
    epilogue warps idle, which is what the other CTA on the SM runs on
    (64 decodes over 4096 keys at 64-row tiles, B200: 1.63 us an iteration
    against 1.12 for one decode alone).

    The rows that exist are a prefix of the tile (``RowLimit`` is monotone
    in the row), so a warp is live iff its first row exists.  None: no
    such store, or some row may reach a live value."""
    if not program.slots or not program.stores:
        return None
    rows = {rows_axis.index for rows_axis, _cols in program.slots}
    if len(rows) != 1 or any(
        rows_axis.index == cols_axis.index for rows_axis, cols_axis in program.slots
    ):
        return None
    (row,) = rows
    if (
        any(dot.k.index == row for dot in program.dots)
        or any(step.frag is None or step.orient != "rows" for step in program.reduces)
        or program.scans
        or program.vec_stores
        or cluster_split_axis(program) is not None
        or any(
            slot.axis is None or slot.axis.index != row for slot in program.vec_slots
        )
    ):
        return None
    limits = None
    for store in program.stores:
        row_map = store.access.row_map
        if (
            row_map is None
            or not row_map.limits
            or row_map.loops
            or store.loop >= 0
            or store.swap
            or (limits is not None and row_map.limits != limits)
        ):
            return None
        limits = row_map.limits
    return program.stores[0].access


def region_needs_scratch(program: MmaDagProgram) -> bool:
    """Whether the program's vectors may pass through the vector scratch:
    a column reduction's partials, a reduction of a vector, a cluster's
    exchange of row sums, or a vector read beside a fragment in another
    layout than its own (``Tcgen05RegionMmaDagEmitter.frag_vec``).  A
    program whose every vector runs along the one row axis all its
    fragments share, fed by row reductions of fragments alone (the running
    maximum and denominator of an online softmax), keeps each vector in the
    register of the thread holding its row: it reads no scratch, and its
    2 KB are what keeps a [128, 64] attention tile's 114688 B of tiles
    above half an SM's shared memory -- one CTA per SM instead of two."""
    if not program.vec_slots:
        return False
    if cluster_split_axis(program) is not None:
        return True
    if any(step.frag is None or step.orient != "rows" for step in program.reduces):
        return True
    rows = {rows_axis.index for rows_axis, _cols in program.slots}
    if len(rows) != 1 or any(
        rows_axis.index == cols_axis.index for rows_axis, cols_axis in program.slots
    ):
        return True
    (row,) = rows
    return any(
        slot.axis is None or slot.axis.index != row for slot in program.vec_slots
    )


def root_segments(program: MmaDagProgram) -> dict[Node, int]:
    """The root segment (the k-th run of root steps between the loops) of
    every root dot, root derived value and root store (by its access
    node)."""
    result: dict[Node, int] = {}
    segment = 0
    for step in program.body:
        if isinstance(step, Loop):
            segment += 1
        elif isinstance(step, (Dot, Derived)):
            result[step.node] = segment
        elif isinstance(step, Store):
            result[step.access.node] = segment
    return result


def item_bytes(item: Tcgen05SmemItem, resolved: Sequence[int]) -> int:
    """Bytes of one copy of ``item`` (aligned to the swizzle atom row)."""
    if item.kind == ITEM_SCRATCH:
        return SCRATCH_ENTRIES * item.elem_bytes
    cols = resolved[item.cols]
    if item.halved:
        # The pair split's B tile: half of the columns per CTA.
        cols //= 2
    return _align(resolved[item.rows] * cols * item.elem_bytes, SLAB_ALIGNMENT)


@dataclasses.dataclass(frozen=True)
class RegionLayout:
    # Item -> byte offset: absolute for single / multi-copy items, within
    # the ring slot for ring items.
    offsets: tuple[int, ...]
    ring_base: dict[int, int]
    ring_bytes: dict[int, int]
    total: int


def persistent_items(
    items: Sequence[Tcgen05SmemItem],
) -> tuple[Tcgen05SmemItem, ...]:
    """The region items of a persistent launch (``cute_mma_dag_persistent``
    on a region program): a root item of one segment lives across the
    whole tile instead of overlaying the loop frames, because the next
    tile's ring prologue and root group land in those frames while this
    tile's root segments still run (``Tcgen05RegionMmaDagEmitter.render``)."""
    return tuple(
        dataclasses.replace(item, segment=-1)
        if item.frame < 0 and item.segment >= 0
        else item
        for item in items
    )


def region_layout(
    items: Sequence[Tcgen05SmemItem],
    loops: Sequence[LoopFacts],
    resolved: Sequence[int],
    stages: int,
    skip: frozenset[int] = frozenset(),
    persistent: bool = False,
) -> RegionLayout:
    """Frame layout: a loop's items follow the frames of the loops nested
    in it (sibling frames share one extent); a frame's ring (every ring
    item of the loop, one slot per stage) comes before its other items.
    The root items of one segment (``Tcgen05SmemItem.segment``) overlay the
    loop frames from the top of their extent (each segment packs its own
    from there, the frames are dead while they are live); the extent grows
    only when a segment's pack is larger than the frames.  A loop frame's
    items with a segment are its exchange tiles' batch phases
    (``exchange_phases``): every phase packs from the same offset behind
    the ring, the frame grows by the largest.  The items at the ``skip``
    indices take no space (offset -1).  A persistent launch keeps every
    root item beside the frames (``persistent_items``) and gives the
    top-level loops disjoint frames: a root ring loop's next-tile prologue
    lands in its ring slots at the loop's exit
    (``Tcgen05RegionMmaDagEmitter.emit_next_tile_prologue``), while the tile's
    other top-level loops still run -- and the next tile's earlier loops
    run ahead of it -- in theirs."""
    if persistent:
        items = persistent_items(items)
    children: dict[int, list[int]] = {}
    for index, loop in enumerate(loops):
        children.setdefault(loop.parent, []).append(index)
    offsets = [0] * len(items)
    ring_base: dict[int, int] = {}
    ring_bytes: dict[int, int] = {}

    def layout(frame: int, base: int) -> int:
        if persistent and frame < 0:
            offset = base
            for child in children.get(frame, ()):
                offset = layout(child, offset)
        else:
            offset = max(
                (layout(child, base) for child in children.get(frame, ())),
                default=base,
            )
        if frame < 0:
            packs: dict[int, int] = {}
            for index, item in enumerate(items):
                if index in skip or item.frame != frame or item.segment < 0:
                    continue
                packs[item.segment] = (
                    packs.get(item.segment, 0)
                    + item_bytes(item, resolved) * item.copies
                )
            offset = max(offset, *packs.values()) if packs else offset
            tops = dict.fromkeys(packs, offset)
            for index, item in enumerate(items):
                if index in skip or item.frame != frame or item.segment < 0:
                    continue
                tops[item.segment] -= item_bytes(item, resolved) * item.copies
                offsets[index] = tops[item.segment]
        slot = 0
        for index, item in enumerate(items):
            if index in skip:
                offsets[index] = -1
            elif item.frame == frame and item.copies == 0:
                offsets[index] = slot
                slot += item_bytes(item, resolved)
        if slot:
            ring_base[frame] = offset
            ring_bytes[frame] = slot
            offset += slot * stages
        if frame >= 0:
            phase_tops: dict[int, int] = {}
            for index, item in enumerate(items):
                if index in skip or item.frame != frame or item.segment < 0:
                    continue
                offsets[index] = phase_tops.get(item.segment, offset)
                phase_tops[item.segment] = (
                    offsets[index] + item_bytes(item, resolved) * item.copies
                )
            offset = max(offset, *phase_tops.values()) if phase_tops else offset
        for index, item in enumerate(items):
            if index in skip or item.segment >= 0:
                continue
            if item.frame == frame and item.copies != 0:
                offsets[index] = offset
                offset += item_bytes(item, resolved) * item.copies
        return offset

    total = layout(-1, 0)
    return RegionLayout(tuple(offsets), ring_base, ring_bytes, total)


def region_aux_skip(
    items: Sequence[Tcgen05SmemItem],
    loops: Sequence[LoopFacts],
    resolved: Sequence[int],
    stages: int,
    capacity: int,
    loads: str = MMA_DAG_LOADS_TMA,
    derived: str = MMA_DAG_DERIVED_EXCHANGE,
    persistent: bool = False,
) -> frozenset[int]:
    """The aux items left out of the layout: all of them under the ``lane``
    loads mode; under ``tma`` the largest ring footprints first until the
    layout (with its barriers) fits ``capacity`` (0: unlimited).  The tiles
    a derived pass reads (``pass_source``) stay under the ``pass`` route:
    a layout that needs them out is over capacity.  ``persistent``: the
    persistent launch's layout (``persistent_items``)."""
    aux = [index for index, item in enumerate(items) if item.kind == ITEM_AUX]
    if loads != MMA_DAG_LOADS_TMA:
        return frozenset(aux)
    if derived != MMA_DAG_DERIVED_EXCHANGE:
        aux = [index for index in aux if not items[index].pass_source]
    skip: set[int] = set()
    barriers = 8 * (stages * len(loops) + len(loops) + 2) + 16
    while capacity and aux:
        layout = region_layout(
            items, loops, resolved, stages, frozenset(skip), persistent
        )
        if layout.total + barriers <= capacity:
            break
        largest = max(
            aux, key=lambda index: (item_bytes(items[index], resolved), index)
        )
        aux.remove(largest)
        skip.add(largest)
    return frozenset(skip)


def side_stage_candidates(
    program: MmaDagProgram, sizes: Sequence[int]
) -> tuple[tuple[Node, int], ...]:
    """The side vectors a CTA can widen once into shared memory, as (load
    node, columns of the CTA's tile): loop-invariant one-dim 16-bit loads
    along a fragment's column axis (``weight[:]`` in a row epilogue).

    Every epilogue thread otherwise loads the 16-byte global packets of its
    columns, unpacks them and converts each element: two conversions per
    output element and thread for a weight and a bias, a fifth of the split
    epilogue's instructions on matmul_layernorm, and global loads under the
    output's TMA store.  Staged, thread ``t`` widens column ``t`` behind the
    first ring prologue (under the first tiles' latency) and the epilogue
    reads fp32 packets from shared memory: matmul_layernorm at 2048^3,
    fp16, GB300, 8 x 256 columns under the split epilogue, 1.7 -> 1.1 us
    from the round's totals to the staged row.  None in a program with a
    root guard, a runtime-range loop or a row-mapped tile
    (``MmaDagProgram.region_forms``), whose first loop may run no trip
    and whose columns are no thread index of a contiguous vector."""
    return tuple((node, sizes[axis]) for node, axis in _side_vector_loads(program))


def _side_vector_loads(program: MmaDagProgram) -> list[tuple[Node, int]]:
    """The loads ``side_stage_candidates`` describes, with the index of the
    tile axis each runs along."""
    from ...language import memory_ops

    if program.region_forms:
        return []
    columns = {cols.index for _rows, cols in program.slots}
    result = []
    for access in program.accesses:
        node = access.node
        if node.op != "call_function" or node.target is not memory_ops.load:
            continue
        if (
            access.grouped
            or len(access.dims) != 1
            or len(access.tile_dims) != 1
            or access.windows
            or access.dtype not in (torch.float16, torch.bfloat16)
            or program.level(access) >= 0
        ):
            continue
        axis = access.tile_dims[0]
        if axis.index in columns:
            result.append((node, axis.index))
    return result


def region_side_vectors(program: MmaDagProgram) -> bool:
    """Whether the program loads a side vector that a CTA can stage
    (``side_stage_candidates``): ``cute_mma_dag_side`` has a subject."""
    return bool(_side_vector_loads(program))


# What a region kernel allocates beside its layout and the barriers that
# ``plan_tcgen05_regions`` counts into its shared memory: the cluster
# reduction's two barriers (16 bytes), the lookahead loop's three (24) and
# the padding ahead of the first 16-byte aligned staged vector (up to 12).
# The staged side vectors keep this much clear of the capacity and of the
# next occupancy boundary.
SIDE_STAGE_SLACK_BYTES = 64


def side_stage_bytes(side: Sequence[tuple[Node, int]]) -> int:
    """Shared memory of the staged side vectors (fp32, 16-byte packets)."""
    return sum(_align(cols * 4, 16) for _node, cols in side)


def region_barrier_bytes(tc: Tcgen05Facts, stages: int, mma_warp: bool = False) -> int:
    """The mbarriers (one per ring slot, one more per slot of a streamed
    loop -- two more under the MMA warp, ``md_ready`` -- one per staged
    region, the commit barrier) and the TMEM slot."""
    streamed = tc.streamed_loops * (2 if mma_warp else 1)
    # (One more per loop the lookahead may run ahead: its first dot's tiles.)
    return (
        8
        * (
            stages * (tc.ring_loops + streamed)
            + tc.staged_regions
            + len(tc.ahead_loops)
            + 1
        )
        + 16
    )


def region_smem_bytes(
    facts: CuteMmaDagFacts,
    resolved: Sequence[int],
    stages: int,
    loads: str = MMA_DAG_LOADS_TMA,
    derived: str = MMA_DAG_DERIVED_EXCHANGE,
    persistent: bool = False,
    mma_warp: bool = False,
    pair: bool = False,
) -> int:
    """The shared memory of the resolved sizes under ``loads`` (``tma``
    keeps the aux tiles that fit, so the ``lane`` footprint is never
    larger and a config is legal under one mode iff under the other) and
    the ``cute_mma_dag_derived`` route ``derived`` (a pass chain's tile
    is a ring tile under ``pass``); ``persistent``: the persistent launch's
    layout, whose root items never overlay the frames; ``mma_warp``: the
    streamed loops' ``md_ready`` barriers; ``pair``: the pair split's
    layout (``pair_items``) and its dealloc barrier."""
    tc = facts.tcgen05
    assert tc is not None
    items = derived_items(tc.items, derived)
    if pair:
        items = pair_items(items, tc.pair_item)
    skip = region_aux_skip(
        items,
        facts.loops,
        resolved,
        stages,
        facts.smem_capacity or 0,
        loads,
        derived,
        persistent,
    )
    layout = region_layout(items, facts.loops, resolved, stages, skip, persistent)
    return (
        layout.total
        + region_barrier_bytes(tc, stages, mma_warp)
        + (PAIR_BARRIER_BYTES if pair else 0)
    )


def region_tmem_layout(
    facts: CuteMmaDagFacts,
    resolved: Sequence[int],
    split: bool = False,
    lookahead: bool = False,
    extra_conflicts: Collection[tuple[int, int]] = (),
) -> tuple[dict[int, int], int]:
    """TMEM column of every TMEM-resident slot and the columns used: slots
    that are never live together (the planner's live groups, plus the pairs
    the facts name) share columns -- wy's six 64-column slots fit in 192
    instead of 384, two CTAs per SM instead of one.  ``split``: the split
    epilogue's register budget decides the resident carries; ``lookahead``:
    the ring loop's dot slot spans twice its columns (its result alternates
    by iteration parity) and shares them with no other slot;
    ``extra_conflicts``: the pairs a config's operand routes add
    (``tmem_route_conflicts``)."""
    tc = facts.tcgen05
    assert tc is not None
    conflicts: set[tuple[int, int]] = set(tc.tmem_conflicts)
    conflicts.update(extra_conflicts)
    conflicts.update((b, a) for a, b in extra_conflicts)
    lookahead = lookahead and tc.lookahead_slot >= 0
    if lookahead:
        for other in tc.tmem_slots:
            if other != tc.lookahead_slot:
                conflicts.add((tc.lookahead_slot, other))
                conflicts.add((other, tc.lookahead_slot))
    live_groups = tc.live_groups if tc.live_groups is not None else facts.live_groups
    for group in live_groups:
        for a in group:
            for b in group:
                if a != b:
                    conflicts.add((a, b))
    placed: dict[int, tuple[int, int]] = {}
    total = 0
    resident = resident_slots(tc, resolved, split)
    for slot in tc.tmem_slots:
        if slot in resident:
            continue
        _rows, cols = facts.frags[slot]
        width = _align(resolved[cols], TCGEN05_SLOT_ALIGN)
        if lookahead and slot == tc.lookahead_slot:
            width *= 2
        busy = sorted(
            span
            for other, span in placed.items()
            if (slot, other) in conflicts or (other, slot) in conflicts
        )
        column = 0
        # A loop output computed in another slot takes its carry's columns
        # when the two never conflict (the carry is dead from its last read
        # to the copy, which then vanishes) and the carry is placed already.
        for output, carry in tc.tmem_aliases:
            if output != slot or carry not in placed:
                continue
            if (slot, carry) in conflicts or (carry, slot) in conflicts:
                continue
            start, end = placed[carry]
            if end - start == width and not any(
                start < other_end and other_start < end
                for other_start, other_end in busy
            ):
                column = start
                break
        else:
            for start, end in busy:
                if column + width <= start:
                    break
                column = max(column, end)
        placed[slot] = (column, column + width)
        total = max(total, column + width)
    return {slot: span[0] for slot, span in placed.items()}, total


def region_tmem_columns(
    facts: CuteMmaDagFacts,
    resolved: Sequence[int],
    split: bool = False,
    lookahead: bool = False,
) -> int:
    return region_tmem_layout(facts, resolved, split=split, lookahead=lookahead)[1]


def region_touched_slots(
    program: MmaDagProgram,
) -> tuple[dict[int, set[int]], dict[int, list[int]], Callable[[int], set[int]]]:
    """Per region (a loop index, -1 the root) the slots it touches -- the
    dots' results and accumulators, the fragments their operands exchange
    (a hoisted exchange reads at the root), the derived values' slots and
    inputs, the stored and reduced fragments, the loop carries and, in the
    parent, the carry seeds -- with every loop's ancestor chain and
    ``closure(region)``, the slots touched anywhere in a region's subtree."""
    touched: dict[int, set[int]] = {}
    for dot in program.dots:
        if dot.acc_slot is not None:
            touched.setdefault(dot.loop, set()).add(dot.acc_slot)
        touched.setdefault(dot.loop, set()).add(dot.slot)
        for operand in (dot.a, dot.b):
            if operand.frag is not None:
                region = dot.loop
                if hoisted_exchange_loop(program, dot, operand) is not None:
                    region = -1
                touched.setdefault(region, set()).add(program.frag_slots[operand.frag])
    for derived in program.derived:
        touched.setdefault(derived.loop, set()).add(derived.slot)
        touched[derived.loop].update(program.frag_slots[frag] for frag in derived.frags)
    for store in program.stores:
        touched.setdefault(store.loop, set()).add(program.frag_slots[store.frag])
    for reduce in program.reduces:
        if reduce.frag is not None:
            touched.setdefault(reduce.loop, set()).add(program.frag_slots[reduce.frag])
    for loop in program.loops:
        touched.setdefault(loop.index, set()).update(
            carry.slot for carry in loop.carries
        )
        for carry in loop.carries:
            if carry.init_frag is not None:
                # The seed is read at the loop's entry, in the parent region
                # (the init loads every seed before it writes a carry, so a
                # seed and the carries it seeds may share columns).
                touched.setdefault(loop.parent, set()).add(
                    program.frag_slots[program.resolve(carry.init_frag)]
                )
    ancestors: dict[int, list[int]] = {-1: []}
    for loop in program.loops:
        chain = [loop.index]
        parent = loop.parent
        while parent >= 0:
            chain.append(parent)
            parent = program.loops[parent].parent
        ancestors[loop.index] = chain
    children: dict[int, list[int]] = {}
    for loop in program.loops:
        children.setdefault(loop.parent, []).append(loop.index)

    def closure(region: int) -> set[int]:
        slots = set(touched.get(region, ()))
        for child in children.get(region, ()):
            slots |= closure(child)
        return slots

    return touched, ancestors, closure


def _plain_fragment(operand: Operand) -> bool:
    """A fragment operand exchanged as the registers (and tensor memory)
    hold it: no pointwise value over it, no transposed producer folded in,
    no flipped dot.  (``operand_geometry`` says whether the tensor core
    reads the tile K-major or MN-major.)"""
    return (
        operand.kind == "frag"
        and operand.frag is not None
        and not operand.pointwise
        and not operand.swap
        and not operand.flip
    )


def tmem_a_slot_rewriters(program: MmaDagProgram, dot: Dot, slot: int) -> list[Dot]:
    """The dots behind ``dot`` in its region whose result or accumulator is
    ``slot``: a state read as an A operand and updated in place later in
    the same loop body (``o = dot(s, w); s = dot(q, k^T, acc=s)``, plain or
    rescaled).  Such a dot may share ``dot``'s MMA batch
    (``region_block_steps``: a later dot independent of the pending
    batch's results joins it) -- its accumulator preparation rewrites the
    slot ahead of the batch, or its MMA read-modify-writes the slot while
    the batch runs -- which the exchange schedule never saw (the tile was
    read ahead of the batch).  Reading the slot from tensor memory needs
    the slot untouched until ``dot``'s commit is waited, so the A route
    refuses it.  Every dot behind ``dot`` in the region counts, whichever
    block the emitter gives the two (the blocks depend on the plan's
    absorbed derived steps): the next block's work and every batch issue
    wait the pending commit, so a writer behind one is ordered anyway, and
    a writer ahead of ``dot`` is its producer (``dot`` reads what it wrote:
    a later batch).  Dots of other regions never share the batch (a loop's
    first block, its ring prologue and its exit wait the latest commit).
    """
    steps = program.body if dot.loop < 0 else program.loops[dot.loop].steps
    index = next(i for i, step in enumerate(steps) if step is dot)
    return [
        step
        for step in steps[index + 1 :]
        if isinstance(step, Dot) and slot in (step.slot, step.acc_slot)
    ]


def tmem_a_candidates(program: MmaDagProgram) -> tuple[tuple[Dot, Operand], ...]:
    """The ``(dot, A operand)`` pairs whose A operand the tensor core may
    read from tensor memory instead of an exchange tile (the config-free
    part; ``plan_tcgen05_regions`` keeps the ones whose slot holds tensor
    memory at the config): an fp32 (tf32) dot whose A operand is a plain
    fragment -- a dot result or a carry, no pointwise value over it, read
    K-major as the registers hold it, so the fragment's accumulator layout
    in tensor memory is the A operand's (the same fp32 words the exchange
    tile would carry; the MMA truncates them to tf32 either way) -- in a
    loop the streamed ring and the lookahead schedule do not take (both
    issue batches without waiting the previous one's commit, so an operand
    an earlier batch produced is not final in tensor memory), whose slot
    no dot behind it in the region writes or accumulates from
    (``tmem_a_slot_rewriters``: it could do so inside the dot's own
    batch)."""
    streamed = streamed_loop_candidates(program)
    ahead = region_lookahead(program)
    ahead_loop = ahead[0] if ahead is not None else -1
    in_tmem = set(tmem_slots(program))
    found: list[tuple[Dot, Operand]] = []
    for dot in program.dots:
        operand = dot.a
        if dot.transposed or operand.dtype != torch.float32:
            continue
        if not _plain_fragment(operand):
            continue
        rows, cols, k_major = operand_geometry(program, operand)
        # The fragment's whole slot is the [M, K] operand: its rows the
        # dot's M, its columns the dot's K.
        if not k_major or (rows.index, cols.index) != (dot.rows.index, dot.k.index):
            continue
        if dot.loop >= 0 and (dot.loop in streamed or dot.loop == ahead_loop):
            continue
        frag = program.resolve(cast("Node", operand.frag))
        slot = program.frag_slots[frag]
        if slot not in in_tmem or slot == dot.slot:
            continue
        if tmem_a_slot_rewriters(program, dot, slot):
            continue
        found.append((dot, operand))
    return tuple(found)


def shared_operand_dots(program: MmaDagProgram) -> tuple[Dot, ...]:
    """The fp32 dots ``X @ X`` over one plain fragment: the K-major A tile
    and the MN-major B tile hold the same row-major matrix (the B tile
    under the 32-byte-unit swizzle, which a K-major descriptor of that
    layout type reads as well), so the dot exchanges one tile.  Only where
    no other dot reads either tile (its bytes may be overlaid by another
    batch phase of the loop)."""
    consumers: dict[tuple[object, ...], int] = {}
    for dot in program.dots:
        for operand in (dot.a, dot.b):
            if operand.kind == "frag":
                key = tile_key(program, operand)
                consumers[key] = consumers.get(key, 0) + 1
    found: list[Dot] = []
    for dot in program.dots:
        a, b = dot.a, dot.b
        if dot.transposed or a.dtype != torch.float32 or b.dtype != torch.float32:
            continue
        if not (_plain_fragment(a) and _plain_fragment(b)):
            continue
        a_rows, a_cols, a_k_major = operand_geometry(program, a)
        b_rows, b_cols, b_k_major = operand_geometry(program, b)
        if not a_k_major or b_k_major:
            continue
        if program.resolve(cast("Node", a.frag)) is not program.resolve(
            cast("Node", b.frag)
        ):
            continue
        if (a_rows.index, a_cols.index) != (b_rows.index, b_cols.index):
            continue
        a_key, b_key = tile_key(program, a), tile_key(program, b)
        if a_key == b_key or consumers[a_key] != 1 or consumers[b_key] != 1:
            continue
        found.append(dot)
    return tuple(found)


def tmem_route_conflicts(
    program: MmaDagProgram, routed: Sequence[tuple[Dot, int]]
) -> set[tuple[int, int]]:
    """The slot pairs that must not share tensor-memory columns when the
    dots of ``routed`` read the paired slot as their A operand from tensor
    memory: the slot stays live until the MMA reads it, past the exchange
    point the planner's liveness assumed -- so it conflicts with the result
    and accumulator of every dot of its region (the batches reorder a
    region) and, read inside a loop that does not define it, with every
    slot touched anywhere in the outermost such loop."""
    touched, ancestors, closure = region_touched_slots(program)
    defined: dict[int, int] = {}
    for dot in program.dots:
        defined[dot.slot] = dot.loop
    for derived in program.derived:
        defined[derived.slot] = derived.loop
    for loop in program.loops:
        for carry in loop.carries:
            defined[carry.slot] = loop.index
    pairs: set[tuple[int, int]] = set()

    def conflict(a: int, b: int) -> None:
        if a != b:
            pairs.add((min(a, b), max(a, b)))

    for dot, slot in routed:
        for other in program.dots:
            if other.loop != dot.loop:
                continue
            conflict(slot, other.slot)
            if other.acc_slot is not None:
                conflict(slot, other.acc_slot)
        definition = defined.get(slot, -1)
        holders = {definition, *ancestors[definition]}
        outermost = None
        for loop in ancestors[dot.loop]:
            if loop in holders:
                break
            outermost = loop
        if outermost is not None:
            for other in closure(outermost):
                conflict(slot, other)
    return pairs


def tmem_conflicts(program: MmaDagProgram) -> tuple[tuple[int, int], ...]:
    """Slot pairs beyond the live groups that must not share columns: a
    dot's accumulator and its result, and
    -- because the batches reorder a region (a later dot independent of the
    pending batch joins it, a derived value independent of it is hoisted
    ahead of the batch's exchanges, work reading the batch's results waits
    for the next block) -- the result slot of a dot or derived value that
    may move up to an earlier dot's position against every slot live
    anywhere between the two in program order (bwd_o_kda's ``dA`` and
    ``dv_new`` dots issue in one batch while the work between them, reading
    ``dA``, is deferred; a derived value after a batch dot is stored to
    tensor memory before the dot's operands are read from it).  A step
    moves only when it does not read the earlier dot's result (through
    fragments, accumulators or derived values), so a dependent pair keeps
    the program-order liveness.  A slot defined
    outside a loop and read inside it is live throughout the outermost such
    loop (every iteration reads it again), beyond the planner's linear
    liveness: it conflicts with every slot touched anywhere in that loop.
    A hoisted exchange (``hoisted_exchange_loop``) reads its fragment's slot
    at the root, ahead of the loop, not where the dot runs."""
    pairs: set[tuple[int, int]] = set()

    def conflict(a: int, b: int) -> None:
        if a != b:
            pairs.add((min(a, b), max(a, b)))

    def exchange_region(dot: Dot, operand: Operand) -> int:
        # A hoisted exchange reads the fragment's slot at the root, ahead of
        # the loop (``hoisted_exchange_loop``), not where the dot runs.
        if hoisted_exchange_loop(program, dot, operand) is not None:
            return -1
        return dot.loop

    copied = {
        (loop.index, carry.slot): source
        for loop, carry, source in copied_carries(program)
    }
    for dot in program.dots:
        if dot.acc_slot is not None:
            conflict(dot.acc_slot, dot.slot)
    # A slot defined in one region and read in a loop that does not contain
    # the definition is read again by every iteration of the outermost such
    # loop: live throughout it, so it conflicts with every slot touched
    # anywhere in that loop (the planner's liveness is linear and ends it at
    # the read; pk_h1: a root carry read by an inner loop's dot shared its
    # columns with a fresh dot of the enclosing loop).
    _touched, ancestors, closure = region_touched_slots(program)

    defined: dict[int, int] = {}
    uses: dict[int, set[int]] = {}
    for dot in program.dots:
        defined[dot.slot] = dot.loop
        for operand in (dot.a, dot.b):
            if operand.frag is not None:
                uses.setdefault(program.frag_slots[operand.frag], set()).add(
                    exchange_region(dot, operand)
                )
        if dot.acc_slot is not None:
            uses.setdefault(dot.acc_slot, set()).add(dot.loop)
    for derived in program.derived:
        defined[derived.slot] = derived.loop
        for frag in derived.frags:
            uses.setdefault(program.frag_slots[frag], set()).add(derived.loop)
    for store in program.stores:
        uses.setdefault(program.frag_slots[store.frag], set()).add(store.loop)
    for reduce in program.reduces:
        if reduce.frag is not None:
            uses.setdefault(program.frag_slots[reduce.frag], set()).add(reduce.loop)
    for loop in program.loops:
        for carry in loop.carries:
            source = copied.get((loop.index, carry.slot))
            # A copied carry is redefined inside its loop (the copy at the
            # iteration's end), so within that loop its liveness is the
            # linear one: from the entry to its last read; the copy reads
            # the output slot in the loop.
            defined[carry.slot] = loop.parent if source is None else loop.index
            uses.setdefault(carry.slot, set()).add(loop.index)
            if source is not None:
                uses.setdefault(source, set()).add(loop.index)
            if carry.init_frag is not None:
                uses.setdefault(
                    program.frag_slots[program.resolve(carry.init_frag)], set()
                ).add(loop.parent)
    for slot, regions in uses.items():
        definition = defined.get(slot, -1)
        holders = {definition, *ancestors[definition]}
        for region in regions:
            outermost = None
            for loop in ancestors[region]:
                if loop in holders:
                    break
                outermost = loop
            if outermost is not None:
                for other in closure(outermost):
                    conflict(slot, other)
    # The region emitter's flat program order (``region_flat``), the live
    # sets at its positions, each step's region: a loop body, or the k-th
    # root segment between the loops.
    live = region_live_slots(program)
    ordered, _spans = region_flat(program)

    def depends(later: Dot | Derived, earlier: Dot) -> bool:
        return step_depends(program, later, earlier)

    # The moving elements of a batch (``region_blocks``): a later dot
    # independent of the pending batch joins it, and a derived value
    # independent of it is hoisted into the block's epilogue work, written
    # to tensor memory ahead of the batch's exchanges and rescales, which
    # read their sources after it.  Either lands at the earlier dot's
    # position, so its slot conflicts with every slot live between the two.
    # A derived value independent of every dot from the head on is hoisted
    # into the head's block: its store also precedes the head dot's own
    # operand and accumulator reads (live through the position before the
    # dot only; a hoisted operand is exchanged at the root, not there).
    dots = [
        (index, region, step)
        for index, (region, step) in enumerate(ordered)
        if isinstance(step, Dot)
    ]
    movers = [
        (index, region, step)
        for index, (region, step) in enumerate(ordered)
        if isinstance(step, (Dot, Derived))
    ]
    for ia, region_a, earlier in dots:
        for ib, region_b, later in movers:
            if ib <= ia or region_b != region_a or depends(later, earlier):
                continue
            for index in range(ia, ib + 1):
                for slot in live[index]:
                    conflict(later.slot, slot)
            if isinstance(later, Derived) and not any(
                depends(later, between)
                for ik, region_k, between in dots
                if ia < ik < ib and region_k == region_a
            ):
                for operand in (earlier.a, earlier.b):
                    if (
                        operand.frag is not None
                        and hoisted_exchange_loop(program, earlier, operand) is None
                    ):
                        conflict(later.slot, program.frag_slots[operand.frag])
                if earlier.acc_frag is not None:
                    conflict(later.slot, program.frag_slots[earlier.acc_frag])
    return tuple(sorted(pairs))


def region_facts(program: MmaDagProgram) -> Tcgen05Facts | None:
    """The tcgen05 facts of a region program (None: declined)."""
    if region_program_reason(program) is not None:
        return None
    items = tuple(item for item, _payload in region_items(program))
    tiles: list[Tcgen05TileFacts] = []
    exchanges: list[Tcgen05ExchangeFacts] = []
    for item, payload in region_items(program):
        if item.kind == ITEM_TILE:
            dot, operand = cast("tuple[Dot, Operand]", payload)
            load = operand.load
            assert load is not None
            boxes = folded_boxes(load) if load.row_map is not None else (0, 0)
            # (``region_program_reason`` refused a tile without boxes.)
            assert boxes is not None
            tiles.append(
                Tcgen05TileFacts(
                    rows=item.rows,
                    cols=item.cols,
                    elem_bytes=item.elem_bytes,
                    source_bytes=load.dtype.itemsize,
                    region=REGION_LOOP if dot.loop >= 0 else REGION_EPILOGUE,
                    mn_major=tile_mn_major(program, operand),
                    passed=operand.pointwise or load.dtype != operand.dtype,
                    box_rows=boxes[0],
                    boxes=boxes[1],
                )
            )
        elif item.kind == ITEM_EXCHANGE:
            dot, operand = cast("tuple[Dot, Operand]", payload)
            exchanges.append(
                Tcgen05ExchangeFacts(
                    slot=program.frag_slots[cast("Node", operand.frag)],
                    rows=item.rows,
                    cols=item.cols,
                    elem_bytes=item.elem_bytes,
                    region=REGION_LOOP if dot.loop >= 0 else REGION_EPILOGUE,
                    mn_major=tile_mn_major(program, operand),
                )
            )
    derived_cols = tuple(
        (
            *(program.slots[program.frag_slots[frag]][1].index for frag in step.frags),
            step.cols.index,
        )
        for step in program.derived
    )
    ring_loops = sum(1 for loop in program.loops if program.loop_has_ring(loop.index))
    staged_regions = len(
        {
            program.level(operand.load)
            for dot in program.dots
            for operand in (dot.a, dot.b)
            if operand.load is not None and not program.is_ring(dot, operand)
        }
    )
    lookahead_loop, lookahead_slot = region_lookahead(program) or (-1, -1)
    pair = region_pair(program)
    pair_item = -1
    pair_direct = pair is not None and pair_operands_direct(
        CompileEnvironment.current(), pair[0]
    )
    if pair is not None:
        # (The two operands load different tensors: each has its own item.)
        pair_item = next(
            index
            for index, (item, payload) in enumerate(region_items(program))
            if item.kind == ITEM_TILE
            and cast("tuple[Dot, Operand]", payload)[1] is pair[1]
        )
    # The persistent tile loop issues the next tile's prologue of every
    # root ring loop under this tile's epilogue: a root loop whose bounds
    # are not static (``hl.grid`` over loaded offsets) has no prologue to
    # issue ahead.
    persistent_reason = None
    if any(
        loop.parent < 0 and not loop.axes and loop.static_trip is None
        for loop in program.loops
    ):
        persistent_reason = (
            f"{MMA_DAG_PERSISTENT_KEY}: the next tile's ring prologue needs a "
            "static trip count on the root loops"
        )
    if program.guard is not None or any(
        loop.step is not None for loop in program.loops
    ):
        # A guarded body runs between one CTA's setup and teardown, and a
        # loop over a runtime range has no trip count to issue ahead with.
        persistent_reason = (
            f"{MMA_DAG_PERSISTENT_KEY}: a root guard or a tile loop over a "
            "runtime range keeps one tile per CTA"
        )
    return Tcgen05Facts(
        tiles=tuple(tiles),
        exchanges=tuple(exchanges),
        loop_stores=(),
        epilogue_stores=(),
        derived_cols=derived_cols,
        general_loop=True,
        regions=True,
        persistent_reason=persistent_reason,
        live_groups=region_live_slots(program),
        items=items,
        tmem_slots=tmem_slots(program),
        register_carries=register_carry_facts(program),
        tmem_conflicts=tmem_conflicts(program),
        tmem_aliases=tuple(
            (source, carry.slot) for _loop, carry, source in copied_carries(program)
        ),
        pass_tiles=sum(
            1
            for item, payload in region_items(program)
            if item.kind == ITEM_TILE
            and (
                cast("tuple[Dot, Operand]", payload)[1].pointwise
                or cast("tuple[Dot, Operand]", payload)[1].load.dtype  # type: ignore[union-attr]
                != cast("tuple[Dot, Operand]", payload)[1].dtype
            )
        ),
        tf32=any(dot.a.dtype == torch.float32 for dot in program.dots),
        ring_loops=ring_loops,
        staged_regions=staged_regions,
        aux_items=sum(1 for item in items if item.kind == ITEM_AUX),
        derived_frags=derived_frag_axes(program),
        split_epilogue=region_split_reason(program) is None,
        split_exchange=region_split_exchange(program),
        split_rounds=region_split_rounds(program),
        side_vectors=region_side_vectors(program),
        lookahead_loop=lookahead_loop,
        lookahead_slot=lookahead_slot,
        ahead_loops=region_ahead_loops(program),
        streamed_loops=len(streamed_loop_candidates(program)),
        streamed=streamed_loop_facts(program),
        pair_item=pair_item,
        pair_direct=pair_direct,
        tmem_operands=len(tmem_a_candidates(program))
        + len(shared_operand_dots(program)),
        # The streamed epilogue's subject: root stores of a block without
        # derived values (a materialized derived value keeps the whole-row
        # form, so the knob would be dead there).
        root_store_slots=tuple(
            dict.fromkeys(
                program.frag_slots[store.frag]
                for store in program.stores
                if store.loop < 0
            )
        )
        if not any(step.loop < 0 for step in program.derived)
        else (),
        vertical_chain=_analyze_vertical_chain(program),
    )


def _analyze_vertical_chain(program: MmaDagProgram) -> VerticalChainFacts | None:
    from .cute_mma_dag_tcgen05_vertical import analyze_vertical_chain

    return analyze_vertical_chain(program)


def streamed_loop_contiguous(program: MmaDagProgram, loop: Loop) -> bool:
    """Whether the operand tiles of a streamed loop lie one tile apart a
    trip in their tensors: a loop of step one (no ``Loop.step``) over no
    row-mapped access.  ``cute_mma_dag_ring_prefetch`` computes the lines
    of a later trip's tiles from that."""
    return loop.step is None and not any(
        operand.load is not None and operand.load.row_map is not None
        for dot in program.dots
        if dot.loop == loop.index
        for operand in (dot.a, dot.b)
    )


def streamed_loop_facts(program: MmaDagProgram) -> tuple[StreamedLoopFacts, ...]:
    """``StreamedLoopFacts`` of every streamed candidate loop, by index."""
    result = []
    for index in sorted(streamed_loop_candidates(program)):
        loop = next(loop for loop in program.loops if loop.index == index)
        dots = [step for step in loop.steps if isinstance(step, Dot)]
        operands = [operand for dot in dots for operand in (dot.a, dot.b)]
        result.append(
            StreamedLoopFacts(
                loop=index,
                slots=tuple(sorted({dot.slot for dot in dots})),
                passes=sum(
                    1
                    for operand in operands
                    if operand.load is not None
                    and (operand.pointwise or operand.load.dtype != operand.dtype)
                ),
                chains=sum(
                    1
                    for operand in operands
                    if operand.kind == "frag"
                    and program.chain_root(operand) is not None
                ),
                contiguous=streamed_loop_contiguous(program, loop),
            )
        )
    return tuple(result)


def region_config_reason(
    facts: CuteMmaDagFacts,
    resolved: Sequence[int],
    stages: int,
    *,
    derived: str = MMA_DAG_DERIVED_EXCHANGE,
    split: bool = False,
    lookahead: bool = False,
    persistent: bool = False,
    mma_warp: bool = False,
    pair: bool = False,
) -> Reason | None:
    """The region-specific legality of the resolved sizes (the shared tile
    / fragment rules ran already) under the ``cute_mma_dag_derived`` route
    ``derived`` (``split``: the split epilogue's resident carries;
    ``lookahead``: the doubled dot slot; ``persistent``: the persistent
    launch's layout and its exclusions, ``region_persistent_reason``;
    ``mma_warp``: ``cute_mma_dag_pass_warps='mma'``, whose streamed loops
    take ``md_ready`` barriers and must accumulate in tensor memory;
    ``pair``: ``cute_mma_dag_split='pair'``, whose B ring tile is half the
    slice per CTA and whose K loop is the plain streamed one of one tile
    per CTA)."""
    tc = facts.tcgen05
    assert tc is not None
    if pair:
        # The pair's leader issues the plain K loop's batches for both
        # CTAs: the schedules that move the dot (the lookahead), add a tile
        # loop around it (the persistent launch) or a warp of their own
        # (the MMA warp) are the one-CTA grid's.
        for on, key in (
            (lookahead, MMA_DAG_LOOKAHEAD_KEY),
            (persistent, MMA_DAG_PERSISTENT_KEY),
            (mma_warp, MMA_DAG_PASS_WARPS_KEY),
        ):
            if on:
                return Reason(
                    f"{key}: {MMA_DAG_SPLIT_KEY}={MMA_DAG_SPLIT_PAIR!r} runs the "
                    "plain K loop of one tile per CTA",
                    key,
                )
        for rows, _cols in facts.frags:
            # The pair's MMA spans two row tiles of 128 rows: a 64-row
            # tile's rows sit in other tensor-memory lanes under
            # ``cta_group::2`` than the one-CTA epilogue reads (the pair at
            # 64 rows computed wrong rows on GB300).
            if resolved[rows] != TCGEN05_PAIR_ROWS:
                return Reason(
                    f"{MMA_DAG_SPLIT_KEY}={MMA_DAG_SPLIT_PAIR!r} pairs row tiles "
                    f"of {TCGEN05_PAIR_ROWS} rows, not {resolved[rows]}"
                )
        half = resolved[tc.items[tc.pair_item].cols] // 2
        elem_bytes = tc.items[tc.pair_item].elem_bytes
        if half * elem_bytes < ATOM_MAX_BYTES or (half * elem_bytes) % ATOM_MAX_BYTES:
            return Reason(
                f"{MMA_DAG_SPLIT_KEY}={MMA_DAG_SPLIT_PAIR!r}: half of the B tile "
                f"({half} columns) is not whole {ATOM_MAX_BYTES}-byte slabs"
            )
    if persistent:
        reason = region_persistent_reason(facts, lookahead=lookahead)
        if reason is not None:
            return Reason(reason, MMA_DAG_PERSISTENT_KEY)
    if mma_warp:
        # A streamed loop whose accumulators are register carries at this
        # tile (``resident_slots``) runs on the chain schedule: the MMA
        # warp needs one streamed loop with a pass and a tensor-memory
        # batch.
        resident = set(resident_slots(tc, resolved, split))
        if all(
            all(slot in resident for slot in loop.slots)
            for loop in tc.streamed
            if streamed_loop_subject(loop, derived)
        ):
            return Reason(
                f"{MMA_DAG_PASS_WARPS_KEY}={MMA_DAG_PASS_WARPS_MMA!r}: the streamed "
                "loops' accumulators live in registers at this tile",
                MMA_DAG_PASS_WARPS_KEY,
            )
    # 32-bit MN-major tiles live under the 32-byte-unit swizzle, whose rows
    # are 128 bytes: 32 fp32 columns at least (the planner would decline the
    # config at codegen otherwise, after normalization admitted it).
    for cols, elem_bytes, mn_major in (
        *((t.cols, t.elem_bytes, t.mn_major) for t in tc.tiles),
        *((x.cols, x.elem_bytes, x.mn_major) for x in tc.exchanges),
    ):
        if (
            mn_major
            and elem_bytes == 4
            and resolved[cols] * elem_bytes < ATOM_MAX_BYTES
        ):
            return Reason(
                f"an MN-major tf32 tile of {resolved[cols]} columns needs "
                f"{ATOM_MAX_BYTES}-byte rows ({ATOM_MAX_BYTES // elem_bytes} columns)"
            )
    # The boxes of a folded tile whose leading parts are boxes of their own
    # hold whole swizzle periods (``mapped_box``; the planner would decline
    # the config at codegen otherwise): the tile's rows over its boxes, at
    # the atom the planner gives the tile, or at the raw row of a tile that
    # is converted on the way.
    for tile in tc.tiles:
        if not (tile.box_rows or tile.boxes):
            continue
        rows, row_bytes = resolved[tile.rows], resolved[tile.cols] * tile.elem_bytes
        box_rows = tile.box_rows or rows // tile.boxes
        atom = (
            resolved[tile.cols] * tile.source_bytes
            if tile.source_bytes != tile.elem_bytes
            else tcgen05_atom_bytes(row_bytes)
        )
        if atom and rows > box_rows and (box_rows * atom) % SLAB_ALIGNMENT:
            return Reason(
                f"a folded tile's boxes of {box_rows} rows of {atom} bytes are "
                f"no whole swizzle periods ({SLAB_ALIGNMENT} bytes)"
            )
    columns = region_tmem_columns(facts, resolved, split=split, lookahead=lookahead)
    if columns > TCGEN05_MAX_TMEM_COLS:
        return Reason(
            f"the fragments need {columns} TMEM columns (limit {TCGEN05_MAX_TMEM_COLS})"
        )
    smem = region_smem_bytes(
        facts,
        resolved,
        stages,
        derived=derived,
        persistent=persistent,
        mma_warp=mma_warp,
        pair=pair,
    )
    if facts.smem_capacity and smem > facts.smem_capacity:
        return Reason(
            f"{stages} tcgen05 stages need {smem} B of shared memory "
            f"(capacity {facts.smem_capacity}"
            f"{'; the persistent layout keeps the root items beside the frames and the top-level loops apart' if persistent else ''})",
            MMA_DAG_STAGES_KEY,
        )
    return None


def mapped_box(
    access: Access, dims: Sequence[int], rows: int, atom_bytes: int
) -> (
    tuple[
        dict[int, int],
        tuple[tuple[int, int], ...],
        tuple[tuple[int, int, int], ...],
        int,
        int,
    ]
    | None
):
    """How tensor-map boxes fetch (or store) the ``rows`` rows of a
    row-mapped tile (``RowMap``; ``dims`` are the tensor dims in TMA order,
    the contiguous one first): the box extents of the parts one box spans
    (position in ``dims`` -> extent), those parts as (position, part
    index), the leading parts as (position, part index, digit divisor), the
    boxes per slab and the rows of one box.  None: no such boxes.

    Row ``r`` of the tile reads part ``p`` at ``base_p + (r // divisor_p) %
    extent_p``: the parts are the digits of ``r`` (the last the fastest),
    and a box holds its dims in the tensor's order, the inner one fastest.
    So one box spans the trailing parts whose dims nest in that order and
    whose indices are their own (no table); each index combination of the
    parts ahead of them -- a page of ``key_cache[page_ids, ...]`` -- lands
    as a box of its own, ``group_rows`` rows below the previous one.  Those
    rows must be whole swizzle periods (``SLAB_ALIGNMENT`` bytes of an
    atom-wide slab), since the tensor core reads the tile as one layout.

    Parts that span fewer rows than the tile (``3 * q_block`` query rows of
    a head group of three on a power-of-two tile, ``padded_folded_rows``)
    are one box, which fills the tile's first rows: the rows past it are
    dead (``Tcgen05MmaDagEmitter.row_limits_guard``) and no box writes
    them."""
    row_map = access.row_map
    assert row_map is not None
    parts = row_map.parts
    positions = {dim: position for position, dim in enumerate(dims)}
    if any(part.position not in positions for part in parts):
        # (A unit tensor dim behind a part: nothing to step along.)
        return None
    divisor = 1
    for part in reversed(parts):
        if part.divisor != divisor:
            return None
        divisor *= part.extent
    if divisor > rows:
        return None
    covered = 0
    last = 0
    for part in reversed(parts):
        position = positions[part.position]
        if part.table is not None or position <= last or part.extent > 256:
            break
        last = position
        covered += 1
    if covered == 0 or (divisor < rows and covered < len(parts)):
        return None
    leading, trailing = parts[: len(parts) - covered], parts[len(parts) - covered :]
    group_rows = 1
    for part in trailing:
        group_rows *= part.extent
    groups = divisor // group_rows
    if groups > 1 and (group_rows * atom_bytes) % SLAB_ALIGNMENT:
        return None
    part_box = {positions[part.position]: part.extent for part in trailing}
    box_parts = tuple(
        (positions[part.position], parts.index(part)) for part in trailing
    )
    group_parts = tuple(
        (positions[part.position], parts.index(part), part.divisor // group_rows)
        for part in leading
    )
    return part_box, box_parts, group_parts, groups, group_rows


def region_persistent_reason(
    facts: CuteMmaDagFacts, *, lookahead: bool = False
) -> str | None:
    """Why a region program cannot run as a persistent launch
    (``cute_mma_dag_persistent``; None: it can, given the shared memory):
    the tile loop continues every loop's ring / commit counters across the
    CTA's tiles and issues the next tile's root group and ring prologues
    under this tile's epilogue, which needs the root ring loops' trip
    counts static (the prologue of a tile whose bounds are its own loads
    cannot be issued ahead) and the program-order ring schedules (the
    lookahead loop's prologue is its own).  The launch's layout keeps the
    top-level loops' frames apart (``region_layout``); where that does not
    fit, ``region_config_reason`` refuses the config."""
    tc = facts.tcgen05
    assert tc is not None and tc.regions
    if lookahead:
        return (
            f"{MMA_DAG_PERSISTENT_KEY}: the lookahead schedule keeps one tile per CTA"
        )
    return tc.persistent_reason


# ---------------------------------------------------------------------------
# Plan
# ---------------------------------------------------------------------------


def plan_tcgen05_regions(
    program: MmaDagProgram,
    facts: CuteMmaDagFacts,
    sizes: tuple[int, ...],
    routes: Mapping[tuple[Node, str], str],
    warps: int,
    stages: int,
    store_mode: str,
    loads_mode: str = MMA_DAG_LOADS_TMA,
    derived_mode: str = MMA_DAG_DERIVED_EXCHANGE,
    epilogue: str = MMA_DAG_EPILOGUE_ROW,
    lookahead: str = MMA_DAG_LOOKAHEAD_OFF,
    exchange_mode: str = MMA_DAG_EXCHANGE_AUTO,
    persistent: bool = False,
    mma_warp: bool = False,
    pair: bool = False,
    stage_side: bool = True,
) -> Tcgen05Plan:
    env = CompileEnvironment.current()
    tc = facts.tcgen05
    assert tc is not None and tc.regions
    if pair and (
        tc.pair_item < 0
        or persistent
        or mma_warp
        or lookahead == MMA_DAG_LOOKAHEAD_ON
        or region_pair(program) is None
    ):
        # (``region_config_reason`` refused the config; fail closed.)
        raise _decline(
            f"{MMA_DAG_SPLIT_KEY}={MMA_DAG_SPLIT_PAIR!r} has no subject here"
        )
    split = epilogue == MMA_DAG_EPILOGUE_SPLIT
    if split and (warps != 8 or not tc.split_epilogue):
        # (``tcgen05_config_reason`` refused the config; fail closed.)
        raise _decline(f"{MMA_DAG_EPILOGUE_KEY}={epilogue!r} has no subject here")
    ahead = lookahead == MMA_DAG_LOOKAHEAD_ON
    if ahead and ((tc.lookahead_loop < 0 and not tc.ahead_loops) or stages < 2):
        raise _decline(f"{MMA_DAG_LOOKAHEAD_KEY}={lookahead!r} has no subject here")
    # The knob's other schedule (``region_ahead_loops``): the loops whose
    # leading dot goes out with the previous iteration's last batch.  The
    # twin-slot schedule below is the one-dot loop's (``region_lookahead``).
    ahead_loops = tc.ahead_loops if ahead and tc.lookahead_loop < 0 else ()
    ahead = ahead and tc.lookahead_loop >= 0
    if persistent:
        # (``region_config_reason`` refused the config; fail closed.)
        reason = region_persistent_reason(facts, lookahead=ahead)
        if reason is not None:
            raise _decline(reason)
    if ahead and tc.lookahead_loop in streamed_loop_candidates(program):
        # The two loop schedules are disjoint by construction (the streamed
        # ring takes a batch accumulating into tensor-memory carries, the
        # lookahead one fresh dot and the derived values over it); should a
        # loop ever satisfy both, the streamed ring keeps it and the knob
        # fails closed.
        raise _decline(
            f"{MMA_DAG_LOOKAHEAD_KEY}: loop {tc.lookahead_loop} streams as a K-loop "
            "ring (the streamed schedule takes it)"
        )
    # Under the pass route a pass chain's exchange item is a ring tile of
    # its loop (``derived_items``); its payload stays the fragment operand.
    planned_items = derived_items(
        [item for item, _p in region_items(program)], derived_mode
    )
    if pair:
        planned_items = pair_items(planned_items, tc.pair_item)
    items = [
        (item, payload)
        for item, (_item, payload) in zip(
            planned_items, region_items(program), strict=True
        )
    ]
    skip = region_aux_skip(
        [item for item, _p in items],
        facts.loops,
        sizes,
        stages,
        facts.smem_capacity or 0,
        loads_mode,
        derived_mode,
        persistent,
    )
    # The exchange knob's routes: ``auto`` reads the fp32 A operands it can
    # from tensor memory and exchanges one tile for an ``X @ X`` dot's two
    # operands (their exchange items leave the layout); ``smem`` keeps every
    # operand's own shared tile.
    resident = resident_slots(tc, sizes, split)
    tmem_routes: dict[tuple[Node, str], int] = {}
    key_remap: dict[tuple[object, ...], tuple[object, ...]] = {}
    route_conflicts: set[tuple[int, int]] = set()
    if exchange_mode == MMA_DAG_EXCHANGE_AUTO:
        tmem_routes, key_remap, route_conflicts = tmem_operand_routes(
            program, facts, sizes, routes, resident, split, ahead
        )
        routed_keys = {
            tile_key(program, operand)
            for dot in program.dots
            for operand in (dot.a, dot.b)
            if (dot.node, operand.role) in tmem_routes
        }
        dropped_items = {
            index
            for index, (item, payload) in enumerate(items)
            if item.kind == ITEM_EXCHANGE
            and tile_key(program, cast("tuple[Dot, Operand]", payload)[1])
            in (routed_keys | set(key_remap))
        }
        skip = frozenset(skip | dropped_items)
    layout = region_layout(
        [item for item, _p in items], facts.loops, sizes, stages, skip, persistent
    )
    tma: list[TmaSpec] = []
    # One tensor map per (tensor, dims, box, swizzle): the loads of one
    # tensor in several loops share it (the coordinates come at issue time).
    shared_maps: dict[tuple[object, ...], TmaSpec] = {}

    def tma_spec(
        access: Access,
        rows: Axis,
        cols: Axis,
        row_count: int,
        col_count: int,
        elem_bytes: int,
        swizzle: str,
        atom_bytes: int,
        at: int,
        half_elems: int = 0,
    ) -> TmaSpec:
        dims = _tma_dims(access)
        box = []
        slab_dim = None
        slab_elems = col_count
        box_parts: tuple[tuple[int, int], ...] = ()
        group_parts: tuple[tuple[int, int, int], ...] = ()
        groups, group_rows = 1, 0
        if access.row_map is not None:
            # The rows fold several tensor dims (``RowMap``): the box takes
            # the trailing parts, the leading ones are boxes of their own.
            mapped = mapped_box(access, dims, row_count, atom_bytes)
            if mapped is None:
                raise _decline(
                    f"the rows of {access.name} have no tensor-map box (a row "
                    "part out of the tensor's dim order, a table behind the "
                    "fastest part or a box off the swizzle period)"
                )
            part_box, box_parts, group_parts, groups, group_rows = mapped
            for position in range(len(dims)):
                if position == 0:
                    slab_elems = min(col_count, atom_bytes // elem_bytes)
                    box.append(slab_elems)
                    slab_dim = position
                else:
                    box.append(part_box.get(position, 1))
        else:
            # The tile's columns are the contiguous tensor dim (innermost in
            # TMA order), its rows the other tile dim -- by position, since
            # both may index one axis (``dL[idx, :, :]`` over one rdim).
            tile_dims = [access.subscript_index(p) for p in access.tile_positions]
            rows_dim = next(dim for dim in tile_dims if dim != dims[0])
            for position, dim in enumerate(dims):
                if position == 0:
                    slab_elems = min(col_count, atom_bytes // elem_bytes)
                    box.append(slab_elems)
                    slab_dim = position
                elif dim == rows_dim:
                    box.append(row_count)
                else:
                    box.append(1)
        assert slab_dim is not None
        slabs = col_count // slab_elems
        slab_bytes = row_count * slab_elems * elem_bytes
        # A padded folded tile's box fills the rows of its parts alone
        # (``mapped_box``): the slab's other rows are not written.
        box_bytes = (
            groups * group_rows * slab_elems * elem_bytes
            if group_rows and groups * group_rows < row_count
            else 0
        )
        key = (access.fake, dims, tuple(box), swizzle, elem_bytes)
        shared = shared_maps.get(key)
        if shared is not None:
            # The box is one swizzle atom wide, so a 64- and a 128-column
            # tile of one tensor share the map; the slab count is the
            # tile's own (the wider tile loads two atoms, not the first
            # tile's one: wy_dL at [.., 64, 128] loaded half of dvni).  A
            # row-mapped access shares the map of another with its box: the
            # page tiles of two loops at different page counts.
            return dataclasses.replace(
                shared,
                access=access,
                offset=at,
                slabs=slabs,
                slab_bytes=slab_bytes,
                box_parts=box_parts,
                group_parts=group_parts,
                groups=groups,
                group_rows=group_rows,
                box_bytes=box_bytes,
                half_elems=half_elems,
            )
        spec = TmaSpec(
            index=len(tma),
            param=f"md_tma{len(tma)}",
            access=access,
            dims=dims,
            box=tuple(box),
            swizzle=swizzle,
            slab_dim=slab_dim,
            slab_elems=slab_elems,
            slabs=slabs,
            slab_bytes=slab_bytes,
            offset=at,
            box_parts=box_parts,
            group_parts=group_parts,
            groups=groups,
            group_rows=group_rows,
            box_bytes=box_bytes,
            half_elems=half_elems,
        )
        tma.append(spec)
        # (The shared map is the tensor's box; a pair's half is its reader's.)
        shared_maps[key] = dataclasses.replace(spec, half_elems=0)
        return spec

    tiles: dict[tuple[Node, str], Tcgen05Tile] = {}
    by_key: dict[tuple[object, ...], Tcgen05Tile] = {}
    ring_tiles: dict[int, list[Tcgen05Tile]] = {}
    staged_tiles: dict[int, list[Tcgen05Tile]] = {}
    exchange_tiles: list[Tcgen05Tile] = []
    raw_offsets: dict[tuple[object, ...], int] = {}
    for (item, payload), offset in zip(items, layout.offsets, strict=True):
        if item.kind == ITEM_RAW:
            _dot, operand = cast("tuple[Dot, Operand]", payload)
            raw_offsets[tile_key(program, operand)] = offset
    for (item, payload), offset in zip(items, layout.offsets, strict=True):
        if item.kind not in (ITEM_TILE, ITEM_EXCHANGE):
            continue
        if item.kind == ITEM_EXCHANGE and offset < 0:
            # Left out of the layout: the operand reads tensor memory or
            # the other operand's tile (``tmem_operand_routes``).
            continue
        dot, operand = cast("tuple[Dot, Operand]", payload)
        rows_axis, cols_axis, k_major = operand_geometry(program, operand)
        rows, cols = sizes[rows_axis.index], sizes[cols_axis.index]
        # The pair split's B tile: this CTA's half of the columns (the
        # tensor core reads the other half from the pair's other CTA).
        half_elems = 0
        if item.halved:
            cols //= 2
            half_elems = cols
        es = operand.dtype.itemsize
        atom = tcgen05_atom_bytes(cols * es)
        if atom is None:
            raise _decline(f"operand {operand.value.name} has no swizzled UMMA layout")
        swizzle = _SWIZZLE_BY_ROW_BYTES[atom]
        if es == 4 and tile_mn_major(program, operand):
            # 32-bit MN-major (by any reader of the shared tile): 128-byte
            # rows under the 32-byte-unit swizzle (the exchange / widen
            # writes and TMA's s128b_atom_32b boxes).
            if atom != ATOM_MAX_BYTES:
                raise _decline(
                    f"operand {operand.value.name}: an MN-major tf32 tile needs "
                    "128-byte rows"
                )
            swizzle = ATOM_32B_SWIZZLE
        key = tile_key(program, operand)
        if item.kind == ITEM_EXCHANGE:
            tile = Tcgen05Tile(
                key=key,
                tag=f"t{len(by_key)}",
                region=REGION_EXCHANGE,
                operand=operand,
                route=ROUTE_EXCHANGE,
                rows=rows,
                cols=cols,
                elem_bytes=es,
                atom_bytes=atom,
                swizzle=swizzle,
                slabs=(cols * es) // atom,
                offset=offset,
                source_slot=program.frag_slots[cast("Node", operand.frag)],
                frame=item.frame,
            )
            exchange_tiles.append(tile)
        elif operand.kind == "frag":
            # A pass chain's tile (``derived_items``): a ring tile written by
            # the derived pass from the chain's aux tiles of the same slot.
            assert (
                item.copies == 0 and routes[(dot.node, operand.role)] == ROUTE_DERIVED
            )
            tile = Tcgen05Tile(
                key=key,
                tag=f"t{len(by_key)}",
                region=REGION_LOOP,
                operand=operand,
                route=ROUTE_DERIVED,
                rows=rows,
                cols=cols,
                elem_bytes=es,
                atom_bytes=atom,
                swizzle=swizzle,
                slabs=(cols * es) // atom,
                offset=offset,
                source_slot=program.frag_slots[cast("Node", operand.frag)],
                frame=item.frame,
                ring=True,
            )
            ring_tiles.setdefault(item.frame, []).append(tile)
        else:
            route = routes[(dot.node, operand.role)]
            load = operand.load
            assert load is not None
            src_rows_axis, src_cols_axis = source_geometry(operand)
            src_rows, src_cols = sizes[src_rows_axis.index], sizes[src_cols_axis.index]
            if falls_back_to_threads(route, load, src_rows, src_cols):
                if load.row_map is not None:
                    # (``region_program_reason`` refuses one that no tensor map
                    # describes.)
                    raise _decline(
                        f"operand {operand.value.name}: threads cannot copy a folded "
                        f"tile, and its {src_cols} columns exceed a TMA box"
                    )
                route = ROUTE_SYNC
            if load.gather is not None:
                # (``emit_packet_pass``)
                route = ROUTE_SYNC
            if load.windows and route not in (ROUTE_INPLACE, ROUTE_CONVERT):
                # A windowed tile's box lands the window's whole rows; only
                # a pass over the landed tile masks the rows at and past the
                # limit before the MMA reads them (the direct route feeds
                # them as they land, the sync pass reads global memory past
                # the window).
                raise _decline(
                    f"operand {operand.value.name}: a windowed tile takes an "
                    f"in-place or convert pass (route {route!r})"
                )
            if route == ROUTE_INPLACE and es == 4:
                # The in-place pass rewrites 16-bit pairs.
                raise _decline(
                    f"operand {operand.value.name}: no in-place pass over fp32"
                )
            spec = raw_spec = None
            raw_offset = raw_row_bytes = 0
            if pair and (route != ROUTE_DIRECT or item.copies != 0):
                # (An unaligned source takes the synchronous pass, which
                # reads global memory per CTA: the one-CTA grid's.)
                raise _decline(
                    f"{MMA_DAG_SPLIT_KEY}={MMA_DAG_SPLIT_PAIR!r}: operand "
                    f"{operand.value.name} needs the direct TMA route into the ring "
                    f"(route {route!r})"
                )
            if route in (ROUTE_DIRECT, ROUTE_INPLACE):
                spec = tma_spec(
                    load,
                    rows_axis,
                    cols_axis,
                    rows,
                    cols,
                    es,
                    swizzle,
                    atom,
                    offset,
                    half_elems,
                )
            elif route == ROUTE_CONVERT:
                # A widened 16-bit raw tile lands on its tile's own bytes
                # (``raw_overlays_tile``: no raw item).
                raw_offset = raw_offsets.get(key, offset)
                raw_row_bytes = src_cols * load.dtype.itemsize
                raw_spec = tma_spec(
                    load,
                    src_rows_axis,
                    src_cols_axis,
                    src_rows,
                    src_cols,
                    load.dtype.itemsize,
                    "none",
                    raw_row_bytes,
                    raw_offset,
                )
            elif route == ROUTE_SYNC and es == 4:
                raise _decline(
                    f"operand {operand.value.name}: fp32 operands take TMA routes only"
                )
            elif route != ROUTE_SYNC:
                raise _decline(f"operand route {route!r} is not a tcgen05 route")
            ring = item.copies == 0
            tile = Tcgen05Tile(
                key=key,
                tag=f"t{len(by_key)}",
                region=REGION_LOOP if ring else REGION_EPILOGUE,
                operand=operand,
                route=route,
                rows=rows,
                cols=cols,
                elem_bytes=es,
                atom_bytes=atom,
                swizzle=swizzle,
                slabs=(cols * es) // atom,
                offset=offset,
                tma=spec,
                raw_offset=raw_offset,
                raw_row_bytes=raw_row_bytes,
                raw_tma=raw_spec,
                frame=item.frame,
                ring=ring,
            )
            if ring:
                ring_tiles.setdefault(item.frame, []).append(tile)
            else:
                staged_tiles.setdefault(item.frame, []).append(tile)
        by_key[key] = tile
    for dot in program.dots:
        for operand in (dot.a, dot.b):
            if (dot.node, operand.role) in tmem_routes:
                continue
            key = tile_key(program, operand)
            tiles[(dot.node, operand.role)] = by_key[key_remap.get(key, key)]
    # The derived values' tile inputs: TMA into the loop ring when the source
    # is aligned and the row has a swizzled layout (the lanes read their
    # chunks conflict-free); otherwise the item stays unused and the lanes
    # load their pairs from global memory as before.
    aux_tiles: dict[int, list[AuxTile]] = {}
    for (item, payload), offset in zip(items, layout.offsets, strict=True):
        if item.kind != ITEM_AUX or offset < 0:
            continue
        derived, access = cast("tuple[Derived, Access]", payload)
        rows, cols = sizes[item.rows], sizes[item.cols]
        es = item.elem_bytes
        atom = tcgen05_atom_bytes(cols * es)
        if (
            atom is None
            or rows > TCGEN05_MAX_ROWS
            or not fits_tensor_map(access)
            or async_tile_reason(env, access, 1) is not None
            or (rows, cols) != (sizes[derived.rows.index], sizes[derived.cols.index])
        ):
            continue
        swizzle = _SWIZZLE_BY_ROW_BYTES[atom]
        positions = access.tile_positions
        spec = tma_spec(
            access,
            access.dims[positions[0]],
            access.dims[positions[1]],
            rows,
            cols,
            es,
            swizzle,
            atom,
            offset,
        )
        aux_tiles.setdefault(item.frame, []).append(
            AuxTile(
                key=("aux", access.node, item.frame),
                tag=f"x{sum(len(group) for group in aux_tiles.values())}",
                access=access,
                frame=item.frame,
                rows=rows,
                cols=cols,
                elem_bytes=es,
                atom_bytes=atom,
                swizzle=swizzle,
                slabs=(cols * es) // atom,
                offset=offset,
                tma=spec,
                # A root tile lands once per CTA with the root group.
                ring=item.frame >= 0,
            )
        )
    # Aux reads sharing a ring operand's tile (TMA'd straight or rewritten
    # in place behind the reads): no TMA of their own, no bytes in the
    # ring's transaction count; a synchronous-pass operand writes its tile
    # at the iteration top, so those keep the per-lane loads.
    shared_seen: set[tuple[Node, int]] = set()
    for derived in program.derived:
        for access in derived.loads:
            if loads_mode != MMA_DAG_LOADS_TMA:
                break
            if (
                len(access.tile_dims) != 2
                or access.tile_dim_strides[1] != 1
                or (access.node, derived.loop) in shared_seen
            ):
                continue
            found = aux_shared_operand(program, derived, access)
            if found is None:
                continue
            shared_seen.add((access.node, derived.loop))
            owner = by_key[tile_key(program, found[1])]
            if owner.route not in (ROUTE_DIRECT, ROUTE_INPLACE) or (
                not owner.ring and owner.route != ROUTE_DIRECT
            ):
                continue
            aux_tiles.setdefault(derived.loop, []).append(
                AuxTile(
                    key=("aux", access.node, derived.loop),
                    tag=f"x{sum(len(group) for group in aux_tiles.values())}",
                    access=access,
                    frame=owner.frame,
                    rows=owner.rows,
                    cols=owner.cols,
                    elem_bytes=owner.elem_bytes,
                    atom_bytes=owner.atom_bytes,
                    swizzle=owner.swizzle,
                    slabs=owner.slabs,
                    offset=owner.offset,
                    tma=None,
                    ring=owner.ring,
                    rewritten=owner.route == ROUTE_INPLACE,
                    owner_key=owner.key,
                )
            )
    # A derived pass reads every source of its chain from the loop ring (an
    # aux tile of its own TMA, or a ring operand's tile no pass rewrites):
    # a source left to the lanes (no shared memory for it) declines the
    # route for this config.
    for group in ring_tiles.values():
        for tile in group:
            if tile.route != ROUTE_DERIVED:
                continue
            root = program.chain_root(tile.operand)
            assert root is not None
            aux = {
                aux_tile.access.node: aux_tile
                for aux_tile in aux_tiles.get(tile.frame, ())
            }
            for access in program.chain_loads(root):
                found = aux.get(access.node)
                if found is None or not found.ring or found.rewritten:
                    raise _decline(
                        f"{MMA_DAG_DERIVED_KEY}: the source tile {access.name} of "
                        f"{root.name} is not staged in the ring"
                    )
    # Fragment slots: TMEM columns at 32-column-aligned offsets, shared by
    # slots never live together (register-only slots take none).
    if tuple(tc.tmem_slots) != tmem_slots(program):
        raise _decline("the tensor-memory slots changed since admission")
    tmem_columns, column = region_tmem_layout(
        facts, sizes, split=split, lookahead=ahead, extra_conflicts=route_conflicts
    )
    for (node, _role), source in tmem_routes.items():
        # (``tmem_operand_routes`` placed the pair apart; keep it so: the MMA
        # reads the source columns while it writes the result's.)
        routed_dot = next(dot for dot in program.dots if dot.node is node)
        assert source in tmem_columns and routed_dot.slot in tmem_columns
        assert tmem_columns[source] != tmem_columns[routed_dot.slot], (
            source,
            routed_dot.slot,
        )
    slots: list[SlotGeometry] = []
    for index, (rows_axis, cols_axis) in enumerate(program.slots):
        rows, cols = sizes[rows_axis.index], sizes[cols_axis.index]
        slots.append(
            SlotGeometry(rows=rows, cols=cols, column=tmem_columns.get(index, 0))
        )
    staged: list[Store] = []
    staging_offsets: dict[Node, int] = {}
    scratch_offset = -1
    for (item, payload), offset in zip(items, layout.offsets, strict=True):
        if item.kind == ITEM_SCRATCH:
            scratch_offset = offset
        if item.kind != ITEM_STAGING or store_mode != MMA_DAG_STORE_STAGED:
            continue
        store = cast("Store", payload)
        slot = slots[program.frag_slots[store.frag]]
        reason = tensor_memory_staged_reason(
            env, store, slot.cols, tcgen05_thread_cols(slot.rows, slot.cols, split)
        )
        if reason is not None:
            continue
        staged.append(store)
        staging_offsets[store.access.node] = offset
    for store in program.stores:
        if store.access.row_map is not None and store not in staged:
            # The direct store addresses a row by one stride and stores
            # every row a live warp holds: a folded store needs the staging
            # tile's drain, which forms each row's address from the map's
            # parts and drops the rows past its limits.
            raise _decline(
                "a folded store goes out through the staging tile "
                f"({MMA_DAG_STORE_KEY}={MMA_DAG_STORE_STAGED!r}, whole packets)"
            )
    # Staging tiles whose rows are one swizzle atom hold TMA's layout: one
    # thread stores the whole tile by TMA instead of every thread draining
    # 16-byte packets (wy_dL at s2: 116 global store instructions per CTA
    # against Triton's 18).
    store_tma: dict[Node, TmaSpec] = {}
    for store in staged:
        slot = slots[program.frag_slots[store.frag]]
        row_bytes = slot.cols * store.access.dtype.itemsize
        # Rows of one swizzle atom are one box; an epilogue store's wider
        # rows (a multiple of 128 bytes) are staged slab by slab in the atom
        # layout (``emit_stage_in``) and stored as one box per slab (a loop
        # store keeps its packet drain: its buffers turn over per iteration).
        atom_bytes = min(row_bytes, ATOM_MAX_BYTES)
        wide = (
            store.region == "epilogue"
            and row_bytes > ATOM_MAX_BYTES
            and row_bytes % ATOM_MAX_BYTES == 0
        )
        if (
            (row_bytes in (16, 32, 64, 128) or wide)
            and fits_tensor_map(store.access)
            and len(tma) < TMA_MAX_MAPS
            # (A folded store whose rows no box holds -- a part over a
            # tensor dim of one element, a group short of a swizzle period
            # -- keeps its packet drain.)
            and (
                store.access.row_map is None
                or mapped_box(
                    store.access, _tma_dims(store.access), slot.rows, atom_bytes
                )
                is not None
            )
        ):
            rows_axis, cols_axis = program.slots[program.frag_slots[store.frag]]
            store_tma[store.access.node] = tma_spec(
                store.access,
                rows_axis,
                cols_axis,
                slot.rows,
                slot.cols,
                store.access.dtype.itemsize,
                _SWIZZLE_BY_ROW_BYTES.get(atom_bytes, "none"),
                atom_bytes,
                staging_offsets[store.access.node],
            )
    barrier_bytes = region_barrier_bytes(tc, stages) + (
        PAIR_BARRIER_BYTES if pair else 0
    )
    smem = layout.total + barrier_bytes
    if facts.smem_capacity and smem > facts.smem_capacity:
        raise _decline(
            f"{smem} B of shared memory exceed the capacity {facts.smem_capacity}"
        )
    if column > TCGEN05_MAX_TMEM_COLS:
        raise _decline(f"{column} TMEM columns exceed {TCGEN05_MAX_TMEM_COLS}")
    # The side vectors go to shared memory where that is free: within the
    # capacity and without costing the SM a resident CTA (the layout and
    # the occupancy the config was admitted and ranked with stand).  Not
    # under ``cute_mma_dag_side = "global"``.
    side_stage = side_stage_candidates(program, sizes) if stage_side else ()
    if side_stage and facts.smem_capacity:
        # ``smem`` leaves out the MMA warp's ``md_ready`` barriers and what
        # ``SIDE_STAGE_SLACK_BYTES`` lists: the staged vectors have to fit
        # beside those as well.
        uncounted = (
            region_barrier_bytes(tc, stages, mma_warp)
            - region_barrier_bytes(tc, stages)
            + SIDE_STAGE_SLACK_BYTES
        )
        staged_smem = smem + uncounted + side_stage_bytes(side_stage)
        tmem_cols = tcgen05_tmem_cols(column)
        if staged_smem > facts.smem_capacity or mma_dag_ctas_per_sm(
            staged_smem, facts.smem_capacity, tmem_cols
        ) != mma_dag_ctas_per_sm(smem, facts.smem_capacity, tmem_cols):
            side_stage = ()
    ring_tx = {
        loop: sum(
            (tile.tma or tile.raw_tma).bytes  # type: ignore[union-attr]
            for tile in group
            if tile.tma or tile.raw_tma
        )
        for loop, group in ring_tiles.items()
    }
    for loop, aux_group in aux_tiles.items():
        if loop >= 0:
            ring_tx[loop] = ring_tx.get(loop, 0) + sum(
                tile.tma.bytes for tile in aux_group if tile.tma is not None
            )
    staged_tx = {
        region: sum(
            (tile.tma or tile.raw_tma).bytes  # type: ignore[union-attr]
            for tile in group
            if tile.tma or tile.raw_tma
        )
        for region, group in staged_tiles.items()
    }
    if ahead:
        loop_tiles = ring_tiles.get(tc.lookahead_loop, ())
        if (
            not ring_tx.get(tc.lookahead_loop)
            or any(tile.route != ROUTE_DIRECT for tile in loop_tiles)
            or aux_tiles.get(tc.lookahead_loop)
        ):
            # The schedule refills the slot the waited dot read with the
            # tile ``stages`` ahead by TMA, with no pass over it.
            raise _decline(
                f"{MMA_DAG_LOOKAHEAD_KEY}: the loop's ring tiles need the direct "
                "TMA route"
            )
    if ahead_loops:
        # The schedule shifts the leading dot's ring tiles one slot ahead
        # and refills a slot behind the batch that read it: direct tiles
        # only (no pass over a landed tile), none shared with another dot
        # of the loop and no aux tile riding the ring.  A loop of this
        # config that does not qualify keeps the program-order schedule;
        # with none left the knob has no subject.
        kept = []
        for loop_index in ahead_loops:
            group = ring_tiles.get(loop_index, ())
            loop_dots = [dot for dot in program.dots if dot.loop == loop_index]
            lead = loop_dots[0]
            lead_keys = {
                tiles[(lead.node, operand.role)].key
                for operand in (lead.a, lead.b)
                if (lead.node, operand.role) in tiles
                and tiles[(lead.node, operand.role)].ring
            }
            other_keys = {
                tiles[(dot.node, operand.role)].key
                for dot in loop_dots[1:]
                for operand in (dot.a, dot.b)
                if (dot.node, operand.role) in tiles
            }
            if (
                ring_tx.get(loop_index)
                and lead_keys
                and not lead_keys & other_keys
                and all(tile.route == ROUTE_DIRECT for tile in group)
                and not aux_tiles.get(loop_index)
                and all((lead.node, role) in tiles for role in ("a", "b"))
            ):
                kept.append(loop_index)
        if not kept:
            raise _decline(
                f"{MMA_DAG_LOOKAHEAD_KEY}: no loop of this config keeps its ring "
                "tiles on the direct TMA route"
            )
        ahead_loops = tuple(kept)
    # The root aux tiles ride the root group (``md_sfr``).
    root_aux_bytes = sum(
        tile.tma.bytes for tile in aux_tiles.get(-1, ()) if tile.tma is not None
    )
    if root_aux_bytes:
        staged_tx[-1] = staged_tx.get(-1, 0) + root_aux_bytes
    return Tcgen05Plan(
        warps=warps,
        stages=stages,
        slots=tuple(slots),
        tiles=tiles,
        loop_tiles=(),
        epilogue_tiles=(),
        exchange_tiles=tuple(exchange_tiles),
        tma=tuple(tma),
        stage_bytes=0,
        tx_bytes=0,
        fixed_offset=0,
        epilogue_tx_bytes=0,
        staged_stores=tuple(staged),
        staging_offsets=staging_offsets,
        store_tma=store_tma,
        epilogue_staging_offset=0,
        tmem_cols=tcgen05_tmem_cols(column),
        smem_bytes=layout.total,
        regions=True,
        ring_offsets=dict(layout.ring_base),
        ring_bytes=dict(layout.ring_bytes),
        ring_tiles={loop: tuple(group) for loop, group in ring_tiles.items()},
        ring_tx=ring_tx,
        staged_tiles={region: tuple(group) for region, group in staged_tiles.items()},
        staged_tx=staged_tx,
        aux_tiles={loop: tuple(group) for loop, group in aux_tiles.items()},
        scratch_offset=scratch_offset,
        tmem_slots=tuple(slot for slot in tc.tmem_slots if slot not in resident),
        register_carries=resident,
        split_epilogue=split,
        lookahead=ahead,
        lookahead_loop=tc.lookahead_loop if ahead else -1,
        lookahead_slot=tc.lookahead_slot if ahead else -1,
        lookahead_width=(
            _align(sizes[facts.frags[tc.lookahead_slot][1]], TCGEN05_SLOT_ALIGN)
            if ahead
            else 0
        ),
        tmem_operands=tmem_routes,
        mma_warp=mma_warp,
        ahead_loops=ahead_loops,
        side_stage=side_stage,
        pair=pair,
    )


def tmem_operand_routes(
    program: MmaDagProgram,
    facts: CuteMmaDagFacts,
    sizes: Sequence[int],
    routes: Mapping[tuple[Node, str], str],
    resident: Collection[int],
    split: bool,
    ahead: bool,
) -> tuple[
    dict[tuple[Node, str], int],
    dict[tuple[object, ...], tuple[object, ...]],
    set[tuple[int, int]],
]:
    """``cute_mma_dag_exchange='auto'`` at one config: the A operands read
    from tensor memory ((dot node, role) -> fragment slot), the exchange
    tile keys an ``X @ X`` dot's A operand reads through its B tile (A key
    -> B key) and the tensor-memory conflicts the routes add.

    A candidate (``tmem_a_candidates``) is routed when its fragment holds
    tensor memory at the config (not a register carry), the dot's M is 64
    or 128 rows (the accumulator layouts the A read was verified against),
    its slot is not the lookahead slot (whose columns alternate) and its
    operand is not a pass chain's; a tile key is left out of the layout
    only when every operand reading it is routed.  The routes' conflicts
    (``tmem_route_conflicts``) must not grow the tensor-memory footprint:
    where they would, no operand is routed (fail closed to the exchange
    tiles; the ``X @ X`` sharing needs no columns and stays)."""
    tc = facts.tcgen05
    assert tc is not None
    key_remap: dict[tuple[object, ...], tuple[object, ...]] = {}
    for dot in shared_operand_dots(program):
        if ROUTE_DERIVED in (
            routes.get((dot.node, "a")),
            routes.get((dot.node, "b")),
        ):
            continue
        key_remap[tile_key(program, dot.a)] = tile_key(program, dot.b)
    aliases = {(output, carry) for output, carry in tc.tmem_aliases}
    consumers: dict[tuple[object, ...], list[tuple[Dot, Operand]]] = {}
    for dot in program.dots:
        for operand in (dot.a, dot.b):
            if operand.kind == "frag":
                consumers.setdefault(tile_key(program, operand), []).append(
                    (dot, operand)
                )
    passing: dict[tuple[Node, str], int] = {}
    for dot, operand in tmem_a_candidates(program):
        slot = program.frag_slots[program.resolve(cast("Node", operand.frag))]
        if (
            slot in resident
            or sizes[dot.rows.index] not in (64, 128)
            or (ahead and slot == tc.lookahead_slot)
            or routes.get((dot.node, operand.role)) == ROUTE_DERIVED
            or (dot.slot, slot) in aliases
            or (slot, dot.slot) in aliases
            or tile_key(program, operand) in key_remap
        ):
            continue
        passing[(dot.node, operand.role)] = slot
    tmem_routes: dict[tuple[Node, str], int] = {}
    for readers in consumers.values():
        if all((dot.node, operand.role) in passing for dot, operand in readers):
            for dot, operand in readers:
                tmem_routes[(dot.node, operand.role)] = passing[
                    (dot.node, operand.role)
                ]
    if not tmem_routes:
        return {}, key_remap, set()
    by_node = {dot.node: dot for dot in program.dots}
    conflicts = tmem_route_conflicts(
        program, [(by_node[node], slot) for (node, _role), slot in tmem_routes.items()]
    )
    plain = region_tmem_layout(facts, sizes, split=split, lookahead=ahead)[1]
    routed = region_tmem_layout(
        facts, sizes, split=split, lookahead=ahead, extra_conflicts=conflicts
    )[1]
    if routed > plain:
        return {}, key_remap, set()
    return tmem_routes, key_remap, conflicts


# ---------------------------------------------------------------------------
# Emitter
# ---------------------------------------------------------------------------


class Tcgen05RegionMmaDagEmitter(Tcgen05MmaDagEmitter):
    """The tcgen05 renderer over the region tree (see the module doc)."""

    def __init__(self, cg: GenerateAST, plan: MmaDagPlan) -> None:
        super().__init__(cg, plan)
        # Loop-invariant side vectors come in 16-byte packets.
        self.side_packets = {}
        self.values = {}
        # Exchange tiles valid at this point (sharing keys), the fragments
        # defined so far, the staged tiles whose passes ran in the current
        # execution of their frame, and whether the latest commit was waited.
        self.written: set[tuple[object, ...]] = set()
        self.defined: set[Node] = set()
        self.settled: set[tuple[object, ...]] = set()
        self.waited = True
        # Staged body stores waiting for the next CTA barrier: (store,
        # parity expression, loop values).
        self.drains: list[tuple[Store, str, dict[int, str]]] = []
        # A loop store goes out by TMA: its staging buffer turns over per
        # iteration, so the store thread's group waits sit ahead of the
        # commits inside the loops and at their exits (``emit_tma_store_wait``).
        # A program whose TMA stores are all root stores emits none there:
        # a root buffer is written once per tile, ahead of which the stage-in
        # waits itself (``emit_blocks``), and its overlay of a later loop's
        # frame is waited ahead of that loop (``emit_region``) -- only once
        # a TMA store was issued earlier in the body (``tma_issued``).
        self.loop_store_tma = bool(
            self.tma_stores(
                [store for store in self.tc.staged_stores if store.loop >= 0]
            )
        )
        self.tma_issued = False
        # Root stores whose first TMA store group went out at the middle of
        # the staging (``staged_columns``): store -> the slabs it took.
        self.early_slabs: dict[Store, frozenset[int]] = {}
        # Rounds and partial slabs of the fixup split's exchange emitted so
        # far, rounds of the cluster's, the fused pair's second moment, and
        # the fused-pair memo (None: not looked up; (): none).
        self.fixup_round = 0
        self.fixup_slab = 0
        # Whether a CTA barrier carried thread 0's ticket to the threads.
        self.fixup_ticket_shared = False
        # The split reduce whose round is being emitted (``emit_reduce``,
        # the streamed epilogue): one inside a loop takes the looped round.
        self.fixup_step: Reduce | None = None
        # The slabs of the rounds inside loops that the launch clears
        # (``emit_fixup_loop_slab_clear``; None: not emitted).
        self.fixup_cleared_slabs: frozenset[int] | None = None
        # The last fixup round's CTA barrier: its line, indent and text
        # (``hoist_tensor_memory_release``).
        self.fixup_release: tuple[int, str, str] | None = None
        # The lines of the first top-level K loop's ring prologue when the
        # kernel issues it ahead of its tensor-memory setup
        # (``early_prologue_loop``), and the loops whose prologue fills
        # every slot (their first iteration issues no refill).
        self.early_prologue: tuple[int, int] | None = None
        self.full_prologue: set[int] = set()
        # The lines of the root's tensor-map prefetch block (``emit_root``),
        # which moves to the entry with that prologue.
        self.root_prefetch: tuple[int, int] = (0, 0)
        self.cluster_round = 0
        self.fused_m2 = ""
        self._fused_variance: tuple[Reduce, Reduce, int] | tuple[()] | None = None
        self.current_blocks: list[Block] = []
        self.ring_waited: set[int] = set()
        # Exchange tiles written at the root (valid for the whole kernel).
        self.root_written: set[tuple[object, ...]] = set()
        # The derived steps the pass-routed operand tiles absorb (never
        # emitted: their values are evaluated inside the derived passes).
        self.absorbed = plan.absorbed
        # Accumulator pointers standing in for ``md_acc{slot}`` while a
        # dot is issued (the lookahead dot's half of its slot).
        self.acc_names: dict[int, str] = {}
        program = self.program
        # Loop carries living in the epilogue registers at this config
        # (``register_carries``, ``resident_slots``): ``md_rc{slot}_{chunk}_{j}``
        # scalars, defined at the kernel's start, never loaded or stored.
        self.resident: set[int] = set(self.tc.register_carries)
        # Programmatic dependent launch (``cute_pdl``): this renderer waits
        # for the previous kernel after its prologue (barriers, tensor
        # memory, the cluster sync) and releases its dependents once the
        # last top-level loop issued, so consecutive launches overlap their
        # prologue and epilogue (the generic top-of-kernel wait stays out:
        # the body carries the griddepcontrol calls itself).
        self.pdl = self.df.config.config.get("cute_pdl") is True and (
            CompileEnvironment.current().config_spec.target_device_capability or (0, 0)
        ) >= (9, 0)
        self.ring_loops = [
            loop.index
            for loop in program.loops
            if self.tc.ring_tiles.get(loop.index) or self.tc.aux_tiles.get(loop.index)
        ]
        # ``cute_mma_dag_lookahead='on'`` over a loop with epilogue work
        # between its dots (``region_ahead_loops``): the loop's leading dot,
        # issued with the previous iteration's last batch, and the dot the
        # block being emitted issues behind its own batch (None: none).
        self.ahead_loops: dict[int, Dot] = {
            index: next(dot for dot in program.dots if dot.loop == index)
            for index in self.tc.ahead_loops
        }
        self.ahead_tail: tuple[Dot, str] | None = None
        # The store whose row limits say which rows exist, where an
        # epilogue warp without one has no work (``region_live_rows``;
        # ``md_live`` is the warp's predicate).
        self.live_rows = region_live_rows(program)
        if self.live_rows is not None and self.epilogue_warps == TCGEN05_EPILOGUE_WARPS:
            # Rows fill the warps in order, so the last warp is the last to
            # hold a live row: it issues.  In a tile of few rows (a decode
            # token) the issue then runs beside the first warp's epilogue
            # work instead of ahead of it.  (``region_live_rows`` admits no
            # loop store: the TMA store thread, which sits in warp 0, never
            # waits inside an issuing block here.)
            assert not self.loop_store_tma
            self.lead_warp = TCGEN05_EPILOGUE_WARPS - 1
        self.counted = {
            loop.index
            for loop in program.loops
            if loop.index in self.tc.ring_tiles
            or loop.index in self.tc.aux_tiles
            or loop.index in self.tc.staged_tiles
            or any(store.loop == loop.index for store in self.tc.staged_stores)
        }
        # The ring loops rendered as a streamed pipeline (``md_empty{L}``
        # barriers) and the one whose batch is being emitted.
        self.streamed = streamed_ring_loops(program, self.tc, self.absorbed)
        # The streamed loops rendered as plain K loops (no pass, no aux
        # tile): their batches commit to the slots alone and ``md_cb`` once
        # at the exit.
        self.fast_streamed: set[int] = set()
        self.streaming: int | None = None
        # The streamed iteration being emitted has no pass and no aux tile:
        # warp 0 alone waits for the slot's tile and issues the batch, no
        # per-iteration CTA barrier (the other warps have nothing to publish).
        self.streaming_fast = False
        # ``cute_mma_dag_pass_warps='mma'``: the streamed loops with operand
        # passes run warp-specialized (``emit_ws_loop``) -- the config's
        # warps are the pass warps, warp ``tc.warps`` (the launch's extra
        # one) the MMA / TMA warp.  The knob fails closed without a subject.
        self.mma_warp = self.tc.mma_warp
        self.ws_loops = frozenset(
            index
            for index in self.streamed
            if self.mma_warp and self.has_passes(self.tc.ring_tiles.get(index, ()))
        )
        if self.mma_warp and not self.ws_loops:
            raise _decline(
                f"{MMA_DAG_PASS_WARPS_KEY}={MMA_DAG_PASS_WARPS_MMA!r}: no streamed "
                "loop of this config takes an operand pass"
            )
        # A root aux tile was read since the last CTA barrier: a loop's
        # frame may overlay it, so its tiles are issued behind one.
        self.root_aux_read = False
        # The persistent launch (``cute_mma_dag_persistent``): the CTA walks
        # the tiles of the generic persistent_interleaved program ids; the
        # loops' ring / commit counters run on across its tiles, ``md_tn``
        # counts the tiles it finished (the root group's barrier parity),
        # and under ``cross_tile`` the next tile's root group and root ring
        # prologues are issued under this tile's epilogue at the next
        # tile's coordinates (``next_tile``; ``issuing_next`` rewrites the
        # TMA coordinates while they are).
        self.persistent = plan.persistent > 0
        self.cross_tile = False
        self.issuing_next = False
        # The next tile's root group goes out as soon as this tile's last
        # reader of the root group's tiles is done (``root_group_readers``:
        # a root dot's node once its batch is waited, a root derived
        # value's once the barrier behind its block passed, a top-level
        # loop's index once the loop exited), at the root level of the
        # body; the tile's end issues it otherwise.
        self.loop_depth = 0
        self.root_readers_left: set[object] = set()
        self.root_group_issued = True
        self.pending_batch_dots: list[Dot] = []
        # The CTA's first tile issues its own root group behind this root
        # ring loop's prologue (``root_group_deferral``) rather than ahead
        # of it, so the loop's first batch is not queued behind tiles it
        # does not read; None: at the kernel's start.
        self.root_group_after_loop: int | None = None
        # The pair split (``cute_mma_dag_split = "pair"``): the CTAs of two
        # adjacent row tiles form a cluster; the leader (``md_half == 0``)
        # issues the K loop's ``cta_group::2`` MMAs over both CTAs' ring
        # tiles, and its slot barriers collect both CTAs' TMA bytes.
        self.pair = self.tc.pair
        self.cta_group = f"{_PRIMS}.CTAGroup.{'CTA_2' if self.pair else 'CTA_1'}"

    # -- naming ---------------------------------------------------------------

    def counter(self, loop: int) -> str:
        return f"md_rk{loop}"

    def sf_name(self, region: int) -> str:
        return "md_sfr" if region < 0 else f"md_sf{region}"

    def stage_expr(self, loop: int) -> str:
        return f"md_st{loop}" if loop in self.ring_loops else "0"

    def parity_expr(self, loop: int) -> str:
        return f"md_pt{loop}" if loop >= 0 else "0"

    def vreg(self, slot: int, atom: int = 0, half: int = 0) -> str:
        return f"md_vv{slot}"

    def reg(self, slot: int, *key: object) -> str:
        if slot in self.resident and slot not in self.slot_regs:
            chunk, j = key
            return f"md_rc{slot}_{chunk}_{j}"
        return super().reg(slot, *key)

    def resident_names(self, slot: int) -> list[tuple[int, int, str]]:
        return [
            (chunk, j, f"md_rc{slot}_{chunk}_{j}")
            for chunk in range(self.ld_chunks(slot))
            for j in range(self.chunk_cols(slot, chunk))
        ]

    def row_array(self, source: int, chunk: int) -> str:
        """The array holding this thread's row of ``source`` (chunk
        ``chunk``) in a seed or copy block: the tcgen05.ld array, or for a
        register carry a fresh array of its scalars."""
        if source not in self.resident:
            return f"{self.vec}{source}_{chunk}"
        cols = self.chunk_cols(source, chunk)
        name = self.bind(
            "md_seed", f"cutlass.Array(cutlass.Float32, {cols}, alignment=16)"
        )
        for j in range(cols):
            self.emit(f"{name}[{j}] = {self.reg(source, chunk, j)}")
        return name

    def emit_carry_registers(self, name: str, slot: int, chunk: int) -> None:
        """A register carry's row from the array ``name`` (a seed or a
        derived value's result); a tensor-memory carry stores it."""
        if slot in self.resident:
            for _chunk, j, scalar in self.resident_names(slot):
                if _chunk == chunk:
                    self.emit(f"{scalar} = {name}[{j}]")
            return
        self.emit_st_array(name, slot, chunk)

    def k_major(self, operand: Operand) -> bool:
        return operand_geometry(self.program, operand)[2]

    def emit_dot_mmas(self, dot: Dot, stage: str, accumulate: bool) -> None:
        """Warp 0: the K / k_elems MMAs of ``dot`` over its tiles (F16 kind
        for 16-bit operands, TF32 for fp32)."""
        # An A operand routed to tensor memory (``Tcgen05Plan.tmem_operands``)
        # has no shared tile: the MMA reads the fragment's accumulator
        # columns, K step by K step (eight fp32 columns each).
        a_source = self.tc.tmem_operands.get((dot.node, dot.a.role))
        a_tile = None if a_source is not None else self.tc.tile(dot, dot.a)
        b_tile = self.tc.tile(dot, dot.b)
        a_major, b_major = self.k_major(dot.a), self.k_major(dot.b)
        index = self.dot_index[dot.node]
        if a_tile is not None:
            self.desc(f"md_da{index}", a_tile, stage, a_major)
        self.desc(f"md_db{index}", b_tile, stage, b_major)
        kind = "TF32" if dot.a.dtype == torch.float32 else "F16"
        k = self.plan.size(dot.k)
        # (The lookahead dot accumulates into the half of its slot the
        # issuing iteration's parity names: ``emit_lookahead_mma``.)
        acc = self.acc_names.get(dot.slot, f"md_acc{dot.slot}")
        for step in range(k // b_tile.k_elems):
            if a_tile is not None:
                a_operand = (
                    f"md_da{index}.advance_start_address("
                    f"{a_tile.k_step_offset(step, a_major)})"
                )
            else:
                assert a_source is not None
                column = self.slot(a_source).column + step * b_tile.k_elems
                a_operand = (
                    f"cutlass.inttoptr(md_tmem + {column}, {_RT}.TMEM_SPACE, "
                    "cutlass.Float32)"
                )
            with self.nest(f"if {_PRIMS}.elect_sync():"):
                enable = "True" if accumulate or step else "False"
                self.emit(
                    f"{_PRIMS}.tcgen05_mma({_PRIMS}.Tcgen05MMAKind.{kind}, {self.cta_group}, "
                    f"{acc}, "
                    f"{a_operand}, "
                    f"md_db{index}.advance_start_address({b_tile.k_step_offset(step, b_major)}), "
                    f"md_idesc{index}, {enable})"
                )

    def emit_exchange(self, tile: Tcgen05Tile) -> None:
        """Epilogue warps: the fragment operand's value per element of this
        thread's row into the UMMA exchange tile -- 16-bit values packed in
        pairs, fp32 values as four-wide packets."""
        if tile.elem_bytes != 4:
            super().emit_exchange(tile)
            return
        operand = tile.operand
        slot = tile.source_slot
        assert slot is not None
        value = self.pass_value(operand)
        self.hoist_scalars(value)
        row = self.row_var(slot)
        cols = self.local_cols(slot)
        packets = cols // 4
        # Under the 32-byte-unit swizzle a packet column lands on four of
        # the eight bank groups across a warp's rows (the XOR runs over the
        # row mod 4), so every store instruction took twice the wavefronts:
        # the lanes of rows 4-7 of each eight write the next packet instead
        # (packets of adjacent indices differ in parity, hence in bank
        # group half), which spreads each instruction over all eight.
        rotate = tile.swizzle == ATOM_32B_SWIZZLE and packets > 1
        with self.row_guard(slot):
            values = []
            for c in range(cols):
                self.evaluator.reg = (c // TCGEN05_LD_COLS, c % TCGEN05_LD_COLS)  # type: ignore[assignment]
                coords = self.element_coords(value, slot, c, operand.swap)
                values.append(self.evaluator.evaluate(value, coords))
            self.evaluator.reg = None
            turn = odd = ""
            if rotate:
                turn = self.bind("md_rot", "(md_lane // 4) % 2")
                odd = self.bind("md_rot", f"{turn} == 1")
            for packet in range(packets):
                if rotate:
                    other = (packet + 1) % packets
                    words = [
                        self.bind(
                            "md_v",
                            f"cutlass.Float32({values[4 * other + e]}) if {odd} "
                            f"else cutlass.Float32({values[4 * packet + e]})",
                        )
                        for e in range(4)
                    ]
                    index = f"({packet} + {turn}) % {packets}"
                    chunk = (
                        f"(md_cb{slot} // 4 + {index})" if self.has_cb(slot) else index
                    )
                else:
                    words = values[4 * packet : 4 * packet + 4]
                    chunk = self.chunk_expr(slot, packet, 4)
                address = self.tile_address(tile, "0", row, chunk)
                self.emit(f"{_RT}.sts_v4_f32({address}, {', '.join(words)})")

    def emit_convert_pass(
        self, tile: Tcgen05Tile, stage: str, idx_base: str, threads: int
    ) -> None:
        """A 16-bit raw tile widened through the pointwise DAG into the fp32
        (tf32) operand tile: raw packet ``p`` of a row holds columns ``8p ..
        8p + 7``, fp32 chunks ``2p`` and ``2p + 1``; fp32 raw tiles narrow
        as in the simple emitter."""
        operand = tile.operand
        load = operand.load
        assert load is not None
        if load.dtype == torch.float32 or tile.elem_bytes != 4:
            super().emit_convert_pass(tile, stage, idx_base, threads)
            return
        unpack = "unpack_f16x2" if load.dtype == torch.float16 else "unpack_bf16x2"
        value = self.pass_value(operand)
        self.hoist_scalars(value)
        raw_cpr = tile.raw_row_bytes // 16

        def body(prow: str, pch: str) -> None:
            words = [self.df.new_var("md_w") for _ in range(4)]
            self.emit(
                f"{', '.join(words)} = {_RUNTIME}.lds_v4_b32({self.raw_address(tile, stage, prow, pch)})"
            )
            rewrite(words, prow, pch)

        def rewrite(words: list[str], prow: str, pch: str) -> None:
            for q, word in enumerate(words):
                lo, hi = self.df.new_var("md_lo"), self.df.new_var("md_hi")
                self.emit(f"{lo}, {hi} = {_RUNTIME}.{unpack}({word})")
                self.evaluator.tile_leaves[(load.node, 2 * q)] = lo
                self.evaluator.tile_leaves[(load.node, 2 * q + 1)] = hi
            for half in range(2):
                values = []
                for e in range(4 * half, 4 * half + 4):
                    self.evaluator.element = e
                    coords = self.tile_coords(operand, prow, f"({pch} * 8 + {e})")
                    values.append(self.evaluator.evaluate(value, coords))
                self.evaluator.element = None
                chunk = f"({pch} * 2 + {half})" if half else f"({pch} * 2)"
                self.emit(
                    f"{_RT}.sts_v4_f32({self.tile_address(tile, stage, prow, chunk)}, "
                    f"{', '.join(values)})"
                )

        src_rows = tile.rows
        if tile.raw_offset != tile.offset:
            self.packets(
                src_rows * raw_cpr, threads, idx_base, raw_cpr, body, tag=tile.tag
            )
            return
        # The raw tile lands on the fp32 tile's own bytes
        # (``raw_overlays_tile``): every thread reads all of its raw packets
        # into registers, a CTA barrier, then every thread writes -- a
        # thread's fp32 row covers two threads' raw rows.
        rounds = self.packet_rounds(
            src_rows * raw_cpr, threads, idx_base, raw_cpr, tile.tag
        )
        states: list[list[str]] = []
        for prow, pch, guard in rounds:
            words = [self.df.new_var("md_w") for _ in range(4)]
            load_line = (
                f"{', '.join(words)} = {_RUNTIME}.lds_v4_b32("
                f"{self.raw_address(tile, stage, prow, pch)})"
            )
            if guard is None:
                self.emit(load_line)
            else:
                # The words the load defines are ``Uint32`` (``words``):
                # the join of the guarded and the fall-through path must
                # agree (``Int32`` here failed the DSL's type join on every
                # tile with fewer raw packets than threads).
                for word in words:
                    self.emit(f"{word} = cutlass.Uint32(0)")
                with self.nest(f"if {guard}:"):
                    self.emit(load_line)
            states.append(words)
        self.emit(self.sync)
        for words, (prow, pch, guard) in zip(states, rounds, strict=True):
            with self.block(f"if {guard}:" if guard else None):
                self.evaluator.push()
                rewrite(words, prow, pch)
                self.evaluator.pop()

    def emit_derived_pass(
        self, tile: Tcgen05Tile, stage: str, idx_base: str, threads: int
    ) -> None:
        """A pass chain's operand tile from the chain's aux tiles in this
        iteration's ring slot (``cute_mma_dag_derived='pass'``): every
        thread takes eight-element groups of the source rows round-robin
        (one 16-byte chunk of a 16-bit source, two of an fp32 one),
        evaluates the operand value through the chain's pointwise DAG in
        fp32 and writes the eight results into the UMMA tile -- two fp32
        packets for a tf32 operand (K-major, or MN-major under the 32-byte
        unit swizzle), one packed packet (rounded once) for a 16-bit one.
        The derived fragments of the chain never materialize."""
        program = self.program
        operand = tile.operand
        root = program.chain_root(operand)
        assert root is not None
        aux_by_node = {
            aux.access.node: aux for aux in self.tc.aux_tiles.get(tile.frame, ())
        }
        sources = [
            (access, aux_by_node[access.node]) for access in program.chain_loads(root)
        ]
        rows_axis, cols_axis = program.slots[program.frag_slots[root]]
        rows, cols = self.plan.size(rows_axis), self.plan.size(cols_axis)
        saved = self.evaluator.inline
        self.evaluator.inline = frozenset(
            step.node for step in program.pass_chains[root]
        )
        value = self.pass_value(operand)
        self.hoist_scalars(value)
        es = tile.elem_bytes
        groups = cols // 8

        def body(prow: str, pg: str) -> None:
            for access, aux in sources:
                if access.dtype == torch.float32:
                    # Group g of an fp32 row: its chunks 2g and 2g + 1.
                    for half in range(2):
                        chunk = f"({pg} * 2 + {half})"
                        names = [self.df.new_var("md_f") for _ in range(4)]
                        self.emit(
                            f"{', '.join(names)} = {_RT}.lds_v4_f32("
                            f"{self.aux_address(aux, stage, prow, chunk)})"
                        )
                        for e, name in enumerate(names):
                            self.set_tile_leaf(access, 4 * half + e, name)
                    continue
                unpack = (
                    "unpack_f16x2" if access.dtype == torch.float16 else "unpack_bf16x2"
                )
                words = [self.df.new_var("md_w") for _ in range(4)]
                self.emit(
                    f"{', '.join(words)} = {_RUNTIME}.lds_v4_b32("
                    f"{self.aux_address(aux, stage, prow, pg)})"
                )
                for q, word in enumerate(words):
                    lo, hi = self.df.new_var("md_lo"), self.df.new_var("md_hi")
                    self.emit(f"{lo}, {hi} = {_RUNTIME}.{unpack}({word})")
                    self.set_tile_leaf(access, 2 * q, lo)
                    self.set_tile_leaf(access, 2 * q + 1, hi)
            values = []
            for e in range(8):
                self.evaluator.element = e
                coords = self.tile_coords(operand, prow, f"({pg} * 8 + {e})")
                values.append(self.evaluator.evaluate(value, coords))
            self.evaluator.element = None
            if es == 4:
                for half in range(2):
                    chunk = f"({pg} * 2 + {half})"
                    self.emit(
                        f"{_RT}.sts_v4_f32({self.tile_address(tile, stage, prow, chunk)}, "
                        f"{', '.join(values[4 * half : 4 * half + 4])})"
                    )
                return
            packed = [
                self.pack(values[2 * q], values[2 * q + 1], operand.dtype)
                for q in range(4)
            ]
            self.emit(
                f"{_RUNTIME}.sts_v4_b32({self.tile_address(tile, stage, prow, pg)}, "
                f"{', '.join(packed)})"
            )

        self.packets(rows * groups, threads, idx_base, groups, body, tag=tile.tag)
        self.evaluator.inline = saved

    def tile_base(self, tile: Tcgen05Tile, stage: str) -> str:
        if tile.ring:
            return (
                f"md_s0 + {self.tc.ring_offsets[tile.frame]} + ({stage}) * "
                f"{self.tc.ring_bytes[tile.frame]} + {tile.offset}"
            )
        return f"md_s0 + {tile.offset}"

    def raw_address(self, tile: Tcgen05Tile, stage: str, prow: str, pch: str) -> str:
        if tile.ring:
            base = (
                f"md_s0 + {self.tc.ring_offsets[tile.frame]} + ({stage}) * "
                f"{self.tc.ring_bytes[tile.frame]} + {tile.raw_offset}"
            )
        else:
            base = f"md_s0 + {tile.raw_offset}"
        return f"{base} + {prow} * {tile.raw_row_bytes} + {pch} * 16"

    def staging_base(self, store: Store, parity: str) -> str:
        slot = self.slot(self.program.frag_slots[store.frag])
        offset = self.tc.staging_offsets[store.access.node]
        if staging_copies(self.program, store) == 2:
            tile = _align(
                slot.rows * slot.cols * store.access.dtype.itemsize, SLAB_ALIGNMENT
            )
            return f"md_s0 + {offset} + ({parity}) * {tile}"
        return f"md_s0 + {offset}"

    def scratch_base(self) -> str:
        if self.tc.scratch_offset < 0:
            # (``region_needs_scratch`` laid none out: fail closed.)
            raise _decline("a vector takes the scratch the layout left out")
        return f"md_s0 + {self.tc.scratch_offset}"

    def cluster_exchange_base(self) -> str:
        """The first cluster exchange buffer (behind the warps' scratch)."""
        return f"{self.scratch_base()} + {TCGEN05_EPILOGUE_WARPS * SCRATCH_ENTRIES * 4}"

    @property
    def split_reduces(self) -> list[Reduce]:
        """The row reductions along the split axis, in program order (one
        exchange round each)."""
        if self.plan.cluster <= 1:
            return []
        program = self.program
        return [
            step
            for step in program.reduces
            if step.frag is not None
            and step.orient == "rows"
            and self.is_split_axis(program.slots[program.frag_slots[step.frag]][1])
        ]

    @property
    def fixup(self) -> bool:
        """Whether the split's CTAs form the fixup grid (``cute_mma_dag_split
        = "fixup"`` or ``"pair"``): the N tiles of a row tile folded into the
        launch dim, the row sums exchanged through a global workspace."""
        return self.plan.cluster > 1 and self.plan.split_mode in MMA_DAG_SPLIT_GRID

    def batch_lead(self) -> str:
        """The header of a block that issues or commits a batch: the
        issuing warp's (``lead``), and under the pair split the leader's
        alone, whose batches run over both CTAs."""
        if self.pair:
            return f"if md_warp == {self.lead_warp} and md_half == 0:"
        return self.lead()

    @property
    def exchange_halves(self) -> int:
        """Partials a row sends into one exchange round per tile: one, or
        the warp pair's two under the split epilogue (warps w and w + 4
        each reduce their half of the row's columns; the round carries
        both, the first half first)."""
        return 2 if self.split else 1

    @property
    def cluster_reduces(self) -> bool:
        """Whether some row reduction runs along the cluster-split axis
        through distributed shared memory (the cluster barrier and exchange
        buffers are needed)."""
        return bool(self.split_reduces) and not self.fixup

    @property
    def cluster_exchange_rows(self) -> int:
        """Rows of one half of the cluster exchange buffers: the tallest
        fragment a split reduce reduces.  The halves of every round start
        that far apart, so a round of a shorter fragment in the second half
        does not write into the rows a taller one's round holds in the
        first while a peer still reads them."""
        program = self.program
        return max(
            self.slot(program.frag_slots[cast("Node", step.frag)]).rows
            for step in self.split_reduces
        )

    @property
    def cluster_rounds_counted(self) -> bool:
        """Whether the cluster exchange's rounds are numbered when they run
        (``emit_cluster_exchange``): some row reduction along the split axis
        sits inside a loop, so how many rounds a CTA has run ahead of a
        round is not known when the round is rendered."""
        return self.cluster_reduces and any(
            step.loop >= 0 for step in self.split_reduces
        )

    @property
    def fixup_rows(self) -> int:
        """Rows of the fragments the fixup rounds reduce (one partial per
        row and round; the root tile's rows)."""
        program = self.program
        rows = {
            self.slot(program.frag_slots[cast("Node", step.frag)]).rows
            for step in self.split_reduces
        }
        assert len(rows) == 1, rows
        return rows.pop()

    def define_axis_bases(self) -> None:
        if not self.fixup:
            super().define_axis_bases()
            return
        # The fixup grid: the launch dim holds the row tiles times the N
        # tiles, the N tile fastest (``md_mtile``, ``md_crank``).
        for axis in self.program.axes:
            if self.is_split_axis(axis):
                self.emit(
                    f"{self.axis_base(axis)} = {self.axis_product(axis, 'md_crank')}"
                )
            elif axis.kind == AXIS_ROOT:
                self.emit(
                    f"{self.axis_base(axis)} = {self.axis_product(axis, 'md_mtile')}"
                )
            elif axis.kind not in (AXIS_LOOP, AXIS_RDIM):
                self.emit(
                    f"{self.axis_base(axis)} = {self.index_cast(self.cg.tile_begin_var(axis.block_id))}"
                )
        self.define_trip_counts()

    # -- the split's exchange rounds --------------------------------------------

    @property
    def fused_variance(self) -> tuple[Reduce, Reduce, int] | None:
        """``(sum, var, width)`` when the split reduces are exactly the row
        sum of a fragment and the row sum of its squared deviations from
        that sum over the axis extent (a layer norm's mean and centered
        variance): one exchange round carries each tile's sum and its
        second moment about the tile's own mean, combined pairwise in tile
        order (Chan et al.), instead of a round per reduction.  ``width``
        is the columns of a tile (the CTA's slice)."""
        if self._fused_variance is not None:
            return self._fused_variance or None
        self._fused_variance = ()
        reduces = self.split_reduces
        if len(reduces) != 2:
            return None
        first, second = reduces
        if self.cluster_rounds_counted:
            # The pair's round takes both halves of the cluster exchange,
            # which a round that repeats has to alternate.
            return None
        program = self.program
        # The values through their ``_mask_to`` wrappers (whole tiles).
        if (
            first.kind != "sum"
            or second.kind != "sum"
            or first.frag is None
            or first.frag is not second.frag
            or program.resolve(first.value) is not program.resolve(first.frag)
        ):
            return None
        axis = program.axes[self.plan.split_axis]
        means = [op for op in program.vec_ops if op.slot == first.slot]
        if len(means) != 1:
            return None
        mean = means[0].node
        if not (
            _is_call(mean, torch.ops.aten.div.Tensor)
            and len(mean.args) == 2
            and mean.args[0] is first.node
            and mean.args[1] == axis.extent
        ):
            return None
        value = program.resolve(second.value)
        if (
            _is_call(value, torch.ops.aten.mul.Tensor)
            and len(value.args) == 2
            and value.args[1] is value.args[0]
        ) or (
            _is_call(value, torch.ops.aten.pow.Tensor_Scalar)
            and len(value.args) == 2
            and value.args[1] == 2
        ):
            deviation = value.args[0]
        else:
            return None
        if not isinstance(deviation, torch.fx.Node):
            return None
        deviation = program.resolve(deviation)
        if not (
            _is_call(deviation, torch.ops.aten.sub.Tensor)
            and len(deviation.args) == 2
            and isinstance(deviation.args[0], torch.fx.Node)
            and program.resolve(deviation.args[0]) is program.resolve(first.frag)
            and deviation.args[1] is mean
        ):
            return None
        self._fused_variance = (first, second, self.plan.size(axis))
        return self._fused_variance

    @property
    def split_rounds(self) -> int:
        """Exchange rounds of the split: one per split reduce, the fused
        pair one."""
        return len(self.split_reduces) - (1 if self.fused_variance is not None else 0)

    @property
    def fixup_slabs(self) -> int:
        """Partial vectors the fixup workspace holds per row tile: one per
        split reduce (the fused pair's round carries two), and
        ``FIXUP_LOOP_SLABS`` for a reduce inside a loop."""
        return sum(
            FIXUP_LOOP_SLABS if step.loop >= 0 else 1 for step in self.split_reduces
        )

    def emit_fixup_loop_slab_clear(self) -> None:
        """Ahead of the first top-level loop: every CTA overwrites its own
        records in the slabs of the rounds inside loops with a word no tag
        equals (a tag's high word is odd).

        A round inside a loop writes the slab of its count's parity, and
        the trip count of a loop with loaded bounds is the launch's own: a
        launch that runs the round once leaves the other slab as an earlier
        launch wrote it, and a later launch of more trips whose generation
        the ticket counter has come round to would take those records for
        its peers' (a loop of ``bounds[1] - bounds[0]`` trips on GB300,
        the counter moved by hand: 9 of 20 such launches put another
        launch's partials into their rows).  With every record cleared
        here, a slab holds at a launch's end that launch's records or this
        word, so the next launch finds in it another generation or no tag
        at all, whatever the trip counts of the launches before.  A thread
        clears the records it later stores, ahead of its first store."""
        if self.fixup_cleared_slabs is not None or not self.fixup:
            return
        program = self.program
        parts = self.plan.cluster * self.exchange_halves
        # The rounds take their slabs in the reduces' order
        # (``emit_fixup_exchange`` checks its own against these).
        looped: list[tuple[int, int]] = []
        first = 0
        for step in self.split_reduces:
            if step.loop >= 0:
                assert step.frag is not None
                looped.append((first, program.frag_slots[step.frag]))
            first += FIXUP_LOOP_SLABS if step.loop >= 0 else 1
        if not looped:
            return
        self.fixup_cleared_slabs = frozenset(
            slab
            for first, _slot in looped
            for slab in range(first, first + FIXUP_LOOP_SLABS)
        )
        with self.block("if md_epi:"):
            for first, frag_slot in looped:
                rows = self.slot(frag_slot).rows
                row = self.row_var(frag_slot)
                guard = "if md_lane < 16:" if self.half_rows(frag_slot) else None
                with self.block(guard):
                    for slab in range(first, first + FIXUP_LOOP_SLABS):
                        self.emit(
                            f"{_RT}.st_relaxed_gpu_b64({FIXUP_WORKSPACE_PARAM} + "
                            f"cutlass.Int64({slab} * md_rows + md_mtile) * "
                            f"{parts * rows * FIXUP_RECORD_BYTES} + cutlass.Int64("
                            f"{self.fixup_sender} * {rows} + {row}) * "
                            f"{FIXUP_RECORD_BYTES}, cutlass.Int64(0))"
                        )

    def fixup_round_counter(self, step: Reduce) -> str:
        """The thread's count of the rounds a split reduce inside a loop has
        run in this launch (every CTA of a row tile runs the same loops, so
        the peers' counts agree)."""
        assert step.loop >= 0
        return f"md_fxi{self.split_reduces.index(step)}"

    def emit_split_exchange(
        self, partials: Sequence[str], frag_slot: int
    ) -> list[list[str]]:
        """One round of the split's exchange: this CTA's row ``partials``
        (one fp32 per row each) go out, every tile's come back -- per
        partial the T values in tile (rank) order, the same order in every
        CTA, so sums over them agree bitwise across the split."""
        if self.fixup:
            return self.emit_fixup_exchange(partials, frag_slot)
        return self.emit_cluster_exchange(partials, frag_slot)

    def emit_ordered_reduce(self, values: Sequence[str], kind: str = "sum") -> str:
        """The values reduced in order (the tile order of an exchange)."""
        total = values[0]
        for value in values[1:]:
            total = self.bind("md_s", _reduce_combine(kind, total, value))
        return total

    def emit_fused_variance(
        self, total: str, values: Sequence[str], frag_slot: int, width: int
    ) -> str:
        """The fused pair's round (``fused_variance``): this tile's sum
        ``total`` and its second moment about its own mean (over the
        thread's ``values``, the lane halves and the tile's columns), then
        the tiles' pairs combined in tile order -- the sum exactly as the
        plain round would (bitwise the mean of the two-round form), the
        second moments by Chan's update.  Returns the sum; the variance
        reduce reads ``fused_m2``."""
        m2 = self.emit_second_moment(total, values, width)
        return self.emit_moment_exchange(total, m2, frag_slot, width)

    def emit_second_moment(self, total: str, values: Sequence[str], width: int) -> str:
        """The sum of the squared deviations of ``values`` (``width`` of
        them) from their own mean ``total / width``."""
        mean = self.bind("md_s", f"{total} / cutlass.Float32({width}.0)")
        squares = []
        for value in values:
            deviation = self.bind("md_s", f"{value} - {mean}")
            squares.append(self.bind("md_s", f"{deviation} * {deviation}"))
        return self.emit_tree_reduce(squares)

    def emit_chan_update(
        self,
        s_run: str,
        m2_run: str,
        n_run: int,
        s_new: str,
        m2_new: str,
        n_new: int,
    ) -> tuple[str, str, int]:
        """Chan's update: the running (sum, second moment, count) combined
        with a further group's (the groups in a fixed order)."""
        n_all = n_run + n_new
        mean_run = self.bind("md_s", f"{s_run} / cutlass.Float32({n_run}.0)")
        mean_new = self.bind("md_s", f"{s_new} / cutlass.Float32({n_new}.0)")
        delta = self.bind("md_s", f"{mean_new} - {mean_run}")
        coefficient = n_run * n_new / n_all
        m2_all = self.bind(
            "md_s",
            f"{m2_run} + {m2_new} + {delta} * {delta} "
            f"* cutlass.Float32({coefficient!r})",
        )
        s_all = self.bind("md_s", f"{s_run} + {s_new}")
        return s_all, m2_all, n_all

    def emit_moment_exchange(
        self, total: str, m2: str, frag_slot: int, width: int
    ) -> str:
        """The fused pair's round over this thread's sum ``total`` and
        second moment ``m2`` (``width`` columns: the tile's, or the warp
        pair's half of them under the split epilogue): the round's pairs
        combined in column order by Chan's update.  Returns the sum; sets
        ``fused_m2``."""
        if self.half_cols(frag_slot):
            m2 = self.bind("md_s", f"{m2} + cute.arch.shuffle_sync_bfly({m2}, 16)")
        sums, moments = self.emit_split_exchange([total, m2], frag_slot)
        s_run, m2_run, n_run = sums[0], moments[0], width
        for tile in range(1, len(sums)):
            s_run, m2_run, n_run = self.emit_chan_update(
                s_run, m2_run, n_run, sums[tile], moments[tile], width
            )
        self.fused_m2 = m2_run
        return s_run

    def emit_tree_reduce(self, values: Sequence[str], kind: str = "sum") -> str:
        """A pairwise tree over ``values``: eight dependent operations for
        256 columns instead of 255."""
        level = list(values)
        while len(level) > 1:
            level = [
                self.bind("md_s", _reduce_combine(kind, level[i], level[i + 1]))
                if i + 1 < len(level)
                else level[i]
                for i in range(0, len(level), 2)
            ]
        return level[0]

    @property
    def fixup_record_bytes(self) -> int:
        """Bytes of the fixup workspace's partial records per row tile (every
        slab: ``tiles x halves x rows`` records of ``FIXUP_RECORD_BYTES``,
        the halves the split epilogue's, ``exchange_halves``)."""
        return (
            self.fixup_slabs
            * self.plan.cluster
            * self.exchange_halves
            * self.fixup_rows
            * FIXUP_RECORD_BYTES
        )

    @property
    def fixup_sender(self) -> str:
        """This thread's place among a row's records of a fixup round: the
        tile's, or under the split epilogue the tile's warp-pair half's (a
        tile's first half ahead of its second)."""
        if self.exchange_halves == 1:
            return "md_crank"
        return "(md_crank * 2 + md_warp // 4)"

    @property
    def fixup_sync(self) -> str:
        """The barrier of a fixup round.  The round runs in the epilogue
        warps' branch (``if md_epi:``), so it is theirs: the CTA barrier
        where every warp of the CTA is an epilogue warp, their counted one
        (``epilogue_sync``) beside warps that skip the branch (an eight-warp
        CTA under the row or the streamed epilogue, the MMA warp of
        ``cute_mma_dag_pass_warps="mma"``), where a CTA barrier would be
        joined by whichever barrier those warps reach next."""
        if self.plan.launch_threads == 32 * self.epilogue_warps:
            return self.sync
        return self.epilogue_sync

    def fixup_ticket_counter(self) -> str:
        """Address of the row tile's ticket counter: one u32 per row tile
        behind the records."""
        return (
            f"{FIXUP_WORKSPACE_PARAM} + cutlass.Int64(md_rows) * {self.fixup_record_bytes} "
            f"+ cutlass.Int64(md_mtile) * {4 * FIXUP_COUNTERS}"
        )

    def emit_fixup_ticket(self) -> None:
        """Thread 0 draws this CTA's ticket of the launch from the row tile's
        ticket counter: every CTA of a row tile draws one per launch, so the
        ``tiles`` (a power of two) tickets of a launch share their high bits,
        the launch's generation.  The add is relaxed and its value is first
        read where the ticket is shared (``emit_fixup_ticket_store``): at
        the CTA barrier behind the kernel's first top-level loop (the first
        round's own where no loop stands ahead of it), when the add has
        long returned and no thread waits for it, or, for a round inside a
        loop, at a barrier ahead of that loop, where thread 0 waits for the
        add (the loop's rounds read the ticket).  It sits behind the
        dependent-launch wait, when the previous kernel in the stream (an
        earlier launch of this one) drew all of its own.

        A launch that draws its tickets writes its records: under a root
        guard (``MmaDagProgram.guard``) the draw stands in the guard's
        branch with the rounds (``render``).  A launch whose guard is false
        would otherwise move the generation on and leave the records of the
        last launch that ran, which a later launch finds under its own tag
        once the counter has come round (``1 << 32`` tickets on)."""
        with self.nest("if md_tidx == 0:"):
            self.emit(
                f"md_fxk = {_RT}.atom_add_relaxed_gpu_u32({self.fixup_ticket_counter()}, 1)"
            )

    def emit_fixup_ticket_store(self) -> None:
        """Ahead of a CTA barrier at the kernel's top level: thread 0 leaves
        its ticket (``emit_fixup_ticket``) in the shared word.  The first
        such barrier carries it: the one behind the first top-level loop,
        which costs the round no barrier of its own (the add returned long
        ago), the first round's own where no loop stands ahead of it, or
        one ahead of the loop where a round runs inside it."""
        if not (self.fixup and self.split_reduces) or self.fixup_ticket_shared:
            return
        with self.nest("if md_tidx == 0:"):
            self.emit("md_fxs[0] = md_fxk")

    def emit_fixup_ticket_load(self) -> None:
        """Behind that barrier: every thread's copy of the ticket, and the
        launch's tag in the records' high word.  The copy is converted to
        the Uint32 the ticket is ahead of the barrier: an element of the
        shared word reads as an Int32, and under a root guard the barrier
        stands in the guard's branch, at whose end the DSL joins the two
        types of the name (it refuses two that differ)."""
        if not (self.fixup and self.split_reduces) or self.fixup_ticket_shared:
            return
        shift = self.plan.cluster.bit_length() - 1
        self.emit("md_fxk = cutlass.Uint32(md_fxs[0])")
        self.emit(f"md_fxw = cutlass.Int64((md_fxk >> {shift}) * 2 + 1) << 32")
        self.fixup_ticket_shared = True

    def emit_fixup_exchange(
        self, partials: Sequence[str], frag_slot: int
    ) -> list[list[str]]:
        """A round through the fixup workspace.  A partial travels as one
        64-bit record, the launch's tag above the fp32 bits, stored and read
        whole with relaxed atomics: a record says itself whether it is this
        launch's, so no store has to be ordered before a read and no thread
        waits for a release or an arrival.  The owner lanes store the rows'
        records (one slab per partial); behind a CTA barrier and a pause
        (``MMA_DAG_FIXUP_SETTLE_KEY``: the peers of the row tile store
        within a few hundred cycles) every thread reads the records of its row -- T
        of them, or under the split epilogue the 2 T of the tiles' warp
        pairs (a tile's first half, then its second: column order) -- and
        reads them again while one of them carries another tag.  The
        barrier is the round's threads' (``fixup_sync``).

        The first read is speculative: it goes out once, straight-line, and
        in the common case every record is there.  Nothing but the tags
        says so.  A CTA whose peers are not resident yet (a grid of more
        CTAs than the device runs at once) reads its rows again and again
        until they launched and stored.

        The barrier is also where the kernel may give its tensor memory
        back (``fixup_release``, ``hoist_tensor_memory_release``): the
        partials were read from it, so when nothing behind the round reads
        it again warp 0 releases under the pause instead of at the kernel's
        end.

        The tag is the launch's generation (``emit_fixup_ticket``) made odd:
        the workspace starts zeroed, the generation grows by one per launch
        that draws its tickets, and every such launch rewrites every record
        of the row tile (a launch whose root guard is false draws none and
        writes none), so a record of another launch never carries it.  The
        counter is never reset, and the tags compare whole.

        A round inside a loop (the reduce's ``loop``) runs once per
        iteration, in every CTA of the row tile alike, and a record of the
        launch is then not yet a record of the iteration.  Such a round
        counts itself (``fixup_round_counter``), writes the slab of its
        count's parity (``FIXUP_LOOP_SLABS``) and tags with the count as
        well (``FIXUP_ITERATION_BITS``, in the top bits of the tag).  A CTA
        writes a slab again two rounds on, which it reaches only behind the
        round between, for which every peer stored a record, which each
        peer does only once it has read this round: no record is replaced
        while a peer needs it.  What a slab holds ahead of this round's
        records is the round's two back (another count), the word its CTA
        cleared it with ahead of the loops, or a record of the launch
        before (another generation: with the clear,
        ``emit_fixup_loop_slab_clear``, a launch leaves no record of an
        earlier one behind, whatever its trip count), so none is taken.
        The ticket is shared ahead of the loop (``emit_region_loop``)."""
        tiles = self.plan.cluster
        # Records a slab holds per row tile and row: the tiles', twice under
        # the split epilogue.
        parts = tiles * self.exchange_halves
        rounds = self.split_rounds
        index = self.fixup_round
        self.fixup_round += 1
        assert index < rounds, (index, rounds)
        rows = self.slot(frag_slot).rows
        assert rows == self.fixup_rows
        row = self.row_var(frag_slot)
        shift = tiles.bit_length() - 1
        assert tiles == 1 << shift, tiles
        sync = self.fixup_sync
        sender = self.fixup_sender
        step = self.fixup_step
        looped = step is not None and step.loop >= 0
        assert looped == bool(self.values), (looped, self.values)
        if not self.fixup_ticket_shared:
            # (No top-level loop's barrier carried the ticket: this one.)
            assert not looped
            self.emit_fixup_ticket_store()
            self.emit(sync)
            self.emit_fixup_ticket_load()
        tag, parity, count = "md_fxw", "", ""
        if looped:
            assert step is not None
            count = self.fixup_round_counter(step)
            tag = self.bind(
                "md_fxt",
                f"md_fxw ^ (cutlass.Int64({count} & {(1 << FIXUP_ITERATION_BITS) - 1}) "
                f"<< {64 - FIXUP_ITERATION_BITS})",
            )
            parity = f" + ({count} & {FIXUP_LOOP_SLABS - 1})"
        bases = []
        for partial in partials:
            slab = self.fixup_slab
            self.fixup_slab += FIXUP_LOOP_SLABS if looped else 1
            assert self.fixup_slab <= self.fixup_slabs
            if looped:
                # (the slabs ``emit_fixup_loop_slab_clear`` cleared)
                cleared = self.fixup_cleared_slabs
                assert cleared is not None
                assert cleared.issuperset(range(slab, slab + FIXUP_LOOP_SLABS))
            # The slab's records of this row tile: [n tile][half][row].
            base = self.bind(
                "md_fx",
                f"{FIXUP_WORKSPACE_PARAM} + cutlass.Int64(({slab}{parity}) * md_rows "
                f"+ md_mtile) * {parts * rows * FIXUP_RECORD_BYTES}"
                if looped
                else f"{FIXUP_WORKSPACE_PARAM} + cutlass.Int64({slab} * md_rows + md_mtile) "
                f"* {parts * rows * FIXUP_RECORD_BYTES}",
            )
            with self.block("if md_lane < 16:" if self.half_rows(frag_slot) else None):
                self.emit(
                    f"{_RT}.st_relaxed_gpu_b64({base} + cutlass.Int64({sender} * {rows} "
                    f"+ {row}) * {FIXUP_RECORD_BYTES}, {tag} | cutlass.Int64("
                    f"{_RUNTIME}.f32_bits({partial})))"
                )
            bases.append(base)
        # The round's barrier (``fixup_sync``): every warp starts its pause
        # when the last one's records went out (behind warp 0's release and
        # a second barrier where the release is hoisted here).
        self.fixup_release = (len(self.lines), self.indent, sync)
        self.emit(sync)
        self.emit(f"{_RT}.spin_cycles_u32(cutlass.Uint32({self.plan.fixup_settle}))")
        words = [
            [self.df.new_var("md_fw") for _part in range(parts)] for _base in bases
        ]
        stale = self.df.new_var("md_fb")
        mismatch = " | ".join(
            f"({name} ^ {tag})" for slab_words in words for name in slab_words
        )

        def read() -> None:
            for base, slab_words in zip(bases, words, strict=True):
                for part, name in enumerate(slab_words):
                    self.emit(
                        f"{name} = {_RT}.ld_relaxed_gpu_b64({base} + cutlass.Int64("
                        f"{part * rows} + {row}) * {FIXUP_RECORD_BYTES})"
                    )
            self.emit(f"{stale} = ({mismatch}) >> 32")

        # (Two copies of the read on purpose: one loop that also holds the
        # first read costs the kernel 0.2 us, 6.40 to 6.48 against 6.14 to
        # 6.27 on the matmul + layer norm above.)
        read()
        with self.nest(f"while {stale} != 0:"):
            read()
        if looped:
            self.emit(f"{count} = {count} + 1")
        return [
            [
                self.bind(
                    "md_s",
                    f"{_RUNTIME}.bits_f32(cutlass.Uint32({name} & 4294967295))",
                )
                for name in slab_words
            ]
            for slab_words in words
        ]

    def emit_cluster_exchange(
        self, partials: Sequence[str], frag_slot: int
    ) -> list[list[str]]:
        """A round through distributed shared memory: every thread pushes
        its row's partials into the exchange buffers of every CTA of the
        cluster (``st.async`` completing bytes on the peer's barrier of this
        round's parity; one thread expects the cluster's bytes on its own),
        waits for its own barrier (every peer's partials landed) and reads
        the ranks' values from local shared memory."""
        if self.split:
            # (``mma_dag_epilogue_reason`` keeps such a program's split
            # epilogue to the fixup grid; fail closed.)
            raise _decline(
                "a row reduction under the split epilogue needs the fixup round"
            )
        cluster = self.plan.cluster
        rows = self.slot(frag_slot).rows
        row = self.row_var(frag_slot)
        index = self.cluster_round
        self.cluster_round += 1
        copies = len(partials)
        # A single-partial round alternates the two buffer halves by round
        # parity (the wait for round r+1 proves every peer read round r);
        # the fused pair's round (the only one) takes both halves.
        first = (index % 2) if copies == 1 else 0
        # The round's number is its place in the program where no round
        # repeats.  With a round inside a loop (``cluster_rounds_counted``)
        # every round takes its half, its barrier and the barrier's phase
        # from ``md_cxi``, the rounds this CTA has run: a round that
        # repeated under its place's number would wait for a phase its
        # barrier completed an iteration ago and read the half before the
        # peers' partials of this iteration landed.  Every CTA of the
        # cluster runs the same rounds, so the counts agree.
        counted = self.cluster_rounds_counted
        region = CLUSTER_EXCHANGE_COPIES * SCRATCH_ENTRIES * 4
        # (One half: every round's, whatever its fragment's height.)
        half_bytes = cluster * self.cluster_exchange_rows * 4
        assert rows * cluster * 4 <= half_bytes
        if ((1 if counted else first) + copies) * half_bytes > region:
            raise _decline(
                f"{copies} partials of {rows} rows over {cluster} CTAs exceed the "
                "cluster exchange buffers"
            )
        if counted:
            # (``fused_variance`` leaves the pair to two rounds here.)
            assert copies == 1
            half = self.bind("md_cxh", "md_cxi & 1")
            buffers = [
                self.bind(
                    "md_cx",
                    f"{self.cluster_exchange_base()} + {half} * {half_bytes}",
                )
            ]
            barrier = self.bind("md_cxb", f"md_clb + {half}")
            remote = self.bind("md_cxr", f"md_clb_addr + {half} * 8")
            phase = "(md_cxi >> 1) & 1"
        else:
            buffers = [
                self.bind(
                    "md_cx",
                    f"{self.cluster_exchange_base()} + {(first + copy) * half_bytes}",
                )
                for copy in range(copies)
            ]
            barrier = self.bind("md_cxb", f"md_clb + {index % 2}")
            remote = f"md_clb_addr + {(index % 2) * 8}"
            phase = str((index // 2) & 1)
        with self.nest("if md_tidx == 0:"):
            self.emit(
                f"{_PRIMS}.mbarrier_arrive_expect_tx({barrier}, {copies * cluster * rows * 4})"
            )
        # One push per row: the lanes 16-31 of a 64-row fragment hold the
        # rows of lanes 0-15 (the same total, or idle copies), and every
        # pushed word counts against the peers' expected bytes.  Those lanes
        # read the buffers of every round but push against none: the warp
        # barrier orders their reads of the round before ahead of this
        # warp's pushes.  A peer pushes the next round into that round's
        # half once its wait for this round passes, which takes these
        # pushes and nothing of the lanes that only read.  So every round
        # but a program's first takes the barrier (a further round may
        # follow it), and a counted round always does.
        if self.half_rows(frag_slot) and (counted or index >= 1):
            self.emit("cute.arch.sync_warp()")
        with self.block("if md_lane < 16:" if self.half_rows(frag_slot) else None):
            for buffer, partial in zip(buffers, partials, strict=True):
                for rank in range(cluster):
                    self.emit(
                        f"{_RT}.st_async_remote_f32({buffer} + (md_crank * {rows} + {row}) * 4, "
                        f"{remote}, {rank}, {partial})"
                    )
        self.emit(f"{_RT}.mbar_wait_cluster({barrier}, {phase})")
        if counted:
            self.emit("md_cxi = md_cxi + 1")
        return [
            [
                self.bind(
                    "md_s",
                    f"{_RUNTIME}.lds_f32({buffer} + ({rank * rows} + {row}) * 4)",
                )
                for rank in range(cluster)
            ]
            for buffer in buffers
        ]

    @property
    def epilogue_sync(self) -> str:
        return (
            f"cute.arch.barrier(barrier_id={EPILOGUE_BARRIER_ID}, "
            f"number_of_threads={32 * self.epilogue_warps})"
        )

    # -- derived values' tile inputs ------------------------------------------

    def aux_tile(self, step: Derived, access: Access) -> AuxTile | None:
        for tile in self.tc.aux_tiles.get(step.loop, ()):
            if tile.access.node is access.node:
                return tile
        return None

    def aux_address(self, tile: AuxTile, stage: str, row: str, chunk: str) -> str:
        """Byte address of 16-byte chunk ``chunk`` of row ``row`` of the aux
        tile in ring slot ``stage`` (the operand tiles' UMMA layout: slabs of
        one swizzle atom width, the atom's XOR swizzle inside)."""
        cpa = tile.chunks_per_atom
        if tile.slabs == 1:
            slab, local = "0", chunk
        else:
            slab, local = f"({chunk}) // {cpa}", f"({chunk}) % {cpa}"
        base = f"md_s0 + {tile.offset}"
        if tile.ring:
            base = (
                f"md_s0 + {self.tc.ring_offsets[tile.frame]} + ({stage}) * "
                f"{self.tc.ring_bytes[tile.frame]} + {tile.offset}"
            )
        terms = [
            base,
            f"{row} * {tile.atom_bytes}",
            f"{_swizzled_chunk(row, local, cpa)} * 16",
        ]
        if slab != "0":
            terms.append(f"{slab} * {tile.slab_bytes}")
        return " + ".join(terms)

    def emit_derived_access_prefetch(self, step: Derived, access: Access) -> None:
        """This thread's row of a tile input from its ring slot: one 16-byte
        shared load per chunk (four fp32 or eight 16-bit columns) in place
        of the per-pair global loads."""
        tile = self.aux_tile(step, access)
        if tile is None:
            super().emit_derived_access_prefetch(step, access)
            return
        if not tile.ring and tile.tma is not None and tile.key not in self.settled:
            # A root aux tile of its own TMA (the root group, issued at the
            # kernel's start): the reading threads wait for it once.
            self.emit(
                f"{_RT}.mbar_wait({self.sf_name(tile.frame)}, {self.staged_phase(tile.frame)})"
            )
            self.settled.add(tile.key)
            self.root_aux_read = True
        if (
            not tile.ring
            and tile.owner_key is not None
            and tile.owner_key not in self.settled
            and self.tc.staged_tx.get(tile.frame)
        ):
            # A staged / hoisted owner its consumers' settle has not waited
            # yet: its TMA landed on the frame's barrier (a direct tile, no
            # pass to run).  The reads may sit under the epilogue warps'
            # guard, so the owner stays unsettled for the consumers' wait
            # (a wait on a completed phase returns at once).
            self.emit(
                f"{_RT}.mbar_wait({self.sf_name(tile.frame)}, {self.staged_phase(tile.frame)})"
            )
        slot = step.slot
        per_chunk = 16 // tile.elem_bytes
        stage = self.stage_expr(tile.frame) if tile.ring else "0"
        row = self.row_var(slot)
        for col in range(0, self.local_cols(slot), per_chunk):
            chunk = self.chunk_expr(slot, col // per_chunk, per_chunk)
            address = self.aux_address(tile, stage, row, chunk)
            if tile.elem_bytes == 4:
                names = [self.df.new_var("md_f") for _ in range(4)]
                self.emit(f"{', '.join(names)} = {_RT}.lds_v4_f32({address})")
                for q in range(2):
                    self.derived_words[(access.node, col + 2 * q)] = (
                        names[2 * q],
                        names[2 * q + 1],
                    )
            else:
                names = [self.df.new_var("md_u") for _ in range(4)]
                self.emit(f"{', '.join(names)} = {_RUNTIME}.lds_v4_b32({address})")
                for q in range(4):
                    self.derived_words[(access.node, col + 2 * q)] = (names[q],)

    def emit_derived(self, step: Derived, loaded: set[int]) -> None:
        """Outside a ring iteration's prefetch (an outer loop, the root), a
        derived value's shared tile inputs are read here, just ahead of the
        value, and forgotten after it (the registers live in this block)."""
        fresh = []
        for access in step.loads:
            if (access.node, 0) in self.derived_words:
                continue
            if self.aux_tile(step, access) is not None:
                self.emit_derived_access_prefetch(step, access)
                fresh.append(access.node)
        super().emit_derived(step, loaded)
        if step.slot in self.resident:
            # The carry's next value: into its registers (the base emitter
            # left the result array as the block's register source).
            prefix = self.slot_regs.pop(step.slot)
            for chunk, j, scalar in self.resident_names(step.slot):
                self.emit(f"{scalar} = {prefix}{chunk}[{j}]")
        for node in fresh:
            for key in [key for key in self.derived_words if key[0] is node]:
                del self.derived_words[key]

    def forget_overlaid(self, tile: Tcgen05Tile) -> None:
        """Writing ``tile`` stales every exchange tile of its frame sharing
        its bytes (another batch phase of the loop, ``exchange_phases``; a
        root tile of another segment): such a tile has no later consumer
        by construction, and would be exchanged again if one appeared."""
        start, end = tile.offset, tile.offset + tile.bytes
        for other in self.tc.exchange_tiles:
            if other.key == tile.key or other.ring or other.frame != tile.frame:
                continue
            if other.offset < end and start < other.offset + other.bytes:
                self.written.discard(other.key)
                self.root_written.discard(other.key)

    # -- commits --------------------------------------------------------------

    def wait_latest(self) -> None:
        """Every thread waits for the latest MMA commit (immediate when it
        was waited already or none was issued)."""
        if self.waited:
            return
        self.emit(f"{_RT}.mbar_wait(md_cb, (md_cn + 1) & 1)")
        self.emit(f"{_PRIMS}.tcgen05_fence({_PRIMS}.Tcgen05Fence.AFTER_THREAD_SYNC)")
        self.waited = True
        # The batches committed since the last wait are done: their root
        # dots no longer read the root group's tiles.
        if not self.root_group_issued:
            for dot in self.pending_batch_dots:
                if dot.loop < 0:
                    self.root_readers_left.discard(dot.node)
            self.maybe_issue_root_group()
        self.pending_batch_dots = []

    def commit_args(self) -> str:
        """The group of a commit (and, under the pair split, its multicast
        to the same barrier of both CTAs: the leader's batch read both
        CTAs' slots and wrote both CTAs' tensor memory)."""
        if self.pair:
            return f"multicast_mask=3, group={self.cta_group}"
        return f"group={self.cta_group}"

    def emit_commit(self) -> None:
        with self.nest(f"if {_PRIMS}.elect_sync():"):
            if not self.streaming_fast:
                # (A plain streamed K loop commits to ``md_cb`` once, at
                # its exit: nothing inside it waits on ``md_cb``, and one
                # commit per batch on the MMA warp's path cost ~25 ns per
                # iteration.)
                self.emit(f"{_PRIMS}.tcgen05_commit(md_cb, {self.commit_args()})")
            if self.streaming is not None:
                # The slot this batch read is free once the batch is done.
                loop = self.streaming
                self.emit(
                    f"{_PRIMS}.tcgen05_commit(md_empty{loop} + md_st{loop}, "
                    f"{self.commit_args()})"
                )

    # -- TMA ------------------------------------------------------------------

    def region_tma_coords(
        self,
        spec: TmaSpec,
        values: Mapping[int, str],
        slab: int,
        group: int = 0,
        guards: dict[str, str] | None = None,
    ) -> list[str]:
        """The coordinates of one box of ``spec``.  ``guards`` collects the
        predicates of the table reads (DSL Boolean -> the register bound to
        it at this point of the render), so the boxes of one issue share
        them: a predicate loads its limit, and a page id read behind a
        predicate of its own waits out two loads in a row."""
        access = spec.access
        coords = []
        row_map = access.row_map
        mapped = dict(spec.box_parts)
        leading = {position: (part, div) for position, part, div in spec.group_parts}
        for position, dim in enumerate(spec.dims):
            subscript = access.subscripts[dim]
            if position in mapped or position in leading:
                # A folded dim of a row-mapped access: the part's first
                # index (a box part), or the index of this box's group
                # along it -- read from the part's table where it has one.
                assert row_map is not None
                exists = None
                if position in mapped:
                    part, digit = row_map.parts[mapped[position]], 0
                else:
                    index, divisor = leading[position]
                    part = row_map.parts[index]
                    digit = (group // divisor) % part.extent
                    if part.table is not None and row_map.limits:
                        # The group's first row (the rows below a limit are
                        # a prefix of the tile): a page past the sequence's
                        # last reads no id.
                        exists = self.row_limits_guard(
                            access, str(group * spec.group_rows), dict(values)
                        )
                pred = None
                if part.table is not None:
                    keeps = exists
                    if self.issuing_next:
                        # The next tile's predicate: rendered in the
                        # coordinate, which ``next_tile`` rewrites whole (a
                        # register bound here would hold this tile's).
                        guards = None
                    if keeps is not None and guards is not None:
                        pred = guards.get(keeps)
                        if pred is None:
                            pred = self.bind("md_pg", self.pred_int(keeps))
                            guards[keeps] = pred
                    elif keeps is not None:
                        pred = self.pred_int(keeps)
                value = self.row_part_index(part, digit, dict(values), pred)
                if pred is not None and not pass_limits(access):
                    # No pass clears this tile (its limits are box limits):
                    # the box of a group none of whose rows exists sits at
                    # coordinate -1, off the tensor, and lands as zeros.
                    # (Under a pass the group fetches index 0 and the pass
                    # clears it: the faster of the two where groups are
                    # dropped often, the last tile of a boundary loop.)
                    value = f"{value} - (cutlass.Int32(1) - ({pred}))"
            elif subscript.kind == "scalar":
                value = self.scalar(subscript, dict(values))
            else:
                axis = subscript.axis
                assert axis is not None
                if subscript.window is not None:
                    # The window's rows: the box lands at the runtime row
                    # offset (rows past the tensor's end zero-fill; rows at
                    # and past the limit are masked where the tile is read:
                    # ``_Evaluator.tile_leaf``).
                    value = self.scalar_vars[subscript.window.offset.node]
                elif axis.kind == AXIS_RDIM and not self.is_split_axis(axis):
                    value = "0"
                elif axis.kind == AXIS_LOOP:
                    offset = self.axis_offset(axis, values[axis.loop])
                    value = f"({offset}) * {self.plan.size(axis)}"
                else:
                    value = self.axis_base(axis)
                if subscript.offset is not None:
                    value = f"{value} + {self.uniform(subscript.offset, {})}"
            if position == spec.slab_dim and spec.half_elems:
                # The pair split's B tile: the second CTA's half.
                value = f"{value} + md_half * {spec.half_elems}"
            if position == spec.slab_dim and slab:
                value = f"{value} + {slab * spec.slab_elems}"
            if self.issuing_next:
                # The next tile's coordinates (``next_tile_coords``).
                value = self.next_tile(value)
            coords.append(f"cutlass.Int32({value})")
        return coords

    def pass_limits(self, load: Access) -> tuple[RowLimit, ...]:
        return pass_limits(load)

    def emit_tma_group(
        self,
        tiles: Sequence[Tcgen05Tile | AuxTile],
        values: Mapping[int, str],
        barrier: str,
        tx_bytes: int,
        base: str,
        *,
        paired: bool = False,
    ) -> None:
        """One elected thread: expect ``tx_bytes`` on ``barrier`` and issue
        every box of ``tiles`` at ``base`` + the tile offsets.  ``paired``
        (the pair split's ring): the boxes of both CTAs complete on the
        leader's barrier (``cta_group::2`` loads; ``cta2_mbar`` names the
        leader's copy), which the leader alone arms with both CTAs' bytes --
        a peer's box may complete ahead of the leader's arrival: the phase
        ends with that arrival and no pending bytes."""
        if paired:
            with self.nest("if md_half == 0:"):
                self.emit(
                    f"{_PRIMS}.mbarrier_arrive_expect_tx({barrier}, {2 * tx_bytes})"
                )
        else:
            self.emit(f"{_PRIMS}.mbarrier_arrive_expect_tx({barrier}, {tx_bytes})")
        self.emit_tma_boxes(tiles, values, barrier, base, paired=paired)

    def emit_tma_boxes(
        self,
        tiles: Sequence[Tcgen05Tile | AuxTile],
        values: Mapping[int, str],
        barrier: str,
        base: str,
        *,
        paired: bool = False,
    ) -> None:
        """The issuing thread: every box of ``tiles`` at ``base`` + the tile
        offsets, on ``barrier`` (which expects their bytes already)."""
        for box in self.tma_boxes(
            tiles, values, barrier, base, hoist=True, paired=paired
        ):
            self.emit(box)

    def tma_boxes(
        self,
        tiles: Sequence[Tcgen05Tile | AuxTile],
        values: Mapping[int, str],
        barrier: str,
        base: str,
        hoist: bool = False,
        *,
        paired: bool = False,
    ) -> list[str]:
        """The TMA load of every box of ``tiles`` at ``base`` + the tile
        offsets, on ``barrier``.  With ``hoist`` the predicates of the
        boxes' table reads are bound here, ahead of the boxes the caller
        emits next (in its issuing block).  ``paired``: the pair split's
        cluster-global form on the leader's copy of ``barrier``
        (``emit_tma_group``)."""
        boxes = []
        guards: dict[str, str] | None = {} if hoist else None
        for tile in tiles:
            spec = tile.tma or tile.raw_tma
            if spec is None:
                continue
            group_bytes = spec.slab_bytes // spec.groups
            for slab in range(spec.slabs):
                for group in range(spec.groups):
                    at = spec.offset + slab * spec.slab_bytes + group * group_bytes
                    dst = f"md_smem + ({base} + {at})"
                    coords = ", ".join(
                        self.region_tma_coords(spec, values, slab, group, guards)
                    )
                    if paired:
                        # (``region_pair`` admits no row-mapped operand.)
                        assert spec.groups == 1
                        boxes.append(
                            f"{_PRIMS}.cp_async_bulk_tensor_shared_cluster_global({dst}, "
                            f"{spec.param}.get_ptr(), [{coords}], "
                            f"{_RT}.cta2_mbar({barrier}), [], group={self.cta_group})"
                        )
                        continue
                    boxes.append(
                        f"{_PRIMS}.cp_async_bulk_tensor_shared_cta_global({dst}, "
                        f"{spec.param}.get_ptr(), [{coords}], {barrier})"
                    )
        return boxes

    def emit_ring_issue(self, loop: int, values: Mapping[int, str], count: str) -> None:
        """The ring tiles of iteration ``count`` (the running count) of loop
        ``loop`` into slot ``count % stages``."""
        tc = self.tc
        stage = f"({count}) % {tc.stages}"
        self.emit_tma_group(
            [*tc.ring_tiles.get(loop, ()), *tc.aux_tiles.get(loop, ())],
            values,
            f"md_full{loop} + ({stage})",
            tc.ring_tx[loop],
            f"{tc.ring_offsets[loop]} + ({stage}) * {tc.ring_bytes[loop]}",
            paired=self.pair,
        )

    def emit_staged_issue(self, region: int) -> None:
        tiles = self.tc.staged_tiles.get(region, ())
        if not any(tile.tma or tile.raw_tma for tile in tiles):
            return
        with self.nest(self.lead()), self.nest(f"if {_PRIMS}.elect_sync():"):
            self.emit_tma_group(
                tiles, self.values, self.sf_name(region), self.tc.staged_tx[region], "0"
            )

    def staged_phase(self, region: int) -> str:
        if region < 0:
            # The root group lands once per tile: a persistent CTA's tiles
            # alternate its barrier's parity.
            return "(md_tn & 1)" if self.persistent else "0"
        return f"({self.counter(region)}) & 1"

    # -- settling staged tiles --------------------------------------------------

    def settle_tiles(self, consumers: Sequence[Dot], region: int) -> None:
        """Before ``consumers`` run in region ``region``: the staged tiles
        they read (of ``region`` and the regions enclosing it, issued
        already) that are not yet settled in this execution of their frame
        -- wait for their TMA, run their passes, publish them (fence + CTA
        barrier)."""
        self.settle_keys(
            {
                tile_key(self.program, operand)
                for dot in consumers
                for operand in (dot.a, dot.b)
                if operand.load is not None
            },
            region,
        )

    def settle_keys(self, keys: set[tuple[object, ...]], region: int) -> None:
        """``settle_tiles`` by the tiles' sharing keys."""
        tc = self.tc
        active = {-1, *self.enclosing(region)}
        by_region: dict[int, list[Tcgen05Tile]] = {}
        for frame, tiles in tc.staged_tiles.items():
            if frame not in active:
                continue
            for tile in tiles:
                if tile.key in keys and tile.key not in self.settled:
                    by_region.setdefault(frame, []).append(tile)
        if not by_region:
            return
        passes = False
        for frame, tiles in by_region.items():
            wait = (
                f"{_RT}.mbar_wait({self.sf_name(frame)}, {self.staged_phase(frame)})"
                if tc.staged_tx.get(frame)
                else None
            )
            if self.has_passes(tiles):
                waited = self.emit_passes(
                    tiles, "0", wait, "md_tidx", self.plan.threads
                )
                if wait is not None and not waited:
                    # No pass rewrites what the frame's TMA delivered, so
                    # the passes did not wait for it: a tile it delivers
                    # directly (beside a tile the threads write themselves)
                    # is still in flight. Every thread waits for it here,
                    # behind the passes, which the TMA overlaps, and ahead
                    # of the barrier that publishes the tiles as settled.
                    self.emit(wait)
                passes = True
            elif wait is not None:
                self.emit(wait)
            for tile in tiles:
                self.settled.add(tile.key)
        if passes:
            self.emit(self.sync)

    # -- blocks ---------------------------------------------------------------

    def region_blocks(self, steps: Sequence[Step]) -> list[Block]:
        """The segment's blocks (``region_block_steps``) with every
        tile-only derived value without a tensor-memory slot recomputed in
        each block that reads it (the registers do not cross the block); a
        value over fragments read in another block holds a slot
        (``derived_crosses``), so it is never recomputed."""
        program = self.program
        blocks: list[Block] = []
        register_only: dict[int, Derived] = {}
        # (The derived steps a pass-routed operand absorbs are not work.)
        steps = [
            step
            for step in steps
            if not (isinstance(step, Derived) and step.node in self.absorbed)
        ]
        for work, dots in region_block_steps(program, steps):
            placed: list[Step] = []
            for step in work:
                if isinstance(step, Derived):
                    reads = {program.frag_slots[frag] for frag in step.frags}
                elif isinstance(step, (Store, Reduce)) and step.frag is not None:
                    reads = {program.frag_slots[step.frag]}
                else:
                    reads = set()
                for slot in sorted(reads):
                    source = register_only.get(slot)
                    if source is not None and source not in placed:
                        assert not source.frags, source.node.name
                        placed.append(source)
                placed.append(step)
                if isinstance(step, Derived) and step.slot not in self.tc.tmem_slots:
                    register_only[step.slot] = step
            blocks.append((placed, dots))
        return blocks

    def derived_needs_tmem(self, step: Derived) -> bool:
        """A derived value goes to its slot when a dot reads it (as an
        accumulator or an operand), a loop carries it (output or seed), or
        a step outside its block reads it (the registers do not cross the
        block)."""
        program = self.program
        node = step.node
        if step.slot not in self.tc.tmem_slots:
            return False
        for loop in program.loops:
            if any(
                program.resolve(carry.output) is node or carry.init_frag is node
                for carry in loop.carries
            ):
                return True
        home: list[Step] | None = None
        batch: Sequence[Dot] = ()
        for work, dots in self.current_blocks:
            if step in work:
                home, batch = work, dots
        # A value that takes over the slot of a fragment it reads (the
        # softmax weights' exponent, computed from the scores in place)
        # leaves tensor memory holding the input: nothing reads those
        # columns again unless a reader below does.
        in_place = any(program.frag_slots[frag] == step.slot for frag in step.frags)
        for dot in program.dots:
            if dot.acc_frag is node:
                return True
            for operand in (dot.a, dot.b):
                if operand.frag is not node:
                    continue
                # Such a value read as an operand of this block's batch
                # through an exchange tile is written there from the
                # block's registers (``emit_blocks``), as the block's
                # stores and reductions read them: a tcgen05.st and its
                # wait per iteration of an attention loop otherwise.
                if not (
                    in_place
                    and dot in batch
                    and (dot.node, operand.role) not in self.tc.tmem_operands
                    and self.tc.tile(dot, operand).route == ROUTE_EXCHANGE
                ):
                    return True
        readers: list[Step] = [
            *(d for d in program.derived if node in d.frags),
            *(s for s in program.stores if s.frag is node),
            *(r for r in program.reduces if r.frag is node),
        ]
        return any(home is None or reader not in home for reader in readers)

    def emit_ld(self, slot: int) -> None:
        assert slot in self.tc.tmem_slots, slot
        super().emit_ld(slot)

    def emit_st_array(self, name: str, slot: int, chunk: int) -> None:
        assert slot in self.tc.tmem_slots, slot
        super().emit_st_array(name, slot, chunk)

    def reads_tmem(self, steps: Sequence[Step]) -> bool:
        for step in steps:
            if isinstance(step, (Derived, Store)) or (
                isinstance(step, Reduce) and step.frag is not None
            ):
                return True
        return False

    def emit_blocks(self, blocks: list[Block], loop: Loop | None) -> None:
        """The blocks of a segment: per block the epilogue-warp work (the
        loop's carry snapshots in the first block, derived values, stores,
        reductions, exchange tiles and accumulator preparation of the
        batch's dots), a barrier and warp 0's batch issue with its commit;
        staged stores drain behind the next barrier."""
        tc, program = self.tc, self.program
        region = loop.index if loop is not None else -1
        parity = self.parity_expr(region)
        self.current_blocks = blocks
        snapshots = (
            [
                store
                for store in program.stores
                if store.loop == region and store.source == "carry_in"
            ]
            if loop is not None
            else []
        )
        for index, (work, dots) in enumerate(blocks):
            exchanges: list[Tcgen05Tile] = []
            for dot in dots:
                for operand in (dot.a, dot.b):
                    if operand.kind != "frag":
                        continue
                    if (dot.node, operand.role) in tc.tmem_operands:
                        continue
                    tile = tc.tile(dot, operand)
                    # (A pass chain's tile is written by its derived pass.)
                    if (
                        tile.route == ROUTE_EXCHANGE
                        and tile.key not in self.written
                        and tile not in exchanges
                    ):
                        exchanges.append(tile)
            preps = [dot for dot in dots if self.prepares(dot)]
            first_snapshots = snapshots if index == 0 else []
            if first_snapshots or self.reads_tmem(work) or exchanges or preps:
                self.wait_latest()
            if any(
                isinstance(step, Store)
                and (
                    (step.loop >= 0 and staging_copies(program, step) == 1)
                    or (step.loop < 0 and self.persistent)
                )
                for step in work
            ) and self.tma_stores([step for step in work if isinstance(step, Store)]):
                # A single-buffered loop store: the TMA store of the previous
                # iteration finishes reading the buffer before any thread
                # stages into it again.  A persistent launch's root store:
                # the previous tile's.
                self.emit_tma_store_wait(read=True)
                self.emit(self.sync)
            if first_snapshots or work or exchanges or preps:
                with self.block(self.epi_header()):
                    self.slot_regs = {}
                    loaded: set[int] = set(self.resident)
                    for store in first_snapshots:
                        self.emit_store_step(store, loaded, parity)
                    streamed = (
                        loop is None
                        and not first_snapshots
                        and not exchanges
                        and not preps
                        and self.streamed_slots(work) is not None
                    )
                    if streamed:
                        self.emit_streamed_work(work, parity)
                        work = []
                    for step in work:
                        if isinstance(step, Derived):
                            self.emit_derived(step, loaded)
                            self.defined.add(step.node)
                        elif isinstance(step, Store):
                            self.emit_store_step(step, loaded, parity)
                        elif isinstance(step, Reduce):
                            self.emit_reduce(step, loaded)
                        elif isinstance(step, VecOp):
                            self.emit_vec_op(step)
                        elif isinstance(step, VecStore):
                            self.emit_vec_store(step)
                        else:
                            raise AssertionError(step)
                    for tile in exchanges:
                        source = cast("int", tile.source_slot)
                        if source not in loaded:
                            self.emit_ld(source)
                            loaded.add(source)
                        self.emit_exchange(tile)
                        self.forget_overlaid(tile)
                        self.written.add(tile.key)
                        if loop is None:
                            self.root_written.add(tile.key)
                    for dot in preps:
                        self.emit_rescale(
                            dot, loaded, prefix=self.df.new_var("md_rs") + "_"
                        )
                    self.slot_regs = {}
                if exchanges or self.tma_stores([d[0] for d in self.drains]):
                    # Exchange tiles and TMA-drained staging to the async
                    # proxy (the writers only).
                    self.emit('cute.arch.fence_proxy(kind="async.shared", space="cta")')
                self.emit(
                    f"{_PRIMS}.tcgen05_fence({_PRIMS}.Tcgen05Fence.BEFORE_THREAD_SYNC)"
                )
            if not dots:
                continue
            # One commit in flight: a batch without epilogue work ahead of
            # it still waits for the previous one (the barrier's parity
            # tells one phase apart).  A streamed loop's batch waits for
            # nothing: its slot's ``md_empty`` was waited ahead of the
            # passes and the loop exit resolves ``md_cb``.
            if self.streaming is None:
                self.wait_latest()
            if not (
                self.streaming_fast
                and not (first_snapshots or work or exchanges or preps)
                and not self.drains
            ):
                self.emit(self.sync)
            if loop is None and not self.root_group_issued:
                # The barrier passed: this block's root derived values read
                # the root group's tiles no more.
                for step in work:
                    if isinstance(step, Derived):
                        self.root_readers_left.discard(step.node)
                self.maybe_issue_root_group()
            # (The pair split's batches are the leader's, over both CTAs.)
            with self.nest(self.batch_lead()):
                self.emit(
                    f"{_PRIMS}.tcgen05_fence({_PRIMS}.Tcgen05Fence.AFTER_THREAD_SYNC)"
                )
                ring = {
                    dot.loop
                    for dot in dots
                    for operand in (dot.a, dot.b)
                    if (dot.node, operand.role) not in tc.tmem_operands
                    and tc.tile(dot, operand).ring
                }
                for ring_loop in sorted(ring):
                    if ring_loop not in self.ring_waited and tc.ring_tx.get(ring_loop):
                        self.emit(
                            f"{_RT}.mbar_wait(md_full{ring_loop} + md_st{ring_loop}, md_rd{ring_loop})"
                        )
                        self.ring_waited.add(ring_loop)
                for dot in dots:
                    self.emit_dot_mmas(
                        dot, self.stage_expr(dot.loop), accumulate=dot.acc is not None
                    )
                    self.defined.add(dot.node)
                if self.ahead_tail is not None and index == len(blocks) - 1:
                    # The loop's leading dot of the next iteration, under
                    # this batch's commit (``emit_ahead_iteration``): its
                    # tiles sit in this iteration's slot, and every thread
                    # is done with the columns it overwrites.
                    lead, more = self.ahead_tail
                    if lead.loop not in self.ring_waited and tc.ring_tx.get(lead.loop):
                        # (No dot of this batch read a ring tile: nothing
                        # waited for the slot the leading dot reads.)
                        self.emit(
                            f"{_RT}.mbar_wait(md_full{lead.loop} + md_st{lead.loop}, md_rd{lead.loop})"
                        )
                        self.ring_waited.add(lead.loop)
                    with self.nest(f"if {more}:"):
                        self.emit_dot_mmas(
                            lead, self.stage_expr(lead.loop), accumulate=False
                        )
                if not self.streaming_fast:
                    # A plain streamed K loop stages no store (its drains
                    # are empty by construction): the group wait would
                    # only put a divergent instruction on the MMA warp's
                    # path every iteration.
                    self.emit_tma_store_wait(read=True, loop_stores=True)
                self.emit_commit()
            if not self.streaming_fast:
                self.emit("md_cn = md_cn + 1")
            self.waited = False
            self.pending_batch_dots.extend(dots)
            self.flush_drains()
        self.current_blocks = []

    # -- the streamed epilogue --------------------------------------------------

    def streamed_slots(self, work: Sequence[Step]) -> list[int] | None:
        """The fragment slots a root epilogue block reads chunk by chunk
        (``emit_streamed_work``; ``cute_mma_dag_epilogue = "streamed"``),
        or None where the block keeps its whole-row form.

        A thread's row of a wide fragment (more than one 64-column
        ``tcgen05.ld`` chunk) held in registers across the whole epilogue
        spills: matmul_layernorm's 256-column rows at one CTA per SM cost
        ~4.7 us over a plain-store twin at 2048^3, and a deeper ring (less
        L1 behind the spills) made the epilogue slower still.  The streamed
        form re-reads the row from tensor memory a chunk at a time per
        phase (row reductions end a phase), so at most one chunk is live.
        It covers blocks of row reductions, vector steps and staged stores
        over whole-row tensor-memory fragments of one geometry; derived
        values, half rows / half columns and loop blocks keep the register
        form."""
        if self.plan.epilogue != MMA_DAG_EPILOGUE_STREAMED:
            return None
        program = self.program
        slots: list[int] = []
        for step in work:
            if isinstance(step, Reduce):
                if step.vec is not None or step.frag is None or step.orient != "rows":
                    return None
                slot = program.frag_slots[step.frag]
            elif isinstance(step, Store):
                if step not in self.tc.staged_stores or step.loop >= 0:
                    return None
                slot = program.frag_slots[step.frag]
            elif isinstance(step, (VecOp, VecStore)):
                continue
            else:
                return None
            if slot not in self.tc.tmem_slots or slot in self.resident:
                return None
            if self.half_rows(slot) or self.half_cols(slot):
                return None
            if slot not in slots:
                slots.append(slot)
        if not slots or any(self.ld_chunks(slot) < 2 for slot in slots):
            return None
        if len({(self.slot(s).rows, self.slot(s).cols) for s in slots}) != 1:
            return None
        return slots

    def emit_streamed_work(self, work: Sequence[Step], parity: str) -> None:
        """The block's steps in program order, the column work in phases: a
        row reduction closes the phase holding the stores ahead of it (the
        vector steps between phases run as they come)."""
        fused = self.fused_variance
        pending: list[Store] = []
        for step in work:
            if isinstance(step, Store):
                pending.append(step)
                continue
            if isinstance(step, Reduce) and not (
                fused is not None and step is fused[1]
            ):
                self.emit_streamed_phase(pending, step, parity)
                pending = []
                continue
            self.emit_streamed_phase(pending, None, parity)
            pending = []
            if isinstance(step, Reduce):
                # The variance: its second moments went with the sum's round.
                self.emit(f"{self.vreg(step.slot)} = {self.fused_m2}")
            elif isinstance(step, VecOp):
                self.emit_vec_op(step)
            elif isinstance(step, VecStore):
                self.emit_vec_store(step)
            else:
                raise AssertionError(step)
        self.emit_streamed_phase(pending, None, parity)

    def emit_streamed_phase(
        self, stores: Sequence[Store], reduce: Reduce | None, parity: str
    ) -> None:
        """One phase over the fragment row, a 64-column chunk at a time:
        the chunk's columns of every source slot are read from tensor
        memory, the chunk's side-vector packets are issued up front, the
        stores stage the chunk's packets, and the reduction combines the chunk
        (a pairwise tree) into the running total -- for the fused mean /
        variance pair each chunk's sum and second moment about its own
        mean, combined chunk by chunk with Chan's update, so the tile's
        pair goes to the split's round as before.  After the last chunk
        the reduction finishes (the split's exchange where the axis is
        split) and the stores' staging tiles join the drains."""
        if not stores and reduce is None:
            return
        program = self.program
        slots: list[int] = []
        for step in (*stores, *((reduce,) if reduce is not None else ())):
            slot = program.frag_slots[cast("Node", step.frag)]
            if slot not in slots:
                slots.append(slot)
        anchor = slots[0]
        chunks = self.ld_chunks(anchor)
        fused = self.fused_variance
        stats = fused is not None and reduce is fused[0]
        reduce_slot = program.frag_slots[cast("Node", reduce.frag)] if reduce else -1
        split = reduce is not None and self.is_split_axis(program.slots[reduce_slot][1])
        # Uniform scalars of the values once, outside the chunk scopes.
        for store in stores:
            self.hoist_scalars(store.value)
        if reduce is not None:
            self.hoist_scalars(reduce.value)
        total: str | None = None
        moments: tuple[str, str, int] | None = None
        for chunk in range(chunks):
            lo = chunk * TCGEN05_LD_COLS
            hi = lo + self.chunk_cols(anchor, chunk)
            # The chunk's values live in this scope alone: the next chunk
            # (and the next phase) re-reads tensor memory.
            self.evaluator.push()
            for slot in slots:
                self.emit_ld_chunk(slot, chunk)
            for store in stores:
                self.prefetch_side_packets(
                    store.value, program.frag_slots[store.frag], lo, hi
                )
            for store in stores:
                self.emit_stage_in(store, parity, evaluate=True, window=(lo, hi))
            if reduce is not None:
                # The chunk's elements register by register over the
                # reduced slot: a vector the value reads beside the fragment
                # (``centered = acc - mean``) resolves at each element's row
                # / column (``frag_vec``), as in the whole-row reduction.
                self.evaluator.enter_frag(reduce_slot)
                values = []
                for c in range(lo, hi):
                    self.evaluator.reg = (c // TCGEN05_LD_COLS, c % TCGEN05_LD_COLS)  # type: ignore[assignment]
                    coords = self.element_coords(reduce.value, reduce_slot, c)
                    values.append(self.evaluator.evaluate(reduce.value, coords))
                self.evaluator.leave_frag()
                part = self.emit_tree_reduce(values, reduce.kind)
                if stats:
                    m2 = self.emit_second_moment(part, values, hi - lo)
                    if moments is None:
                        moments = (part, m2, hi - lo)
                    else:
                        moments = self.emit_chan_update(*moments, part, m2, hi - lo)
                else:
                    total = (
                        part
                        if total is None
                        else self.bind(
                            "md_s", _reduce_combine(reduce.kind, total, part)
                        )
                    )
            self.evaluator.pop()
        for slot in slots:
            self.slot_regs.pop(slot, None)
        for store in stores:
            self.drains.append((store, parity, dict(self.values)))
        if reduce is None:
            return
        self.fixup_step = reduce
        if stats:
            assert moments is not None and fused is not None
            total = self.emit_moment_exchange(
                moments[0], moments[1], reduce_slot, fused[2] // self.exchange_halves
            )
        elif split:
            assert total is not None
            (tiles,) = self.emit_split_exchange([total], reduce_slot)
            total = self.emit_ordered_reduce(tiles, reduce.kind)
        self.emit(f"{self.vreg(reduce.slot)} = {total}")

    def side_vector_loads(self, value: Node) -> list[Node]:
        """The one-dim loads under ``value`` (side vectors along the
        fragment's columns), each once, in a deterministic order."""
        from ...language import memory_ops

        found: list[Node] = []
        seen: set[Node] = set()
        stack = [value]
        program = self.program
        while stack:
            node = stack.pop()
            if node in seen:
                continue
            seen.add(node)
            if node in program.frag_slots or node in program.vec_leaves:
                continue
            if node.op == "call_function" and node.target is memory_ops.load:
                access = self.accesses.get(node)
                if access is not None and len(access.tile_dims) == 1:
                    found.append(node)
                continue
            stack.extend(reversed(node.all_input_nodes))
        return found

    def prefetch_side_packets(self, value: Node, slot: int, lo: int, hi: int) -> None:
        """Issue the 16-byte packets of ``value``'s side vectors over the
        local columns ``[lo, hi)`` ahead of the chunk's math (the lazy
        per-element loads otherwise expose one latency per packet)."""
        for node in self.side_vector_loads(value):
            access = self.accesses[node]
            per_packet = 16 // access.dtype.itemsize
            position = access.tile_positions[0]
            for col in range(lo, hi, per_packet):
                coords = ["0"] * len(access.dims)
                coords[position] = self.col_expr(slot, col)
                self.evaluator.evaluate(node, tuple(coords))

    def emit_side_stage(self) -> bool:
        """Every CTA thread widens its columns of the staged side vectors
        (``Tcgen05Plan.side_stage``) into their shared buffers -- thread
        ``t`` column ``t``, and ``t`` plus the thread count where the tile
        is wider -- and a CTA barrier publishes them: the loads behind it
        read them (``_PassEvaluator._packet_load``).  Emitted once, at the
        first top-level loop behind its ring prologue (the tiles' latency
        hides the vectors' global loads; a persistent launch stages every
        tile's columns there), or ahead of a root block without loops; a
        read ahead of that point keeps its global packets.  Returns whether
        this call emitted the staging and its barrier."""
        tc = self.tc
        if not tc.side_stage or self.side_ready:
            return False
        threads = self.plan.launch_threads
        for index, (node, cols) in enumerate(tc.side_stage):
            access = self.accesses[node]
            load = (
                "ldg_bf16_as_f32"
                if access.dtype == torch.bfloat16
                else "ldg_f16_as_f32"
            )
            for first in range(0, cols, threads):
                column = f"(md_tidx + {first})" if first else "md_tidx"
                with (
                    self.nest(f"if md_tidx < {cols - first}:")
                    if first + threads > cols
                    else _NoNest()
                ):
                    # (read-only only where no dependent-launch wait stands
                    # ahead of the load: ``_load_args``)
                    args = self._load_args(
                        self.address(access, (column,)), None, self.readonly(access)
                    )
                    self.emit(
                        f"{_RUNTIME}.sts_f32(md_sp{index} + {column} * 4, "
                        f"{_RUNTIME}.{load}({args}))"
                    )
        self.emit(self.sync)
        self.side_ready = True
        return True

    def emit_tma_store_wait(
        self, read: bool, pending: int = 0, *, loop_stores: bool = False
    ) -> None:
        """The store thread waits until at most ``pending`` of its TMA store
        groups are outstanding (``read``: their reads of the staging
        buffers).  Ahead of a commit: the stage-in reusing a buffer two
        iterations after its write waits for a later commit, which this
        wait precedes; ahead of a loop: its prologue TMA may land on a
        staging buffer overlaying the frames; at the top of a dot-less
        loop's iteration (no commit to wait behind): all but the previous
        iteration's group, whose buffer this iteration does not touch.
        ``loop_stores``: the wait orders a loop store's buffer turnover
        (ahead of a commit inside a loop, at a loop's exit) and is emitted
        only when a loop store goes by TMA -- for a program whose TMA
        stores are all root stores it would be dead, yet it blocks the
        MMA-issuing thread once per batch (mqa_logits at [128, 128]: 32
        waits per CTA, 16% of the kernel)."""
        if not self.tc.store_tma or (loop_stores and not self.loop_store_tma):
            return
        with self.nest(f"if md_tidx == {TMA_STORE_THREAD}:"):
            self.emit(
                f"{_PRIMS}.cp_async_bulk_wait_group({pending}{', read=True' if read else ''})"
            )

    def tma_store_pending(self) -> bool:
        """A TMA store group may still be reading a staging buffer at this
        point of the body: a loop store's (any iteration's), a root store's
        issued earlier in the body, or -- in a persistent launch -- the
        previous tile's."""
        return (
            self.loop_store_tma
            or self.tma_issued
            or (self.persistent and bool(self.tc.store_tma))
        )

    def emit_store_step(self, store: Store, loaded: set[int], parity: str) -> None:
        slot = self.program.frag_slots[store.frag]
        if slot not in loaded:
            self.emit_ld(slot)
            loaded.add(slot)
        with self.row_guard(slot):
            if store in self.tc.staged_stores:
                self.emit_stage_in(store, parity, evaluate=True)
                self.drains.append((store, parity, dict(self.values)))
            else:
                self.emit_direct_store(store)

    def staged_columns(self, store: Store, parity: str, slot: int, done: int) -> None:
        """A root store of a wide tile that goes out by TMA: once every
        thread has staged the first half of its columns, a CTA barrier lets
        the store thread issue those slabs' boxes, which then drain under
        the second half's math instead of behind it; the end issues the
        rest (``flush_drains``).  The tile's TMA store is the kernel's last
        phase and runs at the memory's rate (64 KiB per CTA: 1.2 us at
        2048^3 on GB300), with nothing else to do meanwhile.
        matmul_layernorm at 2048^3, fp16, 8 x 256 columns under the split
        epilogue (side vectors staged): the row's values and the store 2.4
        -> 1.9 us.  Whole slabs per thread only (an even count), with every
        launch thread in the epilogue (the barrier is the CTA's) and no
        lane-divergent row guard open."""
        spec = self.tc.store_tma.get(store.access.node)
        if (
            spec is None
            or store.loop >= 0
            or store in self.early_slabs
            or store not in self.tc.staged_stores
            # (A row-mapped store's boxes wait for the tile's end: its
            # limits decide there whether the tile goes out by TMA at all,
            # ``flush_drains``.)
            or store.access.row_map is not None
        ):
            return
        es = store.access.dtype.itemsize
        local = self.local_cols(slot) * es
        geometry = self.slot(slot)
        if (
            local % (2 * ATOM_MAX_BYTES)
            or done * es * 2 != local
            or spec.slab_bytes != geometry.rows * ATOM_MAX_BYTES
            or self.half_rows(slot)
            or self.half_cols(slot)
            or self.row_guards
            or 32 * self.epilogue_warps != self.plan.launch_threads
        ):
            return
        per_thread = local // ATOM_MAX_BYTES
        early = frozenset(
            part * per_thread + index
            for part in range(spec.slabs // per_thread)
            for index in range(per_thread // 2)
        )
        self.emit('cute.arch.fence_proxy(kind="async.shared", space="cta")')
        self.emit(self.sync)
        with self.nest(f"if md_tidx == {TMA_STORE_THREAD}:"):
            self.emit_tma_store_slabs(store, parity, self.values, sorted(early))
            self.emit(f"{_PRIMS}.cp_async_bulk_commit_group()")
        self.early_slabs[store] = early
        self.tma_issued = True

    def emit_tma_store_slabs(
        self,
        store: Store,
        parity: str,
        values: Mapping[int, str],
        slabs: Sequence[int],
    ) -> None:
        """The store thread: the TMA store boxes of ``slabs`` of the
        store's staging tile."""
        spec = self.tc.store_tma[store.access.node]
        base = self.staging_base(store, parity).replace("md_s0 + ", "", 1)
        # (One box a slab and, for a folded store whose dims do not nest in
        # the tensor's order, a group.)
        group_bytes = spec.slab_bytes // spec.groups
        for slab in slabs:
            for group in range(spec.groups):
                coords = ", ".join(self.region_tma_coords(spec, values, slab, group))
                at = slab * spec.slab_bytes + group * group_bytes
                box = f"{base} + {at}" if at else base
                self.emit(
                    f"{_PRIMS}.cp_async_bulk_tensor_global_shared_cta({spec.param}.get_ptr(), "
                    f"md_smem + ({box}), [{coords}])"
                )

    def flush_drains(self) -> None:
        """Drain the staged stores (behind a CTA barrier the caller emitted):
        the store thread issues the TMA stores as one bulk group, every
        thread drains the other tiles' packets."""
        tma = self.tma_stores([store for store, _parity, _values in self.drains])
        # A row-mapped store under row limits (``RowLimit``: the rows of a
        # query tile past the sequence's last token) goes out by TMA only
        # where every row of the tile exists -- one uniform test -- since a
        # box stores whole tiles; the other tiles drain as packets, each
        # under its row's test.
        whole: dict[Node, str] = {}
        for store, _parity, values in self.drains:
            access = store.access
            if store in tma and access.row_map is not None and access.row_map.limits:
                rows = self.slot(self.program.frag_slots[store.frag]).rows
                guard = self.row_limits_guard(
                    access, str((self.row_extent(access) or rows) - 1), dict(values)
                )
                assert guard is not None
                whole[access.node] = self.bind("md_whole", self.warp_flag(guard))
        for store, parity, values in self.drains:
            if store in tma and store.access.node not in whole:
                continue
            partial = whole.get(store.access.node)
            with self.nest(f"if not {partial}:") if partial else _NoNest():
                self.emit_stage_out(
                    store,
                    parity,
                    cast("str", values),
                    "md_tidx",
                    self.plan.threads,
                )
        if tma:
            with self.nest(f"if md_tidx == {TMA_STORE_THREAD}:"):
                for store, parity, values in self.drains:
                    if store not in tma:
                        continue
                    spec = self.tc.store_tma[store.access.node]
                    early = self.early_slabs.get(store, frozenset())
                    full = whole.get(store.access.node)
                    with self.nest(f"if {full}:") if full else _NoNest():
                        self.emit_tma_store_slabs(
                            store,
                            parity,
                            cast("dict[int, str]", values),
                            [slab for slab in range(spec.slabs) if slab not in early],
                        )
                self.emit(f"{_PRIMS}.cp_async_bulk_commit_group()")
            self.tma_issued = True
        self.drains = []

    def emit_segment(self, steps: Sequence[Step], loop: Loop | None) -> None:
        if not steps:
            return
        region = loop.index if loop is not None else -1
        self.settle_tiles([step for step in steps if isinstance(step, Dot)], region)
        self.emit_blocks(self.region_blocks(steps), loop)

    # -- vectors --------------------------------------------------------------

    def vec_family_slot(self, slot: int) -> int | None:
        family = self.program.vec_frag_slots.get(slot, ())
        return family[0] if family else None

    def vec_row(self, slot: int) -> str:
        family = self.vec_family_slot(slot)
        assert family is not None
        return self.row_var(family)

    def vector_coords(self, node: Node, slot: int) -> tuple[str, ...]:
        shape = _shape(node)
        coords = ["0"] * len(shape)
        if self.vec_family_slot(slot) is None:
            return tuple(coords)
        positions = [
            i
            for i, size in enumerate(shape)
            if not (isinstance(size, int) and size == 1)
            and not self._is_lead_dim(node, i)
        ]
        if len(positions) != 1:
            raise _decline(f"{node.name} is not a vector value")
        coords[positions[0]] = self.vec_row(slot)
        return tuple(coords)

    def vec_owner(self, slot: int) -> str | None:  # type: ignore[override]
        """The lane predicate holding each vector element once (None: every
        epilogue thread owns a distinct row)."""
        family = self.vec_family_slot(slot)
        if family is None:
            return "md_tidx == 0"
        owners = []
        if self.split:
            # Both warps of a pair hold the row's element.
            owners.append("md_warp < 4")
        if self.half_rows(family):
            owners.append("md_lane < 16")
        return " and ".join(owners) or None

    def vec_extent_predicate(self, slot: int) -> str | None:
        """Exclude rows of a rectangular family that have no vector element."""
        axis = self.program.vec_slots[slot].axis
        family = self.vec_family_slot(slot)
        if axis is not None and family is not None:
            extent = self.plan.size(axis)
            if extent < self.slot(family).rows:
                return f"{self.vec_row(slot)} < {extent}"
        return None

    def emit_vec_init(self, loop: Loop) -> None:
        for carry in loop.vec_carries:
            if carry.identity:
                continue
            if carry.init_vec is not None:
                source = self.program.vec_leaves[carry.init_vec]
                if source != carry.slot:
                    self.emit(f"{self.vreg(carry.slot)} = {self.vreg(source)}")
                continue
            self.emit(
                f"{self.vreg(carry.slot)} = cutlass.Float32({float_literal(carry.init_fill)})"
            )
            if carry.init_value is None:
                continue
            # A vector from memory: each thread that holds an element loads it.
            self.hoist_scalars(carry.init_value)
            guard = self.vec_extent_predicate(carry.slot)
            with self.block(f"if {guard}:" if guard else None):
                self.evaluator.vec_reg = (0, 0)
                coords = self.vector_coords(carry.init_value, carry.slot)
                value = self.evaluator.evaluate(carry.init_value, coords)
                self.evaluator.vec_reg = None
                self.emit(f"{self.vreg(carry.slot)} = {value}")

    def emit_reduce(self, step: Reduce, loaded: set[int]) -> None:
        """Reductions of a pointwise value over a fragment along its columns (the
        thread's row: its local columns, then the other half) or its rows
        (the warp's rows by shuffles, the epilogue warps through the
        scratch, relaid into the row layout), or of a vector into a scalar."""
        program = self.program
        if self.split and not (
            step.vec is None
            and step.frag is not None
            and step.orient == "rows"
            and self.fixup
            and self.is_split_axis(program.slots[program.frag_slots[step.frag]][1])
        ):
            # (``region_split_reason`` admits row reductions along the split
            # axis alone, ``mma_dag_epilogue_reason`` on the fixup grid: the
            # warp pair's halves of a row meet in its round.)
            raise _decline(
                f"{step.node.name}: a fragment reduction under the split epilogue"
            )
        if step.vec is not None:
            self.emit_scalar_reduce(step)
            return
        fused = self.fused_variance
        if fused is not None and step is fused[1]:
            # The variance: its second moments went with the sum's round.
            self.emit(f"{self.vreg(step.slot)} = {self.fused_m2}")
            return
        assert step.frag is not None
        frag_slot = program.frag_slots[step.frag]
        if frag_slot not in loaded:
            self.emit_ld(frag_slot)
            loaded.add(frag_slot)
        self.hoist_scalars(step.value)
        self.evaluator.enter_frag(frag_slot)
        values = []
        for c in range(self.local_cols(frag_slot)):
            self.evaluator.reg = (c // TCGEN05_LD_COLS, c % TCGEN05_LD_COLS)  # type: ignore[assignment]
            coords = self.element_coords(step.value, frag_slot, c)
            values.append(self.evaluator.evaluate(step.value, coords))
        self.evaluator.leave_frag()
        if step.orient == "rows":
            total = self.emit_tree_reduce(values, step.kind)
            if self.half_cols(frag_slot):
                total = self.bind(
                    "md_s",
                    _reduce_combine(
                        step.kind, total, f"cute.arch.shuffle_sync_bfly({total}, 16)"
                    ),
                )
            if self.is_split_axis(program.slots[frag_slot][1]):
                self.fixup_step = step
                if fused is not None and step is fused[0]:
                    total = self.emit_fused_variance(
                        total, values, frag_slot, fused[2] // self.exchange_halves
                    )
                else:
                    (tiles,) = self.emit_split_exchange([total], frag_slot)
                    total = self.emit_ordered_reduce(tiles, step.kind)
            self.emit(f"{self.vreg(step.slot)} = {total}")
            return
        # Column reductions: the lanes holding the warp's rows meet by shuffles
        # (16 rows per warp of a 64-row fragment, 32 of a 128-row one), the
        # epilogue warps' partials meet in the scratch, read back at the
        # thread's row index.
        geometry = self.slot(frag_slot)
        width = 16 if self.half_rows(frag_slot) else 32
        base = self.scratch_base()
        extent = geometry.cols
        if extent > geometry.rows:
            raise _decline(
                f"{step.node.name} reduces {extent} columns into {geometry.rows} rows"
            )
        partials = [
            self.bind("md_s", f"{_RUNTIME}.lane_group_{step.kind}({value}, {width})")
            for value in values
        ]
        owner = (
            "md_lane % 16 == 0"
            if self.half_rows(frag_slot) and self.half_cols(frag_slot)
            else "md_lane == 0"
        )
        with self.nest(f"if {owner}:"):
            for c, partial in enumerate(partials):
                column = self.col_expr(frag_slot, c)
                self.emit(
                    f"{_RUNTIME}.sts_f32({base} + ((md_warp % 4) * {extent} + {column}) * 4, {partial})"
                )
        self.emit(self.epilogue_sync)
        row = self.vec_row(step.slot)
        total = None
        with (
            self.block(f"if {row} < {extent}:")
            if geometry.rows > extent
            else self.block(None)
        ):
            for warp in range(TCGEN05_EPILOGUE_WARPS):
                value = self.bind(
                    "md_s",
                    f"{_RUNTIME}.lds_f32({base} + ({warp * extent} + {row}) * 4)",
                )
                total = (
                    value
                    if total is None
                    else self.bind("md_s", _reduce_combine(step.kind, total, value))
                )
            assert total is not None
            self.emit(f"{self.vreg(step.slot)} = {total}")
        self.emit(self.epilogue_sync)

    def emit_scalar_reduce(self, step: Reduce) -> None:
        """A vector reduced into a scalar: the distinct rows of each warp by
        shuffles (a width of 16 excludes the duplicate half of a 64-row family), the
        epilogue warps through the scratch."""
        program = self.program
        assert step.vec is not None
        source = program.vec_leaves[step.vec]
        family = self.vec_family_slot(source)
        assert family is not None
        width = 16 if self.half_rows(family) else 32
        guard = self.vec_extent_predicate(source)
        identity = float_literal(
            {"sum": 0.0, "max": float("-inf"), "min": float("inf")}[step.kind]
        )
        value = self.bind("md_s", f"cutlass.Float32({identity})") if guard else None
        with self.block(f"if {guard}:" if guard else None):
            self.evaluator.vec_reg = (0, 0)
            element = self.evaluator.evaluate(
                step.value, self.vector_coords(step.value, source)
            )
            self.evaluator.vec_reg = None
            if value is None:
                value = element
            else:
                self.emit(f"{value} = {element}")
        total = self.bind(
            "md_s", f"{_RUNTIME}.lane_group_{step.kind}({value}, {width})"
        )
        base = self.scratch_base()
        with self.nest("if md_lane == 0:"):
            self.emit(f"{_RUNTIME}.sts_f32({base} + (md_warp % 4) * 4, {total})")
        self.emit(self.epilogue_sync)
        result = None
        for warp in range(TCGEN05_EPILOGUE_WARPS):
            value = self.bind("md_s", f"{_RUNTIME}.lds_f32({base} + {warp * 4})")
            result = (
                value
                if result is None
                else self.bind("md_s", _reduce_combine(step.kind, result, value))
            )
        self.emit(self.epilogue_sync)
        self.emit(f"{self.vreg(step.slot)} = {result}")

    def emit_vec_op(self, step: VecOp) -> None:
        self.hoist_scalars(step.node)
        # A vector is one register per epilogue thread (the thread's row):
        # the vector steps read every vector leaf as that register; a
        # fragment value reading a vector goes through ``frag_vec`` instead.
        guard = self.vec_extent_predicate(step.slot)
        with self.block(f"if {guard}:" if guard else None):
            self.evaluator.vec_reg = (0, 0)
            coords = self.vector_coords(step.node, step.slot)
            value = self.evaluator.define(step.node, coords)
            self.evaluator.vec_reg = None
            self.emit(f"{self.vreg(step.slot)} = {value}")

    def emit_vec_store(self, step: VecStore) -> None:
        slot = self.program.vec_leaves[step.vec]
        access = step.access
        positions = access.tile_positions
        self.hoist_scalars(step.value)
        owner = self.vec_owner(slot)
        live = self.vec_extent_predicate(slot)
        if live:
            owner = f"{owner} and {live}" if owner else live
        element = ["0"] * len(access.dims)
        if positions:
            element[positions[0]] = self.vec_row(slot)
        with self.block(f"if {owner}:" if owner else None):
            self.evaluator.vec_reg = (0, 0)
            coords = self.vector_coords(step.value, slot)
            value = self.evaluator.evaluate(step.value, coords)
            self.evaluator.vec_reg = None
            store = SCALAR_STORES[access.dtype]
            self.emit(
                f"{_RUNTIME}.{store}({self.address(access, tuple(element))}, {value})"
            )

    def frag_vec(self, leaf: Node, coords: Coords) -> str:
        """The register of vector ``leaf`` at the fragment element the
        evaluator is at.  Tensor-memory rows are threads: a vector along the
        fragment's rows whose family has this fragment's row geometry is the
        thread's own register; anything else (a column vector: element
        ``c`` lives in thread-row ``c``; a row vector of another geometry)
        is relaid through the scratch at the element's coordinate, once per
        step."""
        evaluator = self.evaluator
        assert evaluator.reg is not None and evaluator.frag_slot is not None
        program = self.program
        frag_slot = evaluator.frag_slot
        vslot = program.vec_leaves[leaf]
        vec = program.vec_slots[vslot]
        rows, cols = program.slots[frag_slot]
        if vec.axis is None:
            raise _decline(f"vector {leaf.name} has no axis to read beside a fragment")
        # (Over one axis the dim is positional: the matcher recorded the
        # broadcast the vector was read with.)
        along_rows = (
            program.vec_positions[leaf] == 0 if rows is cols else vec.axis is rows
        )
        if along_rows and self.vec_row(vslot) == self.row_var(frag_slot):
            return self.vreg(vslot)
        key = (leaf, frag_slot)
        names = evaluator.frag_vecs.get(key)
        if names is None:
            names = self.relayout_to_frag(leaf, frag_slot, along_rows)
            evaluator.frag_vecs[key] = names
        return names[evaluator.reg]

    def relayout_to_frag(
        self, leaf: Node, frag_slot: int, along_rows: bool
    ) -> dict[tuple[object, ...], str]:
        """Bring vector ``leaf`` (held one element per thread-row of its
        family) to the elements of fragment slot ``frag_slot`` through the
        scratch: the owning threads write their element, every epilogue
        thread reads its row's element (``along_rows``) or its columns'.
        Returns ``(chunk, j)`` -> temporary."""
        if self.row_guards:
            # The relayout's named barriers are CTA-wide; inside a
            # lane-divergent ``if md_rowok:`` block lanes 16-31 would run
            # ahead to the next scratch user.  No admitted shape renders a
            # vector read under the guard (64-row slots with the guard are
            # never offered this mode); fail closed should one appear.
            raise _decline(f"vector {leaf.name} read inside a row guard")
        if self.split:
            # (``region_split_reason`` declines programs with vectors, but
            # for the row vectors of ``region_split_exchange``, which are a
            # thread's own register and never read through the scratch.)
            raise _decline(f"vector {leaf.name} read under the split epilogue")
        program = self.program
        vslot = program.vec_leaves[leaf]
        axis = program.vec_slots[vslot].axis
        assert axis is not None
        extent = self.plan.size(axis)
        base = self.scratch_base()
        prefix = self.df.new_var("md_fv")
        row = self.vec_row(vslot)
        owner = self.vec_owner(vslot)
        guard = (
            f"{row} < {extent}" if owner is None else f"{owner} and {row} < {extent}"
        )
        with self.nest(f"if {guard}:"):
            self.emit(f"{_RUNTIME}.sts_f32({base} + ({row}) * 4, {self.vreg(vslot)})")
        self.emit(self.epilogue_sync)
        names: dict[tuple[object, ...], str] = {}
        row_name = f"{prefix}_r"
        if along_rows:
            index = self.row_var(frag_slot)
            self.emit(f"{row_name} = {_RUNTIME}.lds_f32({base} + ({index}) * 4)")
        for chunk in range(self.ld_chunks(frag_slot)):
            for j in range(self.chunk_cols(frag_slot, chunk)):
                if along_rows:
                    names[(chunk, j)] = row_name
                    continue
                c = chunk * TCGEN05_LD_COLS + j
                name = f"{prefix}_{c}"
                index = self.col_expr(frag_slot, c)
                self.emit(f"{name} = {_RUNTIME}.lds_f32({base} + ({index}) * 4)")
                names[(chunk, j)] = name
        # The scratch is reused by the next vector operation: every lane read.
        self.emit(self.epilogue_sync)
        return names

    # -- loops ----------------------------------------------------------------

    def emit_loop_carry_init(self, loop: Loop) -> bool:
        """Seed the loop's TMEM carries: zeros, this thread's row of the init
        tile, an earlier loop's accumulator (in place, or copied), or a
        pointwise value over one (``A = where(strict_lower, -beta * kk, 0)``,
        evaluated per element of the loaded row).  Returns whether some seed
        was stored to tensor memory (a register carry's seed is the
        thread's own)."""
        program = self.program
        carries = [
            carry
            for carry in loop.carries
            if not (
                carry.init_frag is not None
                and carry.init_value is None
                and program.frag_slots[program.resolve(carry.init_frag)] == carry.slot
            )
        ]
        if not carries:
            return False
        stored = any(carry.slot not in self.resident for carry in carries)
        if stored or any(carry.init_frag is not None for carry in carries):
            self.wait_latest()
        with self.block(self.epi_header()):
            self.slot_regs = {}
            loaded: set[int] = set(self.resident)
            # Every seed is read before any carry is written: a seed may
            # share its columns with the carries it seeds (``tmem_conflicts``
            # counts the read at the loop's entry, nothing more).
            for carry in carries:
                if carry.init_frag is not None:
                    source = program.frag_slots[program.resolve(carry.init_frag)]
                    if source not in loaded:
                        self.emit_ld(source)
                        loaded.add(source)
            for carry in carries:
                slot = carry.slot
                init = carry.init
                if carry.init_frag is not None:
                    source = program.frag_slots[program.resolve(carry.init_frag)]
                    if carry.init_value is None:
                        for chunk in range(self.ld_chunks(slot)):
                            self.emit_carry_registers(
                                self.row_array(source, chunk), slot, chunk
                            )
                        continue
                    self.hoist_scalars(carry.init_value)
                    self.evaluator.enter_frag(source)
                    for chunk in range(self.ld_chunks(slot)):
                        cols = self.chunk_cols(slot, chunk)
                        name = self.bind(
                            "md_seed",
                            f"cutlass.Array(cutlass.Float32, {cols}, alignment=16)",
                        )
                        for j in range(cols):
                            c = chunk * TCGEN05_LD_COLS + j
                            self.evaluator.reg = (chunk, j)  # type: ignore[assignment]
                            coords = self.element_coords(carry.init_value, source, c)
                            value = self.evaluator.evaluate(carry.init_value, coords)
                            self.emit(f"{name}[{j}] = cutlass.Float32({value})")
                        self.evaluator.reg = None
                        self.emit_carry_registers(name, slot, chunk)
                    self.evaluator.leave_frag()
                    continue
                positions: list[int] = []
                paired = False
                if init is not None:
                    positions = list(init.tile_positions)
                    paired = self.pairs_aligned(init, 1)
                if carry.init_value is not None:
                    # A pointwise value over the loaded tile (``A = -(beta *
                    # Akk[b])``): evaluated per element over the loaded pair.
                    self.hoist_scalars(carry.init_value)
                    self.evaluator.enter_frag(slot)
                for chunk in range(self.ld_chunks(slot)):
                    cols = self.chunk_cols(slot, chunk)
                    name = self.bind(
                        "md_seed",
                        f"cutlass.Array(cutlass.Float32, {cols}, alignment=16)",
                    )
                    if init is None:
                        for j in range(cols):
                            self.emit(f"{name}[{j}] = cutlass.Float32(0.0)")
                    else:
                        with self.row_guard(slot):
                            for j in range(0, cols, 2):
                                col = chunk * TCGEN05_LD_COLS + j
                                coords = ["0"] * len(init.dims)
                                coords[positions[0]] = self.row_var(slot)
                                coords[positions[1]] = self.col_expr(slot, col)
                                address = self.address(init, tuple(coords))
                                lo, hi = self.pair_load(
                                    address,
                                    init.dtype,
                                    paired,
                                    readonly=self.readonly(init),
                                    hi_address=self.pair_hi_address(
                                        init, tuple(coords)
                                    ),
                                )
                                if carry.init_value is None:
                                    self.emit(f"{name}[{j}] = cutlass.Float32({lo})")
                                    self.emit(
                                        f"{name}[{j + 1}] = cutlass.Float32({hi})"
                                    )
                                    continue
                                self.set_tile_leaf(init, 0, lo)
                                self.set_tile_leaf(init, 1, hi)
                                for bit in range(2):
                                    self.evaluator.reg = (chunk, j + bit)  # type: ignore[assignment]
                                    self.evaluator.element = bit
                                    coords = self.element_coords(
                                        carry.init_value, slot, col + bit
                                    )
                                    value = self.evaluator.evaluate(
                                        carry.init_value, coords
                                    )
                                    self.emit(
                                        f"{name}[{j + bit}] = cutlass.Float32({value})"
                                    )
                                self.evaluator.reg = None
                                self.evaluator.element = None
                    self.emit_carry_registers(name, slot, chunk)
                if carry.init_value is not None:
                    self.evaluator.leave_frag()
            if stored:
                self.emit(f"{_PRIMS}.tcgen05_wait(kind={_PRIMS}.Tcgen05Wait.STORE)")
            self.slot_regs = {}
        self.emit(f"{_PRIMS}.tcgen05_fence({_PRIMS}.Tcgen05Fence.BEFORE_THREAD_SYNC)")
        return stored

    def emit_carry_alias(self, source: int, target: int) -> None:
        """The point where an elided carry copy would have run: from here
        the output slot's columns hold the carry (nothing is emitted; the
        hardware-order checker of the tests marks it)."""

    def emit_carry_copies(self, loop: Loop) -> None:
        """Carry outputs computed in another slot (``Apow = dot(Apow, Apow)``
        lands in a fresh slot) move into the carry's slot for the next
        iteration -- unless the layout gave the output the carry's columns
        (``region_tmem_layout``), where the value already sits."""
        vector_copies = [
            (carry.slot, self.program.vec_leaves[self.program.resolve(carry.output)])
            for carry in loop.vec_carries
            if not carry.identity
            and self.program.vec_leaves[self.program.resolve(carry.output)]
            != carry.slot
        ]
        if vector_copies:
            with self.block(self.epi_header()):
                values = [
                    self.bind("md_vnext", self.vreg(source))
                    for _target, source in vector_copies
                ]
                for (target, _source), value in zip(vector_copies, values, strict=True):
                    self.emit(f"{self.vreg(target)} = {value}")
        copies = []
        for other, carry, source in copied_carries(self.program):
            if other.index != loop.index:
                continue
            target = carry.slot
            if self.slot(source).column == self.slot(target).column:
                assert (self.slot(source).rows, self.slot(source).cols) == (
                    self.slot(target).rows,
                    self.slot(target).cols,
                )
                self.emit_carry_alias(source, target)
                continue
            copies.append((source, target))
        if not copies:
            return
        self.wait_latest()
        with self.block(self.epi_header()):
            self.slot_regs = {}
            loaded: set[int] = set(self.resident)
            for source, target in copies:
                assert source not in self.resident and target not in self.resident
                if source not in loaded:
                    self.emit_ld(source)
                    loaded.add(source)
            # Load every source before writing a destination: nested-loop
            # results can exchange carry slots at their parent's boundary.
            for source, target in copies:
                for chunk in range(self.ld_chunks(target)):
                    self.emit_st_array(f"{self.vec}{source}_{chunk}", target, chunk)
            self.emit(f"{_PRIMS}.tcgen05_wait(kind={_PRIMS}.Tcgen05Wait.STORE)")
        self.emit(f"{_PRIMS}.tcgen05_fence({_PRIMS}.Tcgen05Fence.BEFORE_THREAD_SYNC)")

    def loop_consumers(self, loop: Loop) -> list[Dot]:
        return [
            dot
            for dot in self.program.dots
            if dot.loop >= 0 and loop.index in self.enclosing(dot.loop)
        ]

    def pending_root_raw(self) -> list[Tcgen05Tile]:
        """The root raw tiles whose conversion has not run yet.  The layout
        overlays them on the loop frames (``region_items``: segment 0, dead
        once the loops run), so every one of them converts before the first
        top-level loop writes its frame, whoever reads the converted tile
        (a root dot behind the loop included).  A raw tile landing on its
        own tile's bytes (``raw_overlays_tile``) overlays nothing and
        converts at its first consumer."""
        return [
            tile
            for tile in self.tc.staged_tiles.get(-1, ())
            if tile.raw_tma is not None
            and tile.raw_offset != tile.offset
            and tile.key not in self.settled
        ]

    def ring_under_raw(self, loop: Loop, tiles: Sequence[Tcgen05Tile]) -> bool:
        """Whether a raw tile of ``tiles`` overlaps the ring slots of
        ``loop``: the prologue TMA would land on it."""
        tc = self.tc
        index = loop.index
        base = tc.ring_offsets.get(index, 0)
        extent = tc.ring_bytes.get(index, 0) * tc.stages
        for tile in tiles:
            assert tile.raw_tma is not None
            raw_bytes = tile.raw_tma.bytes
            if tile.raw_offset < base + extent and base < tile.raw_offset + raw_bytes:
                return True
        return False

    def early_prologue_loop(self) -> int | None:
        """The loop whose ring prologue the kernel issues at its entry, in
        front of the tensor-memory allocation, the CTA barriers and the
        accumulator seeds (None: none).  A launch-bound kernel's time is its
        first tiles' way from DRAM, and nothing ahead of the K loop depends
        on them, so everything else of the prologue runs under that latency
        instead of in front of it (matmul_layernorm at (512, 1024, 1024),
        fp16, GB300: the first tile is in shared memory 380 clock cycles
        earlier).

        It is the program's first step when that is a plain streamed K loop
        (no pass, no aux tile, static bounds) whose tiles' coordinates the
        launch alone fixes and whose carries start from zero, with nothing
        else to stage at the root and no tile loop around it: a root step
        ahead of the loop, a raw or aux tile of the root, or a carry seeded
        from a tile may hold the frames the ring lands in until the loop
        starts (the one-tile layout overlays what is dead while a loop
        runs).  The split modes this was built for are named: a mode whose
        CTAs share barriers has to set them up first.  A program with a
        root guard, a runtime-range loop or a row-mapped tile
        (``MmaDagProgram.region_forms``) keeps its prologue where it is: the
        guard's block holds the CTA's loads, and the tiles' coordinates are
        loaded.  So does a loop whose leading dot goes out an iteration
        ahead (``ahead_loops``), whose prologue is that schedule's own."""
        tc, program, plan = self.tc, self.program, self.plan
        if self.persistent or tc.lookahead or not tc.tma:
            return None
        if program.region_forms or self.lead_warp != 0:
            # (Thread 0 issues the moved blocks: the issuing warp is warp 0.)
            return None
        if plan.cluster > 1 and plan.split_mode not in (
            MMA_DAG_SPLIT_CLUSTER,
            MMA_DAG_SPLIT_FIXUP,
        ):
            return None
        if tc.staged_tiles.get(-1) or tc.aux_tiles.get(-1):
            return None
        if (
            program.scalar_loads
            or program.index_loads
            or any(spec.access.windows for spec in tc.tma)
        ):
            return None
        loop = program.body[0] if program.body else None
        if not isinstance(loop, Loop):
            return None
        if any(
            carry.init is not None or carry.init_frag is not None
            for carry in loop.carries
        ) or any(carry.init_vec is not None for carry in loop.vec_carries):
            return None
        index = loop.index
        if (
            index not in self.streamed
            or index in self.ahead_loops
            or not tc.ring_tx.get(index)
            or index in self.ws_loops
            or tc.aux_tiles.get(index)
            or self.has_passes(tc.ring_tiles.get(index, ()))
            or plan.warps < 2
        ):
            return None
        begin, _end, trip = self.loop_bounds(loop)
        if begin != "0" or trip is None:
            return None
        return index

    def emit_region_loop(self, loop: Loop, region: int) -> None:
        tc = self.tc
        index = loop.index
        if region < 0 and any(step.loop >= 0 for step in self.split_reduces):
            # A fixup round inside a loop reads the launch's ticket in every
            # iteration: a barrier ahead of the first top-level loop carries
            # it to the threads (no barrier of a loop body may: it would
            # assign the ticket on one path of the body).
            self.emit_fixup_ticket_store()
            if self.fixup and not self.fixup_ticket_shared:
                self.emit(self.sync)
            self.emit_fixup_ticket_load()
            self.emit_fixup_loop_slab_clear()
        # Whether some carry of the loop is seeded in tensor memory.
        seeded = self.emit_loop_carry_init(loop)
        self.emit_vec_init(loop)
        for carry in loop.carries:
            self.defined.add(carry.placeholder)
        begin, end, trip = self.loop_bounds(loop)
        var = self.loop_index_var(index)
        ring = index in self.ring_loops
        if self.root_aux_read:
            # Every thread's reads of the root aux tiles (a prologue
            # segment's overlay the frames this loop's tiles land in)
            # complete before any thread issues them.
            self.emit(self.sync)
            self.root_aux_read = False
        pending = self.pending_root_raw()
        # The root raw tiles all convert ahead of the first top-level loop
        # (below); a nested loop never finds one pending (a conversion in a
        # loop body would re-run over the frame's bytes).
        assert region < 0 or not pending
        if ring and tc.ring_tx.get(index) and self.ring_under_raw(loop, pending):
            # A root raw tile overlaying this ring (its conversion is the
            # last read of it) settles ahead of the prologue issue.
            self.settle_keys({tile.key for tile in pending}, region)
        # A root ring loop of a cross-tile persistent launch: only the CTA's
        # first tile issues its own prologue (the previous tile issued this
        # one's at its exit, ``emit_next_tile_prologue``).
        ahead_issued = self.cross_tile and region < 0
        early = False
        # A plain streamed loop has no CTA barrier ahead of its batches
        # (``emit_streamed_iteration``): nothing in the loop orders another
        # warp's seed of the accumulator before warp 0's first MMA.
        plain_streamed = (
            ring
            and bool(tc.ring_tx.get(index))
            and index in self.streamed
            and index not in self.ws_loops
            and loop.innermost
            and not self.has_passes(tc.ring_tiles.get(index, ()))
            and not tc.aux_tiles.get(index)
        )
        if self.pair and plain_streamed and seeded:
            # The pair split: the leader's MMAs write the peer's tensor
            # memory too, and no barrier of the leader's CTA knows of the
            # peer's seeds, nor does the slot barrier it waits on, whose
            # wait is CTA-scoped (``device/sync.py``: a tensor-memory
            # handoff between the CTAs takes the tcgen05 fences around a
            # release and an acquire of cluster scope).  A barrier of the
            # cluster stands behind both CTAs' seeds and their fences
            # (``emit_loop_carry_init``), ahead of the tile requests; the
            # leader's batch fences behind it, ahead of its first MMA
            # (``AFTER_THREAD_SYNC``).
            self.emit("cute.arch.cluster_arrive()")
            self.emit("cute.arch.cluster_wait()")
        if ring and tc.ring_tx.get(index):
            # The ring prologue: the first ``stages - 1`` iterations' tiles
            # (the first iteration's with a single slot), in flight while
            # the enclosing regions' tiles settle.  The kernel's first plain
            # K loop fills every slot instead and ``render`` moves the block
            # to the kernel's entry (``early_prologue_loop``).
            early = region < 0 and index == self.early_prologue_loop()
            waits = len(self.lines)
            self.wait_latest()
            early = early and waits == len(self.lines)
            slots = max(tc.stages - 1, 1)
            if early and tc.stages > 1:
                slots = tc.stages
                self.full_prologue.add(index)
            start = len(self.lines)
            with (
                self.nest(self.lead()),
                self.nest(f"if {_PRIMS}.elect_sync():"),
                self.nest("if md_tn == 0:") if ahead_issued else _NoNest(),
            ):
                for ahead in range(slots):
                    if index in self.ahead_loops:
                        if ahead == 0:
                            self.emit_ahead_prologue(index, begin, end, trip)
                        continue
                    value = f"({begin} + {ahead})" if ahead else begin
                    values = {**self.values, index: value}
                    count = (
                        f"{self.counter(index)} + {ahead}"
                        if ahead
                        else self.counter(index)
                    )
                    if trip is not None and ahead < trip:
                        self.emit_slot_free_wait(index, count)
                        self.emit_ring_issue(index, values, count)
                    elif trip is None:
                        with self.nest(f"if {value} < {end}:"):
                            self.emit_slot_free_wait(index, count)
                            self.emit_ring_issue(index, values, count)
                if self.root_group_after_loop == index:
                    # The first tile's root group, behind the prologue it
                    # does not feed (``root_group_deferral``).
                    self.emit_tma_group(
                        [
                            *tc.staged_tiles.get(-1, ()),
                            *(
                                tile
                                for tile in tc.aux_tiles.get(-1, ())
                                if tile.tma is not None
                            ),
                        ],
                        {},
                        self.sf_name(-1),
                        tc.staged_tx[-1],
                        "0",
                    )
            if early:
                self.early_prologue = (start, len(self.lines))
        # The side vectors' staging, with the prologue's tiles in flight.
        side_barrier = region < 0 and self.emit_side_stage()
        self.settle_tiles(self.loop_consumers(loop), region)
        # The other root raw tiles (read by no dot of this loop: a root dot
        # behind it) overlay the frame this loop's body writes (its refills,
        # staged tiles, staging and exchange tiles): they convert here, with
        # the prologue in flight.
        self.settle_keys({tile.key for tile in self.pending_root_raw()}, region)
        if index in self.ahead_loops:
            self.emit_ahead_first_dot(loop, begin, end, trip)
        if plain_streamed and seeded and not self.pair and not side_barrier:
            # The carries' seeds are every epilogue warp's tensor-memory
            # stores: the first batch waits for them here, not for its tile.
            # The tile says nothing of them: it may have been requested at
            # the kernel's entry or by the tile before (a cross-tile
            # persistent launch), and a seed that is loaded is as far from
            # its store as the tile is from its MMA, one load each (a GEMM
            # onto a loaded tile, split over 8 CTAs, lost rows in up to 3 of
            # 300 launches on GB300).  A zero seed behind which this loop
            # requests its own tiles is a prologue ahead of the first MMA
            # and no more ordered than that.  (The side vectors' CTA barrier
            # above stands behind the seeds as well, wherever this loop
            # staged them.)
            self.emit(self.sync)
        if index in self.ws_loops:
            self.emit_ws_loop(loop, begin, end, var)
        else:
            with self.nest(f"for {var} in cutlass.range({begin}, {end}):"):
                self.values[index] = var
                if index in self.ahead_loops:
                    self.emit_ahead_iteration(loop, end)
                elif loop.innermost:
                    self.emit_ring_iteration(loop, begin, end, trip)
                else:
                    self.emit_outer_iteration(loop)
                if index in self.counted:
                    self.emit(f"{self.counter(index)} = {self.counter(index)} + 1")
                del self.values[index]
        self.forget_iteration_bases(index)
        self.evaluator = _PassEvaluator(self)
        self.waited = False
        if index in self.streamed:
            # The loop's batches went unwaited: the last one's slot barrier
            # (one phase outstanding at most, so its parity cannot alias;
            # ``md_cb`` could, with up to ``stages`` commits in flight)
            # says every batch is done, and ``md_cb`` is exact from here.
            count = self.counter(index)
            last = f"({count} - 1)"
            wait = (
                f"{_RT}.mbar_wait(md_empty{index} + {last} % {tc.stages}, "
                f"({last} // {tc.stages} + 1) & 1)"
            )
            if trip is not None and trip > 0:
                self.emit(wait)
            else:
                with self.nest(f"if {count} > 0:"):
                    self.emit(wait)
            self.emit(
                f"{_PRIMS}.tcgen05_fence({_PRIMS}.Tcgen05Fence.AFTER_THREAD_SYNC)"
            )
            if index in self.fast_streamed:
                # The plain streamed loop's batches committed to their slots
                # alone: one ``md_cb`` commit stands for them all (every
                # batch is done), counted once.
                with (
                    self.nest(self.batch_lead()),
                    self.nest(f"if {_PRIMS}.elect_sync():"),
                ):
                    self.emit(f"{_PRIMS}.tcgen05_commit(md_cb, {self.commit_args()})")
                self.emit("md_cn = md_cn + 1")
        for carry in loop.carries:
            self.defined.add(carry.phi)
        # Exchange tiles written inside the loop of fragments it defines are
        # stale; the barrier keeps a sibling loop's prologue behind this
        # loop's reads of the overlapping frame.  The loop's last TMA store
        # groups finish reading their staging buffers first: the following
        # root segment's exchange tiles and staging overlay the frames.
        self.written = {key for key in self.written if key in self.root_written}
        self.emit_tma_store_wait(read=True, loop_stores=True)
        if region < 0:
            # (This barrier carries the fixup grid's ticket to the threads.)
            self.emit_fixup_ticket_store()
        self.emit(self.sync)
        if region < 0:
            self.emit_fixup_ticket_load()
        if ahead_issued and ring and tc.ring_tx.get(index):
            self.emit_next_tile_prologue(loop, begin, trip)
        if self.pdl and region < 0 and self.last_root_loop(loop):
            # The dependents may launch (their pre-wait prologue overlaps
            # this kernel's epilogue; their wait still covers every write).
            self.emit("cute.arch.griddepcontrol_launch_dependents()")

    # -- the leading dot one iteration ahead ------------------------------------
    #
    # ``cute_mma_dag_lookahead='on'`` over a loop of ``region_ahead_loops``
    # (the scores' dot of an online softmax): program order waits for two
    # commits an iteration, the leading dot's ahead of the epilogue work and
    # the last batch's behind it.  Here the leading dot of iteration ``i + 1``
    # is issued behind the last batch of iteration ``i`` and both complete
    # under one commit, which the next iteration waits for at its top:
    #
    #     ring slot j: the leading dot's tiles of iteration j + 1 and the
    #         other ring tiles of iteration j (the two batches issued in
    #         iteration j read one slot)
    #     prologue: the leading dot's tiles of the first iteration into the
    #         ring's last slot (``md_pre{L}``; the slot's first refill follows
    #         the dot), the slots of the first ``stages - 1`` iterations;
    #         the first leading dot and its commit
    #     iteration i: wait the commit; the epilogue work; barrier; the
    #         batches, then the leading dot of i + 1; commit; refill the slot
    #         iteration i - 1 read with the tiles of slot i + stages - 1 --
    #         the issuing warp, or every warp for its share of a slot of
    #         many boxes, issues them (and reads the page ids a row-mapped
    #         tile takes its boxes' coordinates from) while every thread
    #         waits for the commit, off the epilogue's path

    def pre_name(self, loop: int) -> str:
        return f"md_pre{loop}"

    def ahead_tiles(
        self, index: int
    ) -> tuple[list[Tcgen05Tile], list[Tcgen05Tile | AuxTile]]:
        """The ring tiles of ahead loop ``index`` its leading dot reads
        (they ride one slot early) and the others."""
        tc = self.tc
        lead = self.ahead_loops[index]
        early = [
            tile
            for tile in (tc.tile(lead, operand) for operand in (lead.a, lead.b))
            if tile.ring
        ]
        keys = {tile.key for tile in early}
        rest: list[Tcgen05Tile | AuxTile] = [
            tile for tile in tc.ring_tiles.get(index, ()) if tile.key not in keys
        ]
        return early, rest

    @staticmethod
    def tiles_tx(tiles: Sequence[Tcgen05Tile | AuxTile]) -> int:
        return sum(
            (tile.tma or tile.raw_tma).bytes  # type: ignore[union-attr]
            for tile in tiles
            if tile.tma or tile.raw_tma
        )

    def emit_ahead_slot(self, index: int, value: str, count: str, end: str) -> None:
        """The issuing thread: ring slot ``count % stages`` of ahead loop
        ``index`` for the iteration whose loop value is ``value`` -- its own
        tiles and, where it is not the last, the leading dot's tiles of the
        next iteration."""
        expect, more, rest, early = self.ahead_slot(index, value, count, end)
        self.emit(expect)
        for box in rest:
            self.emit(box)
        with self.nest(f"if {more}:"):
            for box in early:
                self.emit(box)

    def ahead_slot(
        self, index: int, value: str, count: str, end: str
    ) -> tuple[str, str, list[str], list[str]]:
        """``emit_ahead_slot``'s statements: the barrier's expect, the
        predicate of a following iteration, the boxes of the slot's own
        tiles and those of the following iteration's leading dot."""
        tc = self.tc
        early, rest = self.ahead_tiles(index)
        stage = f"({count}) % {tc.stages}"
        barrier = f"md_full{index} + ({stage})"
        base = f"{tc.ring_offsets[index]} + ({stage}) * {tc.ring_bytes[index]}"
        following = f"({value} + 1)"
        more = f"{following} < {end}"
        expect = (
            f"{_PRIMS}.mbarrier_arrive_expect_tx({barrier}, cutlass.Int32("
            f"{self.tiles_tx(rest)}) + (cutlass.Int32({self.tiles_tx(early)}) "
            f"if {more} else cutlass.Int32(0)))"
        )
        return (
            expect,
            more,
            self.tma_boxes(rest, {**self.values, index: value}, barrier, base),
            self.tma_boxes(early, {**self.values, index: following}, barrier, base),
        )

    def emit_ahead_prologue(
        self, index: int, begin: str, end: str, trip: int | None
    ) -> None:
        """The issuing thread, ahead of the loop: the first leading dot's
        tiles into the ring's last slot (free until that slot's first
        refill, which follows the dot) and the first ``stages - 1`` slots."""
        tc = self.tc
        if trip is not None and trip <= 0:
            return
        count = self.counter(index)
        early, _rest = self.ahead_tiles(index)
        with self.nest(f"if {begin} < {end}:") if trip is None else _NoNest():
            stage = f"({count} + {tc.stages - 1}) % {tc.stages}"
            self.emit(
                f"{_PRIMS}.mbarrier_arrive_expect_tx({self.pre_name(index)}, "
                f"{self.tiles_tx(early)})"
            )
            self.emit_tma_boxes(
                early,
                {**self.values, index: begin},
                self.pre_name(index),
                f"{tc.ring_offsets[index]} + ({stage}) * {tc.ring_bytes[index]}",
            )
            for ahead in range(tc.stages - 1):
                value = f"({begin} + {ahead})" if ahead else begin
                slot = f"{count} + {ahead}" if ahead else count
                if ahead == 0:
                    self.emit_ahead_slot(index, value, slot, end)
                else:
                    with self.nest(f"if {value} < {end}:"):
                        self.emit_ahead_slot(index, value, slot, end)

    def emit_ahead_first_dot(
        self, loop: Loop, begin: str, end: str, trip: int | None
    ) -> None:
        """The first iteration's leading dot, ahead of the loop, with a
        commit of its own (the first iteration waits for it)."""
        tc = self.tc
        index = loop.index
        if trip is not None and trip <= 0:
            return
        lead = self.ahead_loops[index]
        self.wait_latest()
        self.emit(f"{_PRIMS}.tcgen05_fence({_PRIMS}.Tcgen05Fence.BEFORE_THREAD_SYNC)")
        self.emit(self.sync)
        with self.nest(f"if {begin} < {end}:") if trip is None else _NoNest():
            with self.nest(self.lead()):
                self.emit(
                    f"{_PRIMS}.tcgen05_fence({_PRIMS}.Tcgen05Fence.AFTER_THREAD_SYNC)"
                )
                self.emit(f"{_RT}.mbar_wait({self.pre_name(index)}, 0)")
                self.emit_dot_mmas(
                    lead,
                    f"(({self.counter(index)} + {tc.stages - 1}) % {tc.stages})",
                    accumulate=False,
                )
                self.emit_commit()
            self.emit("md_cn = md_cn + 1")
        self.waited = False
        self.pending_batch_dots.append(lead)

    def emit_ahead_iteration(self, loop: Loop, end: str) -> None:
        """One iteration of an ahead loop: the blocks behind the leading dot
        (issued already), the next iteration's leading dot under the last
        batch's commit, then the refill."""
        tc = self.tc
        index = loop.index
        var = self.loop_index_var(index)
        lead = self.ahead_loops[index]
        self.enter_iteration(loop)
        self.ring_waited = set()
        self.derived_words = {}
        # The back edge carries the previous iteration's commit (the first
        # iteration: the first leading dot's).
        self.waited = False
        blocks = self.region_blocks(loop.steps)
        if not blocks or blocks[0][0] or blocks[0][1] != [lead] or not blocks[-1][1]:
            # (``region_ahead_loops`` admitted the loop on this partition.)
            raise _decline(
                f"{MMA_DAG_LOOKAHEAD_KEY}: loop {index} does not start with its "
                "leading dot alone"
            )
        self.defined.add(lead.node)
        rest = blocks[1:]
        self.settle_tiles([dot for _work, dots in rest for dot in dots], index)
        self.ahead_tail = (lead, f"{var} + 1 < {end}")
        try:
            self.emit_blocks(rest, loop)
        finally:
            self.ahead_tail = None
        if self.drains:
            self.emit(self.sync)
            self.flush_drains()
        self.emit_carry_copies(loop)
        # The slot the previous iteration's batches read (done: this
        # iteration waited for their commit) takes the tiles ``stages - 1``
        # iterations on.  The issuing warp issues them while every thread
        # waits for this iteration's commit.
        ahead = tc.stages - 1
        value, count = f"({var} + {ahead})", f"{self.counter(index)} + {ahead}"
        expect, more, rest, early = self.ahead_slot(index, value, count, end)
        if (
            self.epilogue_warps != TCGEN05_EPILOGUE_WARPS
            or len(rest) + len(early) <= SPREAD_REFILL_BOXES
        ):
            with (
                self.nest(self.lead()),
                self.nest(f"if {_PRIMS}.elect_sync():"),
                self.nest(f"if {var} + {ahead} < {end}:"),
            ):
                self.emit(expect)
                for box in rest:
                    self.emit(box)
                with self.nest(f"if {more}:"):
                    for box in early:
                        self.emit(box)
            return
        # A slot of many boxes (a row-mapped tile is a box a page, each
        # reading its page id): issuing them is a quarter microsecond of
        # one warp, on the path of a tile running alone on its SM.  The
        # issuing warp keeps the barrier's expect -- its arrival ends the
        # phase, whichever box lands first -- and every epilogue warp's
        # elected thread issues a quarter of the boxes.
        with (
            self.nest(self.lead()),
            self.nest(f"if {_PRIMS}.elect_sync():"),
            self.nest(f"if {var} + {ahead} < {end}:"),
        ):
            self.emit(expect)
        with (
            self.nest(f"if md_epi and {var} + {ahead} < {end}:"),
            self.nest(f"if {_PRIMS}.elect_sync():"),
        ):
            for warp in range(TCGEN05_EPILOGUE_WARPS):
                with self.nest(f"if md_warp == {warp}:"):
                    for box in rest[warp::TCGEN05_EPILOGUE_WARPS]:
                        self.emit(box)
                    mine = early[warp::TCGEN05_EPILOGUE_WARPS]
                    if mine:
                        with self.nest(f"if {more}:"):
                            for box in mine:
                                self.emit(box)

    def last_root_loop(self, loop: Loop) -> bool:
        """Whether ``loop`` is the last top-level loop of the program."""
        loops = [step for step in self.program.body if isinstance(step, Loop)]
        return bool(loops) and loops[-1] is loop

    def emit_next_tile_prologue(self, loop: Loop, begin: str, trip: int | None) -> None:
        """A cross-tile persistent launch, at a root ring loop's exit: one
        elected thread issues the next tile's ring prologue (the same
        ``stages - 1`` leading slots the first tile issued for itself, at
        the running count -- the ring's phases run on) at the next tile's
        coordinates, so its boxes land under this tile's epilogue.  Every
        batch of this loop completed (the slots are free; a streamed loop's
        slot waits say so too) and no later item of the tile overlays the
        ring: the root items live beside the frames (``persistent_items``)
        and the top-level loops' frames are disjoint (``region_layout``),
        so the tile's later loops and the next tile's earlier ones run
        beside the landing boxes."""
        tc = self.tc
        index = loop.index
        assert trip is not None and self.next_pid is not None
        pid = self.df.pid
        from ..program_id import PersistentProgramIDs

        assert isinstance(pid, PersistentProgramIDs)
        self.wait_latest()
        self.issuing_next = True
        try:
            with (
                self.nest(self.lead()),
                self.nest(f"if {_PRIMS}.elect_sync():"),
                self.nest(f"if md_npid < {pid.total_pids_var}:"),
            ):
                for ahead in range(min(max(tc.stages - 1, 1), trip)):
                    value = f"({begin} + {ahead})" if ahead else begin
                    count = (
                        f"{self.counter(index)} + {ahead}"
                        if ahead
                        else self.counter(index)
                    )
                    self.emit_slot_free_wait(index, count)
                    self.emit_ring_issue(index, {**self.values, index: value}, count)
        finally:
            self.issuing_next = False

    def emit_next_tile_root_group(self) -> None:
        """A cross-tile persistent launch, at the tile's end (every read of
        the root group's tiles done, behind the CTA barrier): one elected
        thread issues the next tile's root group -- the root staged tiles
        and root aux tiles -- at the next tile's coordinates on the root
        barrier's next phase."""
        tc = self.tc
        assert self.next_pid is not None
        pid = self.df.pid
        from ..program_id import PersistentProgramIDs

        assert isinstance(pid, PersistentProgramIDs)
        tiles = [
            *tc.staged_tiles.get(-1, ()),
            *(tile for tile in tc.aux_tiles.get(-1, ()) if tile.tma is not None),
        ]
        self.issuing_next = True
        try:
            with (
                self.nest(self.lead()),
                self.nest(f"if {_PRIMS}.elect_sync():"),
                self.nest(f"if md_npid < {pid.total_pids_var}:"),
            ):
                self.emit_tma_group(tiles, {}, self.sf_name(-1), tc.staged_tx[-1], "0")
        finally:
            self.issuing_next = False

    def root_group_readers(self) -> set[object]:
        """The events after which the root group's tiles (the root staged
        tiles and the root aux tiles, TMA'd once per tile) have no reader
        left in this tile: a root dot reading one (its node, done when its
        batch is waited), a root derived value whose aux tile is one (its
        node, done behind its block's barrier), and the top-level loop
        enclosing any such dot or derived value (``("loop", index)``, done
        at its exit).  Raw tiles converted at the root settle ahead of the
        dots reading the converted tile, so the dots cover them."""
        tc, program = self.tc, self.program
        root_keys = {tile.key for tile in tc.staged_tiles.get(-1, ())}

        def event(loop: int, node: Node) -> object:
            if loop < 0:
                return node
            while program.loops[loop].parent >= 0:
                loop = program.loops[loop].parent
            return ("loop", loop)

        events: set[object] = set()
        for dot in program.dots:
            for operand in (dot.a, dot.b):
                if (dot.node, operand.role) in tc.tmem_operands:
                    continue
                if tc.tile(dot, operand).key in root_keys:
                    events.add(event(dot.loop, dot.node))
        for derived in program.derived:
            for access in derived.loads:
                tile = self.aux_tile(derived, access)
                if tile is not None and not tile.ring:
                    events.add(event(derived.loop, derived.node))
        return events

    def root_group_deferral(self) -> int | None:
        """The root ring loop behind whose prologue the CTA's first tile
        issues its own root group (None: at the kernel's start): the first
        top-level ring loop, when no root step ahead of it and nothing in
        it reads the root group's tiles (``root_group_readers``) and no
        root tile is a raw tile converted ahead of the loops.  The first
        tile's loads of 1024 CTAs queue at the TMA units together: the
        loop's batch then waits only for the tiles it reads (dqkg at
        (8, 8, 1024, 64, 64): q / k go behind do / v / h / dh)."""
        tc, program = self.tc, self.program
        if any(tile.raw_tma is not None for tile in tc.staged_tiles.get(-1, ())):
            return None
        for step in program.body:
            if isinstance(step, Loop):
                if (
                    step.index in self.ring_loops
                    and tc.ring_tx.get(step.index)
                    and ("loop", step.index) not in self.root_readers_left
                ):
                    return step.index
                return None
            if isinstance(step, (Dot, Derived)) and step.node in self.root_readers_left:
                return None
        return None

    def maybe_issue_root_group(self, *, final: bool = False) -> None:
        """Issue the next tile's root group once no reader of this tile's
        is left (``root_group_readers``), at the root level of the body
        (``final``: the tile's end, behind its barrier -- every reader is
        done)."""
        if self.root_group_issued or (
            not final and (self.loop_depth or self.root_readers_left)
        ):
            return
        self.emit_next_tile_root_group()
        self.root_group_issued = True

    def plan_region_cross_tile(self) -> bool:
        """Whether this persistent launch issues the next tile's root group
        and root ring prologues under this tile's epilogue (and set up the
        next tile's program id and coordinates): some root-issued TMA
        (a root ring loop's ring or the root group) whose coordinates the
        next tile's are known ahead -- no window offsets or other scalars
        loaded or computed per tile (the registers of the index recipes and
        the scalar reductions hold this tile's values) -- over the generic
        persistent_interleaved program ids.  Otherwise the tile loop runs
        with every tile issuing its own loads (the setup is still paid once
        per CTA)."""
        tc, program = self.tc, self.program
        root_rings = [
            loop.index
            for loop in program.loops
            if loop.parent < 0
            and loop.index in self.ring_loops
            and tc.ring_tx.get(loop.index)
        ]
        if not tc.tma or (not root_rings and not tc.staged_tx.get(-1)):
            return False
        if (
            program.scalar_loads
            or program.index_loads
            or program.index_values
            or any(access.windows for spec in tc.tma for access in (spec.access,))
        ):
            return False
        planned = self.next_tile_coords()
        if planned is None:
            return False
        self.next_pid, self.next_coords = planned
        return True

    def emit_lookahead_loop(self, loop: Loop, region: int) -> None:
        """``cute_mma_dag_lookahead='on'``: the loop's one dot runs one
        iteration ahead of its epilogue.  Iteration i waits its own dot's
        commit (issued during iteration i - 1, or ahead of the loop), refills
        the ring slot that dot read with the tile ``stages`` ahead, issues
        iteration i + 1's dot into the result slot's other half once the
        previous epilogue's threads arrived on ``md_lke`` (their reads of
        that half done), then runs its epilogue over its half while that dot
        and its commit are in flight -- no CTA barrier in the loop.  Two
        commit barriers (``md_lkb``, by iteration parity) keep two commits
        in flight; the running count names each iteration's barrier and
        phase across every execution of the loop (one commit and one
        epilogue arrival round per iteration, the tile ``r`` in ring slot
        ``r % stages`` as always)."""
        tc, program = self.tc, self.program
        index = loop.index
        assert index in self.ring_loops and tc.ring_tx.get(index)
        dot = loop.steps[0]
        assert isinstance(dot, Dot) and dot.slot == tc.lookahead_slot
        work = list(loop.steps[1:])
        self.emit_loop_carry_init(loop)
        for carry in loop.carries:
            self.defined.add(carry.placeholder)
        begin, end, trip = self.loop_bounds(loop)
        var = self.loop_index_var(index)
        counter = self.counter(index)
        if self.root_aux_read:
            # Every thread's reads of the root aux tiles (a prologue
            # segment's overlay the frames this loop's tiles land in)
            # complete before any thread issues them (``emit_region_loop``).
            self.emit(self.sync)
            self.root_aux_read = False
        pending = self.pending_root_raw()
        assert region < 0 or not pending
        if self.ring_under_raw(loop, pending):
            self.settle_keys({tile.key for tile in pending}, region)
        # The ring prologue fills every slot: the first ``stages`` tiles.
        self.wait_latest()
        with self.nest(self.lead()), self.nest(f"if {_PRIMS}.elect_sync():"):
            for ahead in range(tc.stages):
                value = f"({begin} + {ahead})" if ahead else begin
                values = {**self.values, index: value}
                count = f"{counter} + {ahead}" if ahead else counter
                if trip is not None and ahead < trip:
                    self.emit_ring_issue(index, values, count)
                elif trip is None:
                    with self.nest(f"if {value} < {end}:"):
                        self.emit_ring_issue(index, values, count)
        self.settle_tiles(self.loop_consumers(loop), region)
        self.settle_keys({tile.key for tile in self.pending_root_raw()}, region)
        # The first iteration's dot, ahead of the loop (the carry init's
        # tensor-memory writes are fenced and behind the barrier).
        self.emit(self.sync)
        with self.nest(self.lead()):
            self.emit(
                f"{_PRIMS}.tcgen05_fence({_PRIMS}.Tcgen05Fence.AFTER_THREAD_SYNC)"
            )
            if trip is None:
                with self.nest(f"if {begin} < {end}:"):
                    self.emit_lookahead_mma(dot, counter)
            elif trip > 0:
                self.emit_lookahead_mma(dot, counter)
        self.defined.add(dot.node)
        with self.nest(f"for {var} in cutlass.range({begin}, {end}):"):
            self.values[index] = var
            self.enter_iteration(loop)
            self.ring_waited = set()
            self.derived_words = {}
            derived = [
                step
                for step in program.derived
                if step.loop == index and step.loads and step.node not in self.absorbed
            ]
            for step in derived:
                self.emit_derived_prefetch(step)
            offset = var if begin == "0" else f"({var} - {begin})"
            if any(
                self.aux_tile(step, access) is None
                for step in derived
                for access in step.loads
            ):
                with self.nest(f"if {offset} + 1 < {end} - {begin}:"):
                    self.emit_region_line_prefetch(
                        derived, {**self.values, index: f"({var} + 1)"}
                    )
            # This iteration's dot (issued one iteration ago) is done.
            self.emit(f"{_RT}.mbar_wait(md_lkb + {counter} % 2, ({counter} // 2) & 1)")
            self.emit(
                f"{_PRIMS}.tcgen05_fence({_PRIMS}.Tcgen05Fence.AFTER_THREAD_SYNC)"
            )
            # Its ring slot refills with the tile ``stages`` ahead.
            with (
                self.nest(self.lead()),
                self.nest(f"if {_PRIMS}.elect_sync():"),
                self.nest(f"if {offset} + {tc.stages} < {end} - {begin}:"),
            ):
                self.emit_ring_issue(
                    index,
                    {**self.values, index: f"({var} + {tc.stages})"},
                    f"{counter} + {tc.stages}",
                )
            # Warp 0: the previous iteration's epilogue finished reading the
            # half the next dot writes (every epilogue thread arrived on
            # ``md_lke`` behind its loads; a fresh barrier passes the first
            # iteration's wait on the odd parity), then the next dot.
            with self.nest(self.lead()):
                self.emit(f"{_RT}.mbar_wait(md_lke, ({counter} + 1) & 1)")
                self.emit(
                    f"{_PRIMS}.tcgen05_fence({_PRIMS}.Tcgen05Fence.AFTER_THREAD_SYNC)"
                )
                with self.nest(f"if {offset} + 1 < {end} - {begin}:"):
                    self.emit_lookahead_mma(dot, f"{counter} + 1")
            # The epilogue over this iteration's half (its commit was waited
            # above; the one in flight is the next iteration's), then every
            # epilogue thread's arrival behind the block's tensor-memory
            # fence.
            self.waited = True
            self.emit_blocks(self.region_blocks(work), loop)
            with self.nest("if md_epi:"):
                self.emit(f"{_PRIMS}.mbarrier_arrive(md_lke)")
            if self.drains:
                self.emit(self.sync)
                self.flush_drains()
            if index in self.counted:
                self.emit(f"{counter} = {counter} + 1")
            del self.values[index]
        self.forget_iteration_bases(index)
        self.evaluator = _PassEvaluator(self)
        # Every lookahead commit was waited at its iteration's top; the
        # batch barrier saw no commit in the loop.
        self.waited = True
        for carry in loop.carries:
            self.defined.add(carry.phi)
        self.written = {key for key in self.written if key in self.root_written}
        self.emit_tma_store_wait(read=True, loop_stores=True)
        self.emit(self.sync)

    def emit_lookahead_mma(self, dot: Dot, count: str) -> None:
        """Warp 0: the lookahead dot of the iteration whose running count is
        ``count`` -- wait for its ring tile, the MMAs into the result slot's
        half of the count's parity, the commit on that parity's barrier."""
        tc = self.tc
        index = tc.lookahead_loop
        stage = f"({count}) % {tc.stages}"
        self.emit(
            f"{_RT}.mbar_wait(md_full{index} + {stage}, (({count}) // {tc.stages}) & 1)"
        )
        column = self.slot(dot.slot).column
        self.emit(
            f"md_lka = cutlass.inttoptr(md_tmem + {column} + (({count}) % 2) * "
            f"{tc.lookahead_width}, {_RT}.TMEM_SPACE, cutlass.Float32)"
        )
        self.acc_names[dot.slot] = "md_lka"
        self.emit_dot_mmas(dot, stage, accumulate=False)
        del self.acc_names[dot.slot]
        self.emit_tma_store_wait(read=True, loop_stores=True)
        with self.nest(f"if {_PRIMS}.elect_sync():"):
            self.emit(
                f"{_PRIMS}.tcgen05_commit(md_lkb + ({count}) % 2, "
                f"group={_PRIMS}.CTAGroup.CTA_1)"
            )

    def emit_slot_free_wait(self, loop: int, count: str) -> None:
        """A streamed loop: before the slot of iteration ``count`` (the
        running count) is written -- by its TMA or its passes -- the batch
        that read it last (``stages`` iterations back) has committed to the
        slot's ``md_empty``; the first round passes on the init arrive."""
        if loop not in self.streamed:
            return
        stages = self.tc.stages
        self.emit(
            f"{_RT}.mbar_wait(md_empty{loop} + ({count}) % {stages}, "
            f"(({count}) // {stages}) & 1)"
        )

    def emit_streamed_iteration(self, loop: Loop, begin: str, end: str) -> None:
        """One iteration of a streamed ring loop (``streamed_ring_loops``):
        wait for the slot's previous reader and its TMA, run the passes,
        issue the batch (its commit arrives on ``md_cb`` and the slot's
        ``md_empty``), then warp 0 refills the slot the previous batch read
        once that batch alone is done.  No thread waits for the previous
        iteration's batch, so the passes overlap it."""
        tc = self.tc
        index = loop.index
        var = self.loop_index_var(index)
        stages = tc.stages
        count = self.counter(index)
        tiles = tc.ring_tiles.get(index, ())
        passes = self.has_passes(tiles)
        # A plain K loop (no pass writes the slot, no aux tile): nothing but
        # the TMA refill (which waits for the slot's previous reader itself)
        # touches the slot, so only warp 0 waits for its tile -- in
        # ``emit_blocks``, ahead of the MMAs -- and no CTA barrier separates
        # the iterations (a GEMM K loop: 0.043 -> 0.021 ms at 2048^3).
        fast = not passes and not tc.aux_tiles.get(index)
        self.streaming_fast = fast
        if fast:
            self.fast_streamed.add(index)
        if not self.streaming_fast:
            self.emit_slot_free_wait(index, count)
            self.emit(f"{_RT}.mbar_wait(md_full{index} + md_st{index}, md_rd{index})")
            self.ring_waited.add(index)
        if passes:
            self.emit_passes(tiles, f"md_st{index}", None, "md_tidx", self.plan.threads)
        self.streaming = index
        try:
            self.emit_segment(loop.steps, loop)
        finally:
            self.streaming = None
            self.streaming_fast = False
        assert not self.drains
        # The refill ``stages - 1`` iterations ahead lands in the slot the
        # previous batch read (this batch's own slot with a single stage):
        # the issuing thread alone waits for that batch.  In the plain K
        # loop that thread is in warp 1 (the producer): warp 0 goes on to
        # the next slot's tile and batch while the producer waits for the
        # previous batch, so the tensor core's queue holds the next batch
        # when the current one ends (with warp 0 waiting itself, it issued
        # batch i+1 only once batch i-1 had completed and the queue drained
        # every iteration: matmul_layernorm at (512, 1024, 1024), eight
        # 128-deep steps, 7.27 -> 6.2 us per call; at 2048^3 23.9 -> 22.3).
        # With passes or aux tiles every warp writes the slot behind the
        # iteration's barrier and warp 0 refills as before.
        ahead = max(stages - 1, 1)
        offset = var if begin == "0" else f"({var} - {begin})"
        issue = f"{count} + {ahead}"
        producer = 1 if fast and self.plan.warps >= 2 else self.lead_warp
        prefetch = (
            fast
            and self.plan.ring_prefetch > 0
            and streamed_loop_contiguous(self.program, loop)
        )
        # (A prologue that filled every slot issued the first iteration's.)
        first = f"0 < {offset} and " if index in self.full_prologue else ""
        # The prefetch warps' pace: this iteration's refill is next (the
        # previous one is out; the slot's previous reader may still be
        # running).
        pace = f"{_RUNTIME}.sts_b32(md_rpa, cutlass.Uint32({count}))"
        with (
            self.nest(f"if md_warp == {producer}:"),
            self.nest(f"if {_PRIMS}.elect_sync():"),
        ):
            if prefetch and first:
                # The prefetch warps wait for the pace of the first
                # iteration too, whose refill the prologue issued.
                with self.nest(f"if {offset} + {ahead} < {end} - {begin}:"):
                    self.emit(pace)
            with self.nest(f"if {first}{offset} + {ahead} < {end} - {begin}:"):
                if prefetch and not first:
                    self.emit(pace)
                self.emit_slot_free_wait(index, issue)
                self.emit_ring_issue(
                    index, {**self.values, index: f"({var} + {ahead})"}, issue
                )
        if prefetch:
            self.emit_ring_prefetch(index, begin, end, ahead, producer)

    def emit_ring_prefetch(
        self, index: int, begin: str, end: str, ahead: int, producer: int
    ) -> None:
        """``cute_mma_dag_ring_prefetch`` in a plain streamed K loop: the
        warps that neither issue the MMAs nor refill the ring touch the
        source lines of the ring tiles ``ring_prefetch`` iterations past
        the refill's tile with ``prefetch.global.L2``, one warp per tile,
        so the prefetches keep the refill's pace and lead.  Lane ``l``
        takes rows ``l``, ``l + 32``, ... of the tile, every 128-byte line
        of each.  A tile of more than ``RING_PREFETCH_MAX_LINES`` lines a
        thread is left to its TMA; so is every tile when the config has no
        idle warp.

        The pace is the producer's progress word (``md_rpa``: the running
        count of the last iteration whose refill it reached, published
        behind its wait for the slot's previous reader), not that wait
        itself: a prefetch warp that falls a ring behind the K loop would
        wait on a slot barrier for a phase that has come and gone (the
        barrier tells two phases apart, not three), and for good once the
        loop is over -- short K tiles outrun the prefetch (64 x 16 tiles
        hung that way).  The word only grows, so a late warp runs on and a
        finished producer has released every prefetch iteration; a warp so
        late that the refill has requested its tile skips the tile."""
        tc = self.tc
        var = self.loop_index_var(index)
        count = self.counter(index)
        distance = ahead + self.plan.ring_prefetch
        offset = var if begin == "0" else f"({var} - {begin})"
        idle = [
            warp
            for warp in range(self.plan.warps)
            if warp not in (self.lead_warp, producer)
        ]
        tiles = [tile for tile in tc.ring_tiles.get(index, ()) if tile.tma is not None]
        if not idle:
            return
        values = {**self.values, index: f"({var} + {distance})"}
        for position, tile in enumerate(tiles):
            spec = tile.tma
            assert spec is not None
            access = spec.access
            es = tile.elem_bytes
            row_dims = [
                dim
                for at, dim in enumerate(spec.dims)
                if at != spec.slab_dim and spec.box[at] > 1
            ]
            if len(row_dims) > 1:
                continue
            rows = spec.box[spec.dims.index(row_dims[0])] if row_dims else 1
            row_stride = access.strides[row_dims[0]] * es if row_dims else 0
            row_bytes = spec.slabs * spec.slab_elems * es
            per_thread = -(-rows // 32) * -(-row_bytes // 128)
            if per_thread > RING_PREFETCH_MAX_LINES:
                continue
            base = self.iteration_base_expr(access, values)
            if spec.half_elems:
                # (The pair split's B tile: this CTA's half.)
                base = f"{base} + cutlass.Int64(md_half) * {spec.half_elems * es}"
            with (
                self.nest(f"if md_warp == {idle[position % len(idle)]}:"),
                self.nest(f"if {offset} + {distance} < {end} - {begin}:"),
            ):
                self.emit(f"md_rpl = {_RT}.spin_until_progress(md_rpa, {count})")
                with self.nest(f"if md_rpl - {count} < {self.plan.ring_prefetch}:"):
                    for first in range(0, rows, 32):
                        row = f"md_lane + {first}" if first else "md_lane"
                        with (
                            self.nest(f"if {row} < {rows}:")
                            if first + 32 > rows
                            else _NoNest()
                        ):
                            for line in range(0, row_bytes, 128):
                                address = (
                                    f"{base} + cutlass.Int64({row}) * {row_stride}"
                                )
                                if line:
                                    address = f"{address} + {line}"
                                self.emit(
                                    f"{_PRIMS}.prefetch_l2(cutlass.inttoptr({address}, 1, cutlass.Uint8))"
                                )

    def emit_ws_loop(self, loop: Loop, begin: str, end: str, var: str) -> None:
        """A streamed ring loop with operand passes under
        ``cute_mma_dag_pass_warps='mma'``, as two loops over the same trip
        count: the pass warps' (``md_warp < warps``: every thread of the
        config) and the MMA warp's (``else``), each advancing its own copy
        of the loop's running counter.  Nothing in either loop is a CTA
        barrier; the slot barriers order the two sides (``md_full``: the
        TMA landed, ``md_ready{L}``: the passes wrote the slot,
        ``md_empty``: the batch read it).  The loop exit (the caller) waits
        the last slot's ``md_empty`` as for every streamed loop."""
        count = self.counter(loop.index)
        header = f"for {var} in cutlass.range({begin}, {end}):"
        with self.nest(f"if md_warp < {self.tc.warps}:"), self.nest(header):
            self.values[loop.index] = var
            self.emit_ws_pass_iteration(loop)
            self.emit(f"{count} = {count} + 1")
            del self.values[loop.index]
        with self.nest("else:"), self.nest(header):
            self.values[loop.index] = var
            self.emit_ws_mma_iteration(loop, begin, end)
            self.emit(f"{count} = {count} + 1")
            del self.values[loop.index]

    def emit_ws_pass_iteration(self, loop: Loop) -> None:
        """The pass warps' iteration of a warp-specialized streamed loop:
        wait for the slot's TMA, run the passes over the slot, publish them
        to the async proxy and arrive on the slot's ``md_ready``.  No
        ``md_empty`` wait: the slot's refill was issued behind the batch
        that read it last (``emit_ws_mma_iteration`` waits ``md_empty``
        ahead of every refill), so the tile's arrival says that batch is
        done with the slot."""
        index = loop.index
        self.enter_iteration(loop)
        self.ring_waited = set()
        self.derived_words = {}
        self.waited = False
        self.emit(f"{_RT}.mbar_wait(md_full{index} + md_st{index}, md_rd{index})")
        self.ring_waited.add(index)
        # The passes' barriers span the pass warps alone (no guard: this is
        # their branch); ``emit_passes`` ends with the generic -> async
        # proxy fence.
        sync = self.sync
        self.sync = (
            f"cute.arch.barrier(barrier_id={PASS_BARRIER_ID}, "
            f"number_of_threads={self.plan.threads})"
        )
        self.pass_warps_branch = True
        try:
            self.emit_passes(
                self.tc.ring_tiles[index],
                f"md_st{index}",
                None,
                "md_tidx",
                self.plan.threads,
            )
        finally:
            self.sync = sync
            self.pass_warps_branch = False
        self.emit(f"{_PRIMS}.mbarrier_arrive(md_ready{index} + md_st{index})")

    def emit_ws_mma_iteration(self, loop: Loop, begin: str, end: str) -> None:
        """The MMA warp's iteration of a warp-specialized streamed loop:
        wait for the slot's TMA and its passes, issue the batch, commit the
        slot's ``md_empty`` (no ``md_cb`` commit: the loop exit's
        ``md_empty`` wait drains the loop and ``md_cn`` is untouched), then
        refill the slot the previous batch read once that batch alone is
        done (``stages - 1`` iterations ahead)."""
        tc = self.tc
        index = loop.index
        var = self.loop_index_var(index)
        count = self.counter(index)
        self.enter_iteration(loop)
        self.ring_waited = set()
        self.derived_words = {}
        self.waited = False
        blocks = self.region_blocks(loop.steps)
        assert len(blocks) == 1 and not blocks[0][0], "a streamed loop is one batch"
        dots = blocks[0][1]
        self.emit(f"{_RT}.mbar_wait(md_full{index} + md_st{index}, md_rd{index})")
        self.emit(f"{_RT}.mbar_wait(md_ready{index} + md_st{index}, md_rd{index})")
        self.ring_waited.add(index)
        self.emit(f"{_PRIMS}.tcgen05_fence({_PRIMS}.Tcgen05Fence.AFTER_THREAD_SYNC)")
        for dot in dots:
            self.emit_dot_mmas(
                dot, self.stage_expr(dot.loop), accumulate=dot.acc is not None
            )
            self.defined.add(dot.node)
        with self.nest(f"if {_PRIMS}.elect_sync():"):
            self.emit(
                f"{_PRIMS}.tcgen05_commit(md_empty{index} + md_st{index}, "
                f"group={_PRIMS}.CTAGroup.CTA_1)"
            )
        ahead = max(tc.stages - 1, 1)
        offset = var if begin == "0" else f"({var} - {begin})"
        issue = f"{count} + {ahead}"
        with (
            self.nest(f"if {_PRIMS}.elect_sync():"),
            self.nest(f"if {offset} + {ahead} < {end} - {begin}:"),
        ):
            self.emit_slot_free_wait(index, issue)
            self.emit_ring_issue(
                index, {**self.values, index: f"({var} + {ahead})"}, issue
            )

    def enter_iteration(self, loop: Loop) -> None:
        var = self.loop_index_var(loop.index)
        for axis in loop.axes:
            offset = self.axis_offset(axis, var)
            self.emit(f"{self.axis_base(axis)} = {self.axis_product(axis, offset)}")
        self.forget_iteration_bases(loop.index)
        if loop.index in self.counted:
            count = self.counter(loop.index)
            if loop.index in self.ring_loops:
                self.emit(f"md_st{loop.index} = {count} % {self.tc.stages}")
                self.emit(f"md_rd{loop.index} = ({count} // {self.tc.stages}) & 1")
            self.emit(f"md_pt{loop.index} = {count} % 2")
        self.define_iteration_bases(loop.index)
        self.evaluator = _PassEvaluator(self)
        self.written = {key for key in self.written if key in self.root_written}
        for tile in self.tc.staged_tiles.get(loop.index, ()):
            self.settled.discard(tile.key)

    def emit_ring_iteration(
        self, loop: Loop, begin: str, end: str, trip: int | None
    ) -> None:
        tc, program = self.tc, self.program
        index = loop.index
        var = self.loop_index_var(index)
        self.enter_iteration(loop)
        self.ring_waited = set()
        self.derived_words = {}
        # The back edge may carry the previous iteration's commit.
        self.waited = False
        if index in self.streamed:
            self.emit_streamed_iteration(loop, begin, end)
            return
        derived = [
            step
            for step in program.derived
            if step.loop == index and step.loads and step.node not in self.absorbed
        ]
        aux = tc.aux_tiles.get(index, ())
        if any(tile.ring for tile in aux):
            # The derived values' tile inputs landed in this iteration's
            # ring slot: every thread waits for it (warp 0 need not again).
            # A tile staged by an enclosing frame waits on that frame's
            # barrier in its prefetch.
            self.emit(f"{_RT}.mbar_wait(md_full{index} + md_st{index}, md_rd{index})")
            self.ring_waited.add(index)
        for step in derived:
            self.emit_derived_prefetch(step)
        if any(tile.rewritten for tile in aux):
            # Reads of an operand tile the in-place pass rewrites below:
            # every thread's reads complete before any thread's rewrite.
            self.emit(self.sync)
        if any(
            self.aux_tile(step, access) is None
            for step in derived
            for access in step.loads
        ):
            # The next iteration's rows into L2 (the register prefetch above
            # would otherwise pay the DRAM latency on the chain).
            offset = var if begin == "0" else f"({var} - {begin})"
            with self.nest(f"if {offset} + 1 < {end} - {begin}:"):
                self.emit_region_line_prefetch(
                    derived, {**self.values, index: f"({var} + 1)"}
                )
        # The refill of the slot the previous iteration's aux reads took
        # sits behind that iteration's batch barrier; a loop without a dot
        # batch (a load-only reduction loop) needs its own.
        dotless = not any(isinstance(step, Dot) for step in loop.steps)
        aux_sync = bool(aux) and dotless
        if dotless and self.tma_stores(
            [store for store in program.stores if store.loop == index]
        ):
            # No commit in this loop: the stage-in below rewrites the
            # buffer the TMA store of two iterations ago reads, so the store
            # thread lets all but the previous iteration's group finish
            # before any thread writes.
            self.emit_tma_store_wait(read=True, pending=1)
            self.emit(self.sync)
        ring = index in self.ring_loops
        tiles = tc.ring_tiles.get(index, ())
        if ring:
            # The previous iteration's batches read the slot refilled below
            # (and the ring tiles every pass rewrites).
            self.wait_latest()
            if tc.stages > 1 and tc.ring_tx.get(index):
                # The refill goes out ahead of this iteration's pass.  The
                # slot it lands in was read by the previous iteration's
                # batches (waited above) and its aux reads (behind that
                # iteration's batch barrier, or the sync below), never by
                # this iteration's pass (its own slot), so the TMA has the
                # pass, the batch barrier and the batch to land in: the
                # pass's wait on its own slot was gated dqkw's hottest stall
                # (14 % of the warp samples) with the refill behind the pass.
                ahead = tc.stages - 1
                offset = var if begin == "0" else f"({var} - {begin})"
                if aux_sync:
                    self.emit(self.sync)
                with (
                    self.nest(self.lead()),
                    self.nest(f"if {_PRIMS}.elect_sync():"),
                    self.nest(f"if {offset} + {ahead} < {end} - {begin}:"),
                ):
                    self.emit_ring_issue(
                        index,
                        {**self.values, index: f"({var} + {ahead})"},
                        f"{self.counter(index)} + {ahead}",
                    )
            if self.has_passes(tiles):
                wait = (
                    f"{_RT}.mbar_wait(md_full{index} + md_st{index}, md_rd{index})"
                    if tc.ring_tx.get(index)
                    else None
                )
                self.emit_passes(
                    tiles, f"md_st{index}", wait, "md_tidx", self.plan.threads
                )
                if any(self.rewrites(tile) for tile in tiles):
                    self.ring_waited.add(index)
        self.emit_segment(loop.steps, loop)
        if self.drains:
            self.emit(self.sync)
            self.flush_drains()
        self.emit_carry_copies(loop)
        if ring and tc.stages == 1 and tc.ring_tx.get(index):
            # Refill after every batch read the slot.
            self.wait_latest()
            if aux_sync:
                self.emit(self.sync)
            with (
                self.nest(self.lead()),
                self.nest(f"if {_PRIMS}.elect_sync():"),
                self.nest(f"if {var} + 1 < {end}:"),
            ):
                self.emit_ring_issue(
                    index,
                    {**self.values, index: f"({var} + 1)"},
                    f"{self.counter(index)} + 1",
                )

    def emit_region_line_prefetch(
        self, derived: Sequence[Derived], values: Mapping[int, str]
    ) -> None:
        """``prefetch.global.L2`` of the rows the derived values' tile inputs
        read in the iteration at ``values`` (thread ``t`` takes row ``t``)."""
        for step in derived:
            geometry = self.slot(step.slot)
            for access in step.loads:
                if self.aux_tile(step, access) is not None:
                    continue
                base = self.iteration_base(access, dict(values))
                es = access.dtype.itemsize
                row_stride = access.stride_at(access.tile_positions[0]) * es
                with self.nest(f"if md_tidx < {geometry.rows}:"):
                    for offset in range(0, geometry.cols * es, 128):
                        line = f"{base} + cutlass.Int64(md_tidx) * {row_stride}"
                        if offset:
                            line = f"{line} + {offset}"
                        self.emit(
                            f"{_PRIMS}.prefetch_l2(cutlass.inttoptr({line}, 1, cutlass.Uint8))"
                        )

    def emit_outer_iteration(self, loop: Loop) -> None:
        index = loop.index
        self.enter_iteration(loop)
        self.waited = False
        if self.tc.staged_tiles.get(index):
            # The frame overlaps a sibling loop's, whose last batch may still
            # be reading it on entry.
            self.wait_latest()
        self.emit_staged_issue(index)
        self.emit_region(loop.steps, index)
        if self.drains:
            self.emit(self.sync)
            self.flush_drains()
        self.emit_carry_copies(loop)
        # The next iteration's tiles and exchange tiles are rewritten behind
        # every thread's reads (and the tensor core's) of this one.
        self.wait_latest()
        self.emit(self.sync)

    def emit_hoisted_exchanges(self, loop: Loop) -> None:
        """Ahead of top-level loop ``loop``: the exchange tiles of the
        root-defined fragments its dots (at any depth) read, written once
        (``hoisted_exchange_loop``); the loop's blocks find them written.
        The segment's TMA stores finish reading their staging buffers (a
        root buffer overlays the frames) and its dots have committed (the
        source slots are final, the segment's own exchange tiles read)."""
        tc, program = self.tc, self.program
        tiles: list[Tcgen05Tile] = []
        for dot in program.dots:
            if loop.index not in program.enclosing_loops(dot.loop):
                continue
            for operand in (dot.a, dot.b):
                if hoisted_exchange_loop(program, dot, operand) != loop.index:
                    continue
                if (dot.node, operand.role) in tc.tmem_operands:
                    continue
                tile = tc.tile(dot, operand)
                if tile.key not in self.written and tile not in tiles:
                    tiles.append(tile)
        if not tiles:
            return
        if self.tma_store_pending():
            self.emit_tma_store_wait(read=True)
            self.emit(self.sync)
        self.wait_latest()
        with self.block(self.epi_header()):
            self.slot_regs = {}
            loaded: set[int] = set(self.resident)
            for tile in tiles:
                source = cast("int", tile.source_slot)
                if source not in loaded:
                    self.emit_ld(source)
                    loaded.add(source)
                self.emit_exchange(tile)
                self.written.add(tile.key)
                self.root_written.add(tile.key)
            self.slot_regs = {}
        self.emit('cute.arch.fence_proxy(kind="async.shared", space="cta")')
        self.emit(f"{_PRIMS}.tcgen05_fence({_PRIMS}.Tcgen05Fence.BEFORE_THREAD_SYNC)")
        self.emit(self.sync)

    def emit_region(self, steps: Sequence[Step], region: int) -> None:
        loop = self.program.loops[region] if region >= 0 else None
        self.emit_trip_guards(steps)
        segment: list[Step] = []
        for step in steps:
            if isinstance(step, Loop):
                self.emit_segment(segment, loop)
                segment = []
                if self.drains:
                    self.emit(self.sync)
                    self.flush_drains()
                if self.loop_store_tma or (self.tma_issued and not self.persistent):
                    # The staging buffers may overlay the loop's frames (a
                    # root buffer; a sibling loop's): every TMA store group
                    # issued so far -- behind a batch's commit, or just now
                    # -- finishes reading before the prologue TMA lands.  (A
                    # root store issued later in the body has no group in
                    # flight here; a persistent launch's root staging lives
                    # beside the frames, ``persistent_items``: only a loop
                    # store's buffer can overlay a sibling's frame.)
                    self.emit_tma_store_wait(read=True)
                    self.emit(self.sync)
                if loop is None:
                    self.emit_hoisted_exchanges(step)
                self.loop_depth += 1
                try:
                    if self.tc.lookahead and step.index == self.tc.lookahead_loop:
                        # (``plan_tcgen05_regions`` declined a streamed
                        # candidate.)
                        assert step.index not in self.streamed
                        self.emit_lookahead_loop(step, region)
                    else:
                        self.emit_region_loop(step, region)
                finally:
                    self.loop_depth -= 1
                if loop is None and not self.root_group_issued:
                    # The loop exited (behind its barrier): its reads of the
                    # root group's tiles are over once its last batch is.
                    if ("loop", step.index) in self.root_readers_left:
                        self.wait_latest()
                        self.root_readers_left.discard(("loop", step.index))
                    self.maybe_issue_root_group()
                continue
            segment.append(step)
        self.emit_segment(segment, loop)

    # -- the kernel -------------------------------------------------------------

    def render(self) -> str:
        tc, plan, program = self.tc, self.plan, self.program
        self.emit("md_tidx, _, _ = cute.arch.thread_idx()")
        self.emit("md_warp = cute.arch.make_warp_uniform(cute.arch.warp_idx())")
        self.emit("md_lane = md_tidx % 32")
        self.emit(f"md_epi = md_warp < {self.epilogue_warps}")
        heights = {slot.rows for slot in tc.slots}
        if 64 in heights:
            self.emit("md_row64 = (md_warp % 4) * 16 + md_lane % 16")
            if any(
                self.half_rows(index) and not self.half_cols(index)
                for index in range(len(tc.slots))
            ):
                self.emit("md_rowok = md_lane < 16")
            if not self.split:
                for index, slot in enumerate(tc.slots):
                    if self.half_cols(index):
                        self.emit(f"md_cb{index} = (md_lane // 16) * {slot.cols // 2}")
        if 128 in heights:
            self.emit("md_row128 = (md_warp % 4) * 32 + md_lane")
        if self.fixup:
            # The fixup grid's coordinates: the N tile and the row tile of
            # this CTA and the row tile count (the workspace's extent).
            tiles = self.plan.cluster
            if self.pair:
                # The pair split: the launch dim holds (row tile pair, N
                # tile, half), the half fastest, so the two row tiles of an
                # N tile are the two CTAs of a (2, 1, 1) cluster and
                # ``md_half`` is the CTA's rank in it (0: the leader).
                self.emit("md_half = cutlass.Int32(cute.arch.block_idx()[0]) % 2")
                self.emit(
                    f"md_crank = cutlass.Int32(cute.arch.block_idx()[0]) // 2 % {tiles}"
                )
                self.emit(
                    f"md_mtile = cutlass.Int32(cute.arch.block_idx()[0]) // {2 * tiles} * 2 + md_half"
                )
            else:
                self.emit(
                    f"md_crank = cutlass.Int32(cute.arch.block_idx()[0]) % {tiles}"
                )
                self.emit(
                    f"md_mtile = cutlass.Int32(cute.arch.block_idx()[0]) // {tiles}"
                )
            self.emit(f"md_rows = cutlass.Int32(cute.arch.grid_dim()[0]) // {tiles}")
            if self.split_reduces:
                # The launch's ticket (thread 0 draws it behind the
                # dependent-launch wait; every thread reads it at the first
                # round) and the records' tag word.
                self.emit("md_fxk = cutlass.Uint32(0)")
                self.emit("md_fxw = cutlass.Int64(0)")
                for step in self.split_reduces:
                    if step.loop >= 0:
                        self.emit(
                            f"{self.fixup_round_counter(step)} = cutlass.Int32(0)"
                        )
        if self.split:
            # This thread's first fragment column: the warp pair's half,
            # plus the lane half's of a 64-row tile.
            for index in range(len(tc.slots)):
                terms = [f"(md_warp // 4) * {self.warp_cols(index)}"]
                if self.half_cols(index):
                    terms.append(f"(md_lane // 16) * {self.local_cols(index)}")
                self.emit(f"md_cb{index} = {' + '.join(terms)}")
        persistent = self.persistent
        if not persistent:
            self.define_axis_bases()
        self.emit(
            f"md_smem = cute.arch.alloc_smem(cutlass.Uint8, {max(self.smem_bytes, 16)}, alignment={SLAB_ALIGNMENT})"
        )
        self.emit("md_s0 = cutlass.Int32(md_smem.toint())")
        self.emit("md_cb = cute.arch.alloc_smem(cutlass.Int64, 1, alignment=8)")
        barriers = ["md_cb"]
        if tc.lookahead:
            # The lookahead loop's two commit barriers (even / odd
            # iterations): two commits in flight.  ``md_lke``: every epilogue
            # thread arrives once per iteration when its reads of the dot's
            # half are done; warp 0 waits on it before the dot two iterations
            # on overwrites that half (no CTA barrier in the loop).
            self.emit("md_lkb = cute.arch.alloc_smem(cutlass.Int64, 2, alignment=8)")
            self.emit("md_lke = cute.arch.alloc_smem(cutlass.Int64, 1, alignment=8)")
            barriers += ["md_lkb + 0", "md_lkb + 1"]
        for loop in self.ring_loops:
            self.emit(
                f"md_full{loop} = cute.arch.alloc_smem(cutlass.Int64, {tc.stages}, alignment=8)"
            )
            if loop in self.streamed:
                self.emit(
                    f"md_empty{loop} = cute.arch.alloc_smem(cutlass.Int64, {tc.stages}, alignment=8)"
                )
            if loop in self.ws_loops:
                self.emit(
                    f"md_ready{loop} = cute.arch.alloc_smem(cutlass.Int64, {tc.stages}, alignment=8)"
                )
        staged_regions = sorted(region for region, tx in tc.staged_tx.items() if tx)
        for region in staged_regions:
            self.emit(
                f"{self.sf_name(region)} = cute.arch.alloc_smem(cutlass.Int64, 1, alignment=8)"
            )
            barriers.append(self.sf_name(region))
        for loop in sorted(self.ahead_loops):
            # The tiles of the loop's first leading dot (``emit_ahead_prologue``).
            self.emit(
                f"{self.pre_name(loop)} = cute.arch.alloc_smem(cutlass.Int64, 1, alignment=8)"
            )
            barriers.append(self.pre_name(loop))
        self.emit("md_tslot = cute.arch.alloc_smem(cutlass.Int32, 1, alignment=4)")
        if self.plan.ring_prefetch:
            # The refill's progress (``emit_ring_prefetch``): the running
            # count of the last iteration whose refill the producer reached,
            # in the slack of the TMEM slot's allowance
            # (``region_barrier_bytes``).
            self.emit("md_rpw = cute.arch.alloc_smem(cutlass.Int32, 1, alignment=4)")
            self.emit("md_rpa = cutlass.Int32(md_rpw.toint())")
        if self.fixup and self.split_reduces:
            # The word that carries thread 0's ticket to the CTA's threads
            # (with the progress word above in the slack of the TMEM
            # slot's allowance, ``region_barrier_bytes``).
            self.emit(
                "md_fxs = cute.make_tensor(cute.arch.alloc_smem(cutlass.Uint32, 1, "
                "alignment=4), cute.make_layout((1,)))"
            )
        if self.pair:
            # The pair's tensor memory is freed once both CTAs are done:
            # warp 0 of each arrives on the other's barrier at its exit.
            self.emit("md_dlb = cute.arch.alloc_smem(cutlass.Int64, 1, alignment=8)")
        for index, (node, cols) in enumerate(tc.side_stage):
            # A staged side vector's fp32 elements (``emit_side_stage``).
            self.emit(
                f"md_sd{index} = cute.arch.alloc_smem(cutlass.Float32, {cols}, alignment=16)"
            )
            self.emit(f"md_sp{index} = cutlass.Int32(md_sd{index}.toint())")
            self.side_staged[node] = f"md_sp{index}"
        cluster_reduces = self.cluster_reduces
        if cluster_reduces:
            # The cluster barriers of the row-sum exchanges, one per round
            # parity (``cluster_round``, or the run-time count of a program
            # with a round inside a loop): the one arrival is the local
            # expect-tx, the transactions the peers' pushed partials.
            self.emit("md_clb = cute.arch.alloc_smem(cutlass.Int64, 2, alignment=8)")
            self.emit("md_clb_addr = cutlass.Int32(md_clb.toint())")
            self.emit("md_crank = cutlass.Int32(cute.arch.block_idx()[1])")
            if self.cluster_rounds_counted:
                # The rounds this CTA has run (``emit_cluster_exchange``).
                self.emit("md_cxi = cutlass.Int32(0)")
        with self.nest("if md_tidx == 0:"):
            for name in barriers:
                self.emit(f"{_PRIMS}.mbarrier_init({name}, 1)")
            if self.plan.ring_prefetch:
                # (No iteration reached yet: every running count is >= 0.)
                self.emit(f"{_RUNTIME}.sts_b32(md_rpa, cutlass.Uint32(4294967295))")
            if tc.lookahead:
                self.emit(f"{_PRIMS}.mbarrier_init(md_lke, {32 * self.epilogue_warps})")
            for loop in self.ring_loops:
                for stage in range(tc.stages):
                    self.emit(f"{_PRIMS}.mbarrier_init(md_full{loop} + {stage}, 1)")
                if loop in self.streamed:
                    for stage in range(tc.stages):
                        self.emit(
                            f"{_PRIMS}.mbarrier_init(md_empty{loop} + {stage}, 1)"
                        )
                if loop in self.ws_loops:
                    # One arrival per pass thread; the MMA warp waits parity
                    # 0 first (no init arrive: the first tile is not ready).
                    for stage in range(tc.stages):
                        self.emit(
                            f"{_PRIMS}.mbarrier_init(md_ready{loop} + {stage}, "
                            f"{self.plan.threads})"
                        )
            if cluster_reduces:
                self.emit(f"{_PRIMS}.mbarrier_init(md_clb, 1)")
                self.emit(f"{_PRIMS}.mbarrier_init(md_clb + 1, 1)")
            if self.pair:
                self.emit(f"{_PRIMS}.mbarrier_init(md_dlb, 32)")
            self.emit(f"{_PRIMS}.fence_mbarrier_init()")
            for loop in self.ring_loops:
                if loop in self.streamed:
                    # Every slot starts free: its first tile has no earlier
                    # reader (the first round waits parity 0).
                    for stage in range(tc.stages):
                        self.emit(f"{_PRIMS}.mbarrier_arrive(md_empty{loop} + {stage})")
            self.emit('cute.arch.fence_proxy(kind="async.shared", space="cta")')
        entry = len(self.lines)
        with self.nest(self.lead()):
            self.emit(
                f"{_PRIMS}.tcgen05_alloc(md_tslot, {tc.tmem_cols}, group={self.cta_group})"
            )
            if not self.pair:
                self.emit(
                    f"{_PRIMS}.tcgen05_relinquish_alloc_permit(group={self.cta_group})"
                )
        if self.pair:
            # Both CTAs' barriers are initialized and both allocations done
            # before a peer's TMA completes on the leader's slot barrier, the
            # leader commits to the peer's barriers or either gives up the
            # allocation permit (the two-CTA allocation's handshake).
            self.emit("cute.arch.cluster_arrive_relaxed()")
            self.emit("cute.arch.cluster_wait()")
        self.emit(self.sync)
        if self.pair:
            with self.nest(self.lead()):
                self.emit(
                    f"{_PRIMS}.tcgen05_relinquish_alloc_permit(group={self.cta_group})"
                )
        if cluster_reduces:
            # Every peer's barrier is initialized before any remote arrival.
            self.emit("cute.arch.cluster_arrive_relaxed()")
            self.emit("cute.arch.cluster_wait()")
        self.emit("md_tmem = cute.make_tensor(md_tslot, cute.make_layout((1,)))[0]")
        for index, slot in enumerate(tc.slots):
            self.emit(
                f"md_acc{index} = cutlass.inttoptr(md_tmem + {slot.column}, "
                f"{_RT}.TMEM_SPACE, cutlass.Float32)"
            )
        if persistent:
            # Everything above runs once per CTA, ahead of the tile loop
            # (the generic persistent_interleaved program ids wrap the rest
            # in it), with the instruction descriptors and the counters: the
            # loops' ring / commit counters run on across the CTA's tiles
            # (every wait's parity derives from them), ``md_tn`` counts its
            # finished tiles (the root group barrier's parity).  The tile's
            # coordinates, bases and the next tile's program id start its
            # body.
            self.emit_instr_descs()
            self.emit("md_cn = cutlass.Int32(0)")
            for loop in sorted(self.counted):
                self.emit(f"{self.counter(loop)} = cutlass.Int32(0)")
            self.emit("md_tn = cutlass.Int32(0)")
            self.cross_tile = self.plan_region_cross_tile()
            if self.cross_tile and tc.staged_tx.get(-1):
                # (No reader found: the tile's end issues it.)
                self.root_readers_left = self.root_group_readers() or {"tile end"}
                self.root_group_issued = False
                self.root_group_after_loop = self.root_group_deferral()
            self.setup_end = len(self.lines)
            self.define_axis_bases()
            if self.cross_tile:
                self.emit(f"md_npid = {self.next_pid}")
        for slot in sorted(self.resident):
            # A register carry's row (every thread defines the scalars so the
            # epilogue warps' assignments keep their type across the loops).
            for _chunk, _j, scalar in self.resident_names(slot):
                self.emit(f"{scalar} = cutlass.Float32(0.0)")
        if self.pdl:
            # Every global memory access follows this wait; the prologue
            # above overlapped the previous kernel in the stream.
            self.emit("cute.arch.griddepcontrol_wait()")
        if self.fixup and self.split_reduces and program.guard is None:
            self.emit_fixup_ticket()
        self.define_bases()
        for access in program.accesses:
            self.tensor_names[access.node] = self.df.tensor_arg(
                access.fake, prefer_name=access.name
            ).name
        if not persistent:
            self.emit_instr_descs()
            self.emit("md_cn = cutlass.Int32(0)")
            for loop in sorted(self.counted):
                self.emit(f"{self.counter(loop)} = cutlass.Int32(0)")
        for slot in range(len(program.vec_slots)):
            self.emit(f"{self.vreg(slot)} = cutlass.Float32(0.0)")
        self.define_iteration_bases(-1)
        # A root guard (``MmaDagProgram.guard``: a uniform predicate around
        # the whole body) holds the CTA's work -- its loads, batches and
        # stores -- between the setup above and the teardown below, which
        # every CTA runs: no commit is outstanding and no TMA store issued
        # where the predicate is false, so the waits there return at once.
        self.define_live_rows()
        guard = None
        if program.guard is not None:
            assert not persistent
            guard = self.bind(
                "md_guard", self.warp_flag(self.evaluator.evaluate(program.guard, ()))
            )
        with self.nest(f"if {guard}:") if guard else _NoNest():
            if guard and self.fixup and self.split_reduces:
                # (the launch that draws its tickets is the one that stores
                # its records: ``emit_fixup_ticket``)
                self.emit_fixup_ticket()
            self.emit_root(tc, program)
        if persistent:
            # The tile's end: every commit is waited and every thread's
            # tensor-memory reads are fenced and published, so the next
            # tile's MMAs may overwrite the columns and its loads may land
            # in every frame; the next tile's root group goes out here when
            # no earlier point issued it, and the tile count advances.  The
            # barriers are never re-armed: each one's phases run on its
            # counter.  The TMA stores keep reading their staging tiles
            # into the next tile, which waits for them ahead of its own
            # stage-in (``emit_blocks``).
            self.wait_latest()
            self.emit(
                f"{_PRIMS}.tcgen05_fence({_PRIMS}.Tcgen05Fence.BEFORE_THREAD_SYNC)"
            )
            self.emit(self.sync)
            self.maybe_issue_root_group(final=True)
            self.emit("md_tn = md_tn + 1")
            self.teardown_start = len(self.lines)
            # The TMA stores complete before the kernel ends.
            self.emit_tma_store_wait(read=False)
        else:
            # The TMA stores complete before the kernel ends.
            self.emit_tma_store_wait(read=False)
            self.wait_latest()
            self.emit(
                f"{_PRIMS}.tcgen05_fence({_PRIMS}.Tcgen05Fence.BEFORE_THREAD_SYNC)"
            )
            self.emit(self.sync)
        if cluster_reduces:
            # No CTA exits while a peer may still read its exchange buffer.
            self.emit("cute.arch.cluster_arrive()")
            self.emit("cute.arch.cluster_wait()")
        release = [f"{_PRIMS}.tcgen05_fence({_PRIMS}.Tcgen05Fence.AFTER_THREAD_SYNC)"]
        if self.pair:
            # The pair's tensor memory goes once the peer is done with it
            # too (its warp's 32 arrivals on this CTA's barrier).
            release += [
                "cute.arch.mbarrier_arrive(md_dlb, md_half ^ 1)",
                f"{_RT}.mbar_wait(md_dlb, 0)",
            ]
        release.append(
            f"{_PRIMS}.tcgen05_dealloc(md_acc0, {tc.tmem_cols}, group={self.cta_group})"
        )
        if not self.hoist_tensor_memory_release(release):
            with self.nest(self.lead()):
                for line in release:
                    self.emit(line)
        assert plan.threads == 32 * tc.warps
        if self.early_prologue is not None:
            self.hoist_ring_prologue(entry, self.root_prefetch)
        return "\n".join(self.lines) + "\n"

    @staticmethod
    def warp_flag(test: str) -> str:
        """A Boolean every lane of a warp agrees on, marked so: computed
        from loads of the CTA's scalars, it would otherwise make every
        branch on it a divergent one."""
        return (
            "cute.arch.make_warp_uniform("
            f"cutlass.Int32(1) if {test} else cutlass.Int32(0)) != 0"
        )

    def rescale_scaled(self, dot: Dot) -> str | None:
        """``acc_frag * v`` with ``v`` one fp32 value a row (the running
        maximum's ``alpha`` of an online softmax): whether some row of this
        warp has ``v != 1.0``, by a warp vote.  The max of a row settles
        early, so most iterations of a tile of few rows (a decode token: a
        vote over four live rows) skip the accumulator's load, 128
        multiplies and store.  The lanes whose row is past the tile's
        limits or holds no row of its own do not vote."""
        acc = dot.acc
        assert acc is not None and dot.acc_slot is not None
        node = self.program.resolve(acc)
        if (
            node.op != "call_function"
            or node.target is not torch.ops.aten.mul.Tensor
            or len(node.args) != 2
            or not all(isinstance(arg, torch.fx.Node) for arg in node.args)
            or node.meta["val"].dtype != torch.float32
        ):
            return None
        left, right = cast("tuple[Node, Node]", node.args)
        if self.program.resolve(left) is dot.acc_frag:
            factor = right
        elif self.program.resolve(right) is dot.acc_frag:
            factor = left
        else:
            return None
        value = factor.meta.get("val")
        if not isinstance(value, torch.Tensor) or value.dtype != torch.float32:
            return None
        source = dot.acc_slot
        first = _broadcast(
            self.element_coords(acc, source, 0), _shape(node), _shape(factor)
        )
        last = _broadcast(
            self.element_coords(acc, source, self.slot(source).cols - 1),
            _shape(node),
            _shape(factor),
        )
        if first != last:
            # (The factor varies along the row.)
            return None
        self.evaluator.enter_frag(source)
        self.evaluator.reg = (0, 0)  # type: ignore[assignment]
        scale = self.evaluator.evaluate(factor, first)
        self.evaluator.leave_frag()
        terms = [f"{scale} != cutlass.Float32(1.0)"]
        if self.live_rows is not None:
            terms.insert(0, "md_lrow")
        if self.half_rows(source) and not self.half_cols(source):
            terms.insert(0, "md_lane < 16")
        return f"cute.arch.vote_any_sync({' and '.join(terms)})"

    def epi_header(self) -> str:
        """The header of a block of per-row epilogue work: the epilogue
        warps, less those none of whose rows exists (``region_live_rows``)."""
        return "if md_epi and md_live:" if self.live_rows is not None else "if md_epi:"

    def define_live_rows(self) -> None:
        """``md_live``: whether this warp's first row exists (the rows that
        do are a prefix of the tile)."""
        access = self.live_rows
        if access is None:
            return
        rows = self.slot(0).rows
        first = (
            f"(md_warp % {TCGEN05_EPILOGUE_WARPS}) * {rows // TCGEN05_EPILOGUE_WARPS}"
        )
        guard = self.row_limits_guard(access, first, {})
        assert guard is not None
        self.emit(f"md_live = {self.warp_flag(guard)}")
        # Whether this thread's own row exists.
        own = self.row_limits_guard(access, self.row_var(0), {})
        assert own is not None
        self.emit(f"md_lrow = {own}")
        if rows != MMA_ROWS:
            return
        # A tile whose first sixteen rows are all that exist (a decode
        # token and its heads) issues 64-row MMAs: rows 0-15 of a 64-row
        # result sit in the lanes a 128-row one puts them in, and the rows
        # past them are dead either way.  Half the tensor-core time of a
        # tile that is one long chain of iterations.
        sixteenth = self.row_limits_guard(access, str(MMA_FEW_ROWS), {})
        assert sixteenth is not None
        self.emit(f"md_few = {self.warp_flag(f'not ({sixteenth})')}")
        for dot in self.program.dots:
            if self.plan.size(dot.rows) != rows:
                continue
            name = f"md_idesc{self.dot_index[dot.node]}"
            self.emit(
                f"{name} = cutlass.Int32(({self.instr_desc(dot, MMA_HALF_ROWS)}).value) "
                f"if md_few else cutlass.Int32(({self.instr_desc(dot, rows)}).value)"
            )

    def emit_root(self, tc: Tcgen05Plan, program: MmaDagProgram) -> None:
        """The CTA's work: the root TMA group, the program's body and its
        staged stores' drain."""
        prefetch = len(self.lines)
        if tc.tma:
            # Under a cross-tile prefetch only the CTA's first tile issues
            # its own root group: its predecessor issued every later tile's
            # (``emit_next_tile_root_group``).
            with (
                self.nest(self.lead()),
                self.nest(f"if {_PRIMS}.elect_sync():"),
                self.nest("if md_tn == 0:") if self.cross_tile else _NoNest(),
            ):
                for spec in tc.tma:
                    self.emit(f"{_PRIMS}.prefetch_tensormap({spec.param}.get_ptr())")
                if tc.staged_tx.get(-1) and self.root_group_after_loop is None:
                    self.emit_tma_group(
                        [
                            *tc.staged_tiles.get(-1, ()),
                            *(
                                tile
                                for tile in tc.aux_tiles.get(-1, ())
                                if tile.tma is not None
                            ),
                        ],
                        {},
                        self.sf_name(-1),
                        tc.staged_tx[-1],
                        "0",
                    )
        self.root_prefetch = (prefetch, len(self.lines))
        if not any(isinstance(step, Loop) for step in program.body):
            # No loop to hide the staging under: ahead of the root block.
            self.emit_side_stage()
        self.emit(self.sync)
        self.emit_region(program.body, -1)
        if self.drains:
            self.emit(self.sync)
            self.flush_drains()

    def instr_desc(self, dot: Dot, rows: int) -> str:
        """The tcgen05 instruction descriptor of ``dot`` at ``rows`` rows
        (its own operand dtype and shared-tile majorness)."""
        dtype = _OPERAND_DTYPE_NAMES[dot.a.dtype]
        return (
            f"{_PRIMS}.Tcgen05InstrDesc.build(c_dtype=cutlass.Float32, "
            f"a_dtype={dtype}, b_dtype={dtype}, n_dim={self.plan.size(dot.cols)}, "
            f"m_dim={rows}, a_major={int(not self.k_major(dot.a))}, "
            f"b_major={int(not self.k_major(dot.b))})"
        )

    def hoist_tensor_memory_release(self, release: Sequence[str]) -> bool:
        """Move warp 0's release of the tensor memory (``release``: its
        lines) from the kernel's end to the last fixup round's barrier
        (``fixup_release``), where every warp is about to pause for its
        peers' records: 260 cycles of warp 0 that the round hides.  Returns
        whether it moved.  (The issuing warp, ``lead()``, is warp 0 in every
        program with a round: ``region_live_rows``, which moves the issue to
        the last warp, admits no program with a split axis.)

        It moves when the round runs once per launch (no loop around it; a
        persistent launch has no split today) and nothing behind its barrier
        touches tensor memory -- a row epilogue that keeps the tile's
        fragment in registers; a streamed one reads the columns again for
        its stores.  The threads fence their tensor-memory reads ahead of
        the barrier, warp 0 releases behind it, and a second barrier starts
        every warp's pause together.  The pair split keeps the release at
        the kernel's end: its two CTAs, of two row tiles, free their shared
        allocation behind each other's arrival (``md_dlb``), and a wait for
        the other row tile's CTA does not belong in front of this round's
        reads.  So does a program with a root guard, a runtime-range loop or
        a row-mapped tile (``MmaDagProgram.region_forms``): the round stands
        inside the guard's block, which a CTA whose predicate is false
        skips, and every CTA releases."""
        if self.fixup_release is None or self.persistent or self.pair:
            return False
        if self.program.region_forms:
            return False
        index, indent, sync = self.fixup_release
        lines = self.lines
        assert lines[index] == f"{indent}{sync}"
        # The blocks around the barrier: plain guards down to the top level.
        depth = len(indent)
        for line in reversed(lines[:index]):
            body = line.lstrip()
            if len(line) - len(body) < depth:
                depth = len(line) - len(body)
                if body.startswith(("for ", "while ")):
                    return False
        fence = f"{_PRIMS}.tcgen05_fence("
        if any(
            ("tcgen05_" in line and fence not in line) or "TMEM_SPACE" in line
            for line in lines[index:]
        ):
            return False
        self.lines = [
            *lines[:index],
            f"{indent}{fence}{_PRIMS}.Tcgen05Fence.BEFORE_THREAD_SYNC)",
            lines[index],
            f"{indent}{self.lead()}",
            *(f"{indent}    {line}" for line in release),
            f"{indent}{sync}",
            *lines[index + 1 :],
        ]
        return True

    def hoist_ring_prologue(self, entry: int, prefetch: tuple[int, int]) -> None:
        """Move the tensor-map prefetch and the first K loop's ring prologue
        (``early_prologue_loop``) to line ``entry``, behind the barrier
        setup: warp 0 waits for the previous kernel there itself (every
        thread still does where the wait stood), names the loop's ring
        count, and thread 0 issues.  Both blocks read the launch's
        coordinates and the barriers alone, and thread 0 is the thread that
        initialized those barriers."""
        assert self.early_prologue is not None
        index = self.early_prologue_loop()
        assert index is not None
        (first, last), (start, end) = prefetch, self.early_prologue
        lines = self.lines
        assert self.lead_warp == 0
        header = f"{self.indent}{self.lead()}"
        elect = f"{self.indent}    if {_PRIMS}.elect_sync():"
        body = f"{self.indent}        "
        # (No line was inserted ahead of the blocks since they were emitted:
        # the loops' hoist points all lie behind the prologue.)
        assert entry <= first < last <= start < end
        moved = []
        for block in (lines[first:last], lines[start:end]):
            # Each block is warp 0's elected thread's where it was emitted,
            # behind a CTA barrier. Here it stands right behind thread 0's
            # barrier inits, whose writes another thread sees only behind a
            # CTA-wide sync (the init fence is a per-thread no-op), and which
            # lane an election takes is not specified: thread 0 issues.
            assert block[0] == header and block[1] == elect, block[:2]
            assert all(line.startswith(body) for line in block[2:])
            moved.append(f"{self.indent}if md_tidx == 0:")
            moved += [f"{self.indent}    {line[len(body) :]}" for line in block[2:]]
        head = [f"{self.indent}{self.counter(index)} = cutlass.Int32(0)"]
        if self.pdl:
            # Thread 0's blocks stand in the block of warp 0's wait: the check
            # that a kernel's waits cover its global reads follows the paths
            # of the statements (``pdl_coverage.waits_cover_global_reads``).
            head += [header, f"{self.indent}    cute.arch.griddepcontrol_wait()"]
            moved = [f"    {line}" for line in moved]
        self.lines = (
            lines[:entry]
            + head
            + moved
            + lines[entry:first]
            + lines[last:start]
            + lines[end:]
        )

    def emit_instr_descs(self) -> None:
        """The tcgen05 instruction descriptor of every dot."""
        for dot in self.program.dots:
            index = self.dot_index[dot.node]
            # (The pair split's MMA spans both CTAs' rows.)
            rows = self.plan.size(dot.rows) * (2 if self.pair else 1)
            self.emit(f"md_idesc{index} = {self.instr_desc(dot, rows)}")


__all__ = [
    "EPILOGUE_BARRIER_ID",
    "aux_shared_operand",
    "aux_tile_loads",
    "hoisted_exchange_loop",
    "plan_tcgen05_regions",
    "region_aux_skip",
    "region_config_reason",
    "region_facts",
    "region_items",
    "region_layout",
    "region_live_slots",
    "region_program_reason",
    "region_smem_bytes",
    "region_tmem_columns",
    "register_carries",
    "register_carry_facts",
    "root_segments",
]
