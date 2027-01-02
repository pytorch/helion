"""The ``cute_mma_dag="tcgen05"`` compute mode: MMA dataflow programs on
Blackwell's fifth-generation tensor cores.

The matcher, the typed IR, the operand routes and the autotuner plumbing are
the warp mode's (``cute_mma_dag.py``); this module owns the tcgen05 admission
facts, the per-config legality, the plan and the emitter.  Program of one CTA
(``32 * warps`` threads, warps 0-3 the TMEM *epilogue* warps -- one TMEM lane
quadrant each -- and, with eight warps, warps 4-7 the *store* warps; ``S``
ring slots)::

    mbarriers: full[S] (ring TMA transactions), acc_ready (loop commits),
        efull (the epilogue operand tiles' TMA), eacc (epilogue commits)
    TMEM: every fragment slot (the carries, the epilogue dot results) at its
        own 32-column-aligned offset (warp 0 allocates / deallocates)
    carries <- zeros | the seed tiles (tcgen05.st from per-row register loads)
    warp 0: TMA the loop operand tiles of the first S - 1 iterations (one
        arrive.expect_tx per slot) and the epilogue operand tiles (efull)
    for i in loop:
        wait acc_ready(i - 1): the carries hold the state at loop entry
        operands TMA cannot fetch: cooperative passes into the slot's UMMA
            layout (sync), or in-place rewrites of the landed tile (inplace /
            convert) by every thread, fp32 math on the unpacked elements with
            one rounding in the pack, then fence.proxy.async
        epilogue warps: tcgen05.ld the carry rows (64 columns at a time) ->
            snapshot stores (bf16 / f16 / fp32 pairs into the double-buffered
            staging tile, or straight to global), rescales (Scalar / row Vec /
            col Vec through Inductor's pointwise lowering) -> tcgen05.st
        tcgen05.fence::before_thread_sync; CTA barrier
        warp 0: wait full[i % S]; for every loop dot in program order the K
            / 16 tcgen05.mma over the UMMA smem descriptors (SW32 / SW64 /
            SW128, slabs of one swizzle atom width); one tcgen05.commit ->
            acc_ready; TMA iteration i + S - 1 into the slot MMA(i - 1) read
        store warps (or the epilogue warps): staging tile -> 16-byte global
            packets, overlapping the MMA and the next iteration's loads
    wait acc_ready(last)
    epilogue: wait efull, passes of the epilogue operand tiles; fragment
        operands: tcgen05.ld the finished accumulator -> the pointwise chain
        (mask / scale / cast) per element -> packed pairs into a UMMA
        exchange tile (fence.proxy.async), read K-major or MN-major (a
        transposed use) by the epilogue dots; accumulator rescales / copies
        through tcgen05.ld -> tcgen05.st; CTA barrier; warp 0 issues the
        epilogue dots in program order (a dot that consumes an earlier
        epilogue dot's result waits for its commit first), one commit ->
        eacc; the epilogue stores: tcgen05.ld -> the store's pointwise
        chain -> staging tile -> 16-byte global packets
    CTA barrier; warp 0: tcgen05.dealloc

Phase bits: ``full[s]`` completes once per use of slot ``s``, so iteration
``i`` waits parity ``((i - begin) // S) & 1``; ``acc_ready`` completes once
per iteration, so the carries of iteration ``i`` wait parity ``(i - begin -
1) & 1``; ``eacc`` completes once per epilogue commit, waited in order.  A
ring slot is refilled only after the MMA that read it committed (that commit
is the acc_ready the refilling iteration waited for), and the loop staging
buffer of parity ``p`` is rewritten only after the CTA barrier that follows
its drain.

Admission (fail closed: the knob value is ``InvalidConfig`` / the mode is
absent from the search surface): sm100 / sm103, bf16 / f16 operands, fp32
fragments, loop dots over load operands, epilogue dots over load or fragment
operands, stores of fragment values; per fragment slot M in {64, 128} and N
a multiple of 8 up to 256, at most 512 TMEM columns over all slots, K a
multiple of 16, operand and exchange tiles with rows at most 256 and a
contiguous extent of 32 / 64 bytes or a multiple of 128 bytes (one swizzle
atom row, or whole 128-byte atoms side by side); TMA needs the direct-route
alignment proof and at most five non-unit tensor dims, otherwise the operand
takes the synchronous pass.

Four warps (the epilogue warps drain the staging tile after the MMA issue)
match or beat eight on the s2 state kernels; the pass sits in the chain
because rewriting the next slot from the store warps measured slower.
"""

from __future__ import annotations

import contextlib
import dataclasses
import itertools
import operator
import re
from typing import TYPE_CHECKING
from typing import cast

import torch

from ..compile_environment import CompileEnvironment
from .cute_mma_dag import AXIS_LEAD
from .cute_mma_dag import AXIS_LOOP
from .cute_mma_dag import AXIS_RDIM
from .cute_mma_dag import AXIS_ROOT
from .cute_mma_dag import MMA_DAG_CLUSTER_KEY
from .cute_mma_dag import MMA_DAG_DERIVED_EXCHANGE
from .cute_mma_dag import MMA_DAG_DERIVED_PASS
from .cute_mma_dag import MMA_DAG_EPILOGUE_CHAIN
from .cute_mma_dag import MMA_DAG_EPILOGUE_KEY
from .cute_mma_dag import MMA_DAG_EPILOGUE_ROW
from .cute_mma_dag import MMA_DAG_EPILOGUE_SPLIT
from .cute_mma_dag import MMA_DAG_EXCHANGE_AUTO
from .cute_mma_dag import MMA_DAG_K_STEP
from .cute_mma_dag import MMA_DAG_KEY
from .cute_mma_dag import MMA_DAG_LOADS_TMA
from .cute_mma_dag import MMA_DAG_LOOKAHEAD_KEY
from .cute_mma_dag import MMA_DAG_LOOKAHEAD_OFF
from .cute_mma_dag import MMA_DAG_LOOKAHEAD_ON
from .cute_mma_dag import MMA_DAG_PASS_WARPS_KEY
from .cute_mma_dag import MMA_DAG_PASS_WARPS_MMA
from .cute_mma_dag import MMA_DAG_PASS_WARPS_OFF
from .cute_mma_dag import MMA_DAG_SPLIT_GRID
from .cute_mma_dag import MMA_DAG_SPLIT_KEY
from .cute_mma_dag import MMA_DAG_SPLIT_PAIR
from .cute_mma_dag import MMA_DAG_STAGE_CHOICES
from .cute_mma_dag import MMA_DAG_STAGES_KEY
from .cute_mma_dag import MMA_DAG_STORE_STAGED
from .cute_mma_dag import MMA_DAG_TCGEN05
from .cute_mma_dag import MMA_DAG_WARPS_KEY
from .cute_mma_dag import ROUTE_CONVERT
from .cute_mma_dag import ROUTE_DERIVED
from .cute_mma_dag import ROUTE_DIRECT
from .cute_mma_dag import ROUTE_EXCHANGE
from .cute_mma_dag import ROUTE_INPLACE
from .cute_mma_dag import ROUTE_SYNC
from .cute_mma_dag import Access
from .cute_mma_dag import Axis
from .cute_mma_dag import AxisFacts
from .cute_mma_dag import CuteMmaDagFacts
from .cute_mma_dag import Derived
from .cute_mma_dag import Dot
from .cute_mma_dag import MmaDagPlan
from .cute_mma_dag import MmaDagProgram
from .cute_mma_dag import Operand
from .cute_mma_dag import Reason
from .cute_mma_dag import Store
from .cute_mma_dag import _decline
from .cute_mma_dag import _is_call
from .cute_mma_dag import _is_dot
from .cute_mma_dag import _is_swap_permute
from .cute_mma_dag import _static_int
from .cute_mma_dag import _storage
from .cute_mma_dag import added_dims
from .cute_mma_dag import async_tile_reason
from .cute_mma_dag import mma_dag_ctas_per_sm
from .cute_mma_dag import padded_fragment_rows
from .cute_mma_dag import staged_store_reason
from .cute_mma_dag import tensor_memory_folded_pass_reason
from .cute_mma_dag_codegen import emit_mma_dag_module_statements
from .cute_mma_dag_codegen import mma_dag_alias_plan
from .cute_mma_dag_emitter_base import _RUNTIME
from .cute_mma_dag_emitter_base import PAIR_PACKS
from .cute_mma_dag_emitter_base import SCALAR_STORES
from .cute_mma_dag_emitter_base import TMA_KIND
from .cute_mma_dag_emitter_base import Coords
from .cute_mma_dag_emitter_base import MmaDagEmitterBase
from .cute_mma_dag_emitter_base import _Evaluator
from .cute_mma_dag_emitter_base import _Hoist
from .cute_mma_dag_emitter_base import _shape
from .cute_mma_dag_emitter_base import _TmaMap
from .cute_mma_dag_emitter_base import tma_wrapper_plan
from .cute_warp_mma_gemm import _swizzled_chunk
from .matmul_utils import strip_new_vars
from .mma_support import cute_fp32_dot_uses_3xtf32
from .state import cute_codegen_state
from .tcgen05_constants import TCGEN05_MAX_TMEM_COLS

if TYPE_CHECKING:
    from collections.abc import Iterable
    from collections.abc import Iterator
    from collections.abc import Mapping
    from collections.abc import Sequence

    from torch.fx.node import Node

    from ..generate_ast import GenerateAST
    from .cute_mma_dag import RowLimit
    from .cute_mma_dag_tcgen05_vertical import VerticalChainFacts

TCGEN05_WARP_CHOICES: tuple[int, ...] = (4, 8)
TCGEN05_EPILOGUE_WARPS = 4
# ``cute_mma_dag_epilogue='split'``: the region programs' epilogue on eight
# warps, warp w + 4 taking the other half of warp w's rows' columns (the two
# reach the same tensor-memory lanes).
TCGEN05_SPLIT_WARPS = 8
# Columns of a fragment one thread holds at least under the split: the
# packet loops over exchange, staging and aux tiles move 16 bytes (eight
# 16-bit elements) per step.
TCGEN05_SPLIT_MIN_COLS = 8
# The epilogue warps' own barrier while the pass warps run their loop.
EPILOGUE_WARPS_BARRIER = (
    f"cute.arch.barrier(barrier_id=1, number_of_threads={32 * TCGEN05_EPILOGUE_WARPS})"
)
# The pass threads' own barrier under ``cute_mma_dag_pass_warps='mma'`` (an
# in-place convert pass reads every packet before any thread rewrites the
# tile; the MMA warp is in its own loop, or predicated off the passes, so
# the CTA barrier would hang).
PASS_BARRIER_ID = 2
TCGEN05_M_CHOICES: tuple[int, ...] = (64, 128)
TCGEN05_MAX_N = 256
TCGEN05_MAX_ROWS = 256

# fp32 columns per thread a derived value may hold in registers (its input
# rows and its own) while it is evaluated.
TCGEN05_MAX_DERIVED_COLS = 192
# TMEM allocation granularity: slot offsets keep it.
TCGEN05_SLOT_ALIGN = 32
# Four warps (the epilogue warps drain the staging tile themselves) match or
# beat eight at s2: fwd 104.5 vs 104.6 us, bwd 189.6 vs 222 us device time.
TCGEN05_DEFAULT_WARPS = 4
TCGEN05_SEED_WARPS: tuple[int, ...] = (4, 8)
TCGEN05_DEFAULT_STAGES = 8
TCGEN05_SEED_STAGES: tuple[int, ...] = (8, 4)
# Grid loops whose tiles fit neither eight nor four stages seed two.
TCGEN05_FALLBACK_STAGES: tuple[int, ...] = (2,)
TCGEN05_TILE_LADDER: tuple[int, ...] = (64, 128)
TCGEN05_N_LADDER: tuple[int, ...] = (64, 128, 32, 16)
# Columns per tcgen05.ld / st (64 fp32 registers per thread).
TCGEN05_LD_COLS = 64
# Bytes of one operand row per MMA K step (K = 16 for 16-bit, 8 for tf32).
TCGEN05_K_STEP_BYTES = 32
# Side loads (decay scalars / rows) carried one iteration ahead in registers.
TCGEN05_MAX_PREFETCH = 16
# Full packet rounds of an operand pass loaded ahead of their rewrites
# (four 32-bit words each held live).
TCGEN05_PASS_ROUNDS = 8
# Registers (entries plus the vector elements they read) an iteration-ahead
# table set may take per thread; beyond it the values stay inline.
TCGEN05_MAX_TABLE_REGS = 96
# The epilogue's per-column side loads (one register per column of the
# thread's half-row, carried through the loop) go out ahead of the drain only
# when the half-row has at most this many columns.
TCGEN05_EPILOGUE_PREFETCH_COLS = 32
# One swizzle atom row: the widest swizzle (SW128) spans 128 bytes.
ATOM_MAX_BYTES = 128
# Region programs rank their seeds by innermost-loop iterations per resident
# CTA: every iteration is a commit round trip the CTA waits through, and up
# to three resident CTAs overlap their chains (beyond three the SM is busy
# already).  B200, device us at s2 / s1: dk [64] s2 (2 iterations at two
# per SM) 150 / 49 against [32] s2 (4 at three) 152 / 51; wy_dL [64, 32, 128]
# s3 (7 at three) 261 / 78 against [32, 32, 128] s3 (9 at three) 289 / 80 and
# [64, 64, 128] s2 (5 at two) 333 / 92; gated dqkw [128, 32, 32, 64, 128] s3
# (19 at two) 690 / 186 against [128, 32, 16, 64, 128] s2 (35 at three) 717 /
# 193.
TCGEN05_REGION_SEED_CTAS = 3
# ... and up to four for a program with a chain loop (a loop without a tile
# axis), whose commit round trips only the co-resident CTAs overlap.
TCGEN05_CHAIN_SEED_CTAS = 4
SLAB_ALIGNMENT = 1024
TMA_MAX_RANK = 5
# Tensor maps the launcher passes to one kernel.
TMA_MAX_MAPS = 16
# Elements of a TMA box along one dim.
TMA_MAX_BOX = 256
# The thread issuing the TMA stores (bulk groups are tracked per thread):
# warp 0's first lane, between the batch's MMAs and its commit -- ahead of
# the MMAs the issue delayed them by ~15 us at s2 on the delta chains, and
# the wait for the previous iteration's groups must precede the commit the
# other threads wait for before reusing a staging buffer.
TMA_STORE_THREAD = 0
_SWIZZLE_BY_ROW_BYTES = {32: "s32b", 64: "s64b", 128: "s128b"}
# The 32-bit MN-major UMMA layout: 128-byte rows whose 32-byte units XOR with
# the row mod 4 (``Swizzle<2,5,2>``); the descriptor's stride byte offset is
# the four-row swizzle period.
ATOM_32B_SWIZZLE = "s128b_atom_32b"
_DESC_SWIZZLE = {
    "s32b": "SWIZZLE_32B",
    "s64b": "SWIZZLE_64B",
    "s128b": "SWIZZLE_128B",
    ATOM_32B_SWIZZLE: "SWIZZLE_128B_ATOM_32B",
}
_RT = "_helion_mma_dag_tc"
# The fixup split's workspace parameter (``helion_mma_dag_fixup``).
FIXUP_WORKSPACE_PARAM = "md_ws"
# Side vectors read in 16-byte packets by the region renderer's epilogue.
_PACKET_DTYPES = (torch.float16, torch.bfloat16, torch.float32)
_STATIC_COLUMN = re.compile(r"^(?:\((md_cb\d+) \+ )?(\d+)\)?$")
_PRIMS = f"{_RT}.prims"
_PREAMBLE = f"import helion._compiler.cute._mma_dag_tcgen05_runtime as {_RT}\n"
REGION_LOOP = "loop"
REGION_EPILOGUE = "epilogue"
REGION_EXCHANGE = "exchange"


# ---------------------------------------------------------------------------
# Facts (config-free) and per-config legality
# ---------------------------------------------------------------------------


@dataclasses.dataclass(frozen=True)
class Tcgen05TileFacts:
    """One unique operand tile: the axis indices of its shared tile (rows =
    the non-contiguous dim), the element sizes and the region it serves.
    Whether TMA fetches the source is the planner's route (the bound pointer
    alignment is not known here)."""

    rows: int
    cols: int
    elem_bytes: int
    source_bytes: int
    region: str
    # The tensor core reads the tile MN-major (its K along the rows) -- by
    # some reader of the shared tile (region programs: ``tile_mn_major``).
    mn_major: bool = False
    # A per-element pass rewrites the tile (a pointwise chain or a dtype
    # change between the source and the operand).
    passed: bool = False
    # A folded tile whose leading parts are tensor-map boxes of their own
    # (a page of ``key_cache[page_ids, ...]``): the rows of one box, or the
    # boxes of the tile, whichever is the same under every config (0: the
    # other one; both 0: the tile is one box).  ``region_config_reason``
    # holds the boxes to whole swizzle periods.
    box_rows: int = 0
    boxes: int = 0


@dataclasses.dataclass(frozen=True)
class Tcgen05ExchangeFacts:
    """A fragment read as a dot operand through a shared exchange tile: its
    slot's (rows, cols) axis indices, the operand element size and the
    region (a loop operand's tile is rewritten every iteration)."""

    slot: int
    rows: int
    cols: int
    elem_bytes: int
    region: str = "epilogue"
    mn_major: bool = False


@dataclasses.dataclass(frozen=True)
class RegisterCarryFacts:
    """A loop carry that may live in the epilogue warps' registers instead
    of tensor memory (``cute_mma_dag_tcgen05_regions.register_carries``):
    its slot and, per derived value of its loop that does not read it, the
    column axes live while that value is evaluated (its inputs' rows, its
    own and this carry's).  The carry is resident at a config when every
    such live set fits the derived-value register budget
    (``resident_slots``); otherwise it keeps its tensor-memory columns."""

    slot: int
    live: tuple[tuple[int, ...], ...]
    # The same live sets as (rows, cols) axis pairs: the split epilogue's
    # budget counts the columns one thread holds of each (``live`` counts
    # whole rows, the row layout's budget).
    live_frags: tuple[tuple[tuple[int, int], ...], ...] = ()


@dataclasses.dataclass(frozen=True)
class StreamedLoopFacts:
    """A region program's loop the streamed ring schedule may render
    (``cute_mma_dag_tcgen05_regions.streamed_loop_candidates``): its index,
    the fragment slots its batch accumulates into, its load operands taking
    a pass (a dtype conversion or pointwise rewrite of the staged tile) and
    its pass-chain operands (written by the derived pass under
    ``cute_mma_dag_derived='pass'``; exchange tiles otherwise, which keep
    the loop off the streamed schedule), and whether its operand tiles lie
    one tile apart a trip in their tensors
    (``cute_mma_dag_tcgen05_regions.streamed_loop_contiguous``)."""

    loop: int
    slots: tuple[int, ...]
    passes: int
    chains: int
    contiguous: bool = True


@dataclasses.dataclass(frozen=True)
class Tcgen05Facts:
    tiles: tuple[Tcgen05TileFacts, ...]
    exchanges: tuple[Tcgen05ExchangeFacts, ...]
    # (slot, element size) of the loop snapshots (two staging buffers each)
    # and of the epilogue stores (one staging tile at a time).
    loop_stores: tuple[tuple[int, int], ...]
    epilogue_stores: tuple[tuple[int, int], ...]
    # Column axis indices of the fragments each derived value reads plus its
    # own: one row of each sits in registers while it is evaluated.
    derived_cols: tuple[tuple[int, ...], ...] = ()
    # The loop body is emitted in program order (with its step barrier).
    general_loop: bool = False
    # Region programs (``cute_mma_dag_tcgen05_regions``): the shared-memory
    # items, the TMEM-resident slots, the ring loops and the regions with
    # staged tiles.
    regions: bool = False
    items: tuple[Tcgen05SmemItem, ...] = ()
    tmem_slots: tuple[int, ...] = ()
    # Region programs: the carries that live in registers at the configs
    # whose register budget admits them (``resident_slots``).
    register_carries: tuple[RegisterCarryFacts, ...] = ()
    # Slot pairs that may not share TMEM columns beyond the live groups (a
    # dot and the accumulator it copies, the batch reorder's pairs).
    tmem_conflicts: tuple[tuple[int, int], ...] = ()
    # (output slot, carry slot) of the loop outputs computed in another
    # slot: the output takes the carry's columns when the two never
    # conflict, and the end-of-iteration copy vanishes.
    tmem_aliases: tuple[tuple[int, int], ...] = ()
    # Region programs: operand tiles rewritten by a per-packet pass (a
    # dtype conversion or a pointwise chain) -- the work that spreads over
    # every warp; the rest of the render runs on the four epilogue warps.
    pass_tiles: int = 0
    # Some dot runs on fp32 (tf32) operands.
    tf32: bool = False
    ring_loops: int = 0
    # Region programs: the ring loops the streamed schedule may render
    # (``cute_mma_dag_tcgen05_regions.streamed_loop_candidates``); each
    # takes one more mbarrier per ring slot.
    streamed_loops: int = 0
    # Region programs: the streamed candidates themselves (the subject of
    # ``cute_mma_dag_pass_warps='mma'``: one with an operand pass).
    streamed: tuple[StreamedLoopFacts, ...] = ()
    staged_regions: int = 0
    # Derived values' tile inputs that may ride a loop ring (the
    # ``cute_mma_dag_loads`` knob has a subject).
    aux_items: int = 0
    # Region programs: the fragment slots the root epilogue stores when no
    # root derived value is materialized (the subject of
    # ``cute_mma_dag_epilogue``: a row wider than one 64-column load is
    # streamed chunk by chunk under the knob).
    root_store_slots: tuple[int, ...] = ()
    # Region programs: the live groups with the region emitter's exchange
    # points (a root fragment's exchange tile is written once ahead of the
    # loop reading it), for the TMEM layout; None: the planner's.
    live_groups: tuple[tuple[int, ...], ...] | None = None
    # ``derived_cols`` as (rows, cols) axis pairs: the split epilogue's
    # budget counts the columns one thread holds of each fragment.
    derived_frags: tuple[tuple[tuple[int, int], ...], ...] = ()
    # Region programs whose epilogue never needs whole rows (no fragment
    # reduction, no vector), or whose rows' halves meet in the split's
    # exchange round: ``cute_mma_dag_epilogue='split'`` has a subject.
    split_epilogue: bool = False
    # ... the latter (``region_split_exchange``): the split epilogue runs
    # only on the fixup grid, whose rounds carry the halves' partials.
    split_exchange: bool = False
    # Region programs that reduce a fragment's rows along the axis a split
    # may take (``region_split_rounds``): the CTAs of a split exchange their
    # row partials in rounds.
    split_rounds: bool = False
    # Region programs that load a side vector along a fragment's columns
    # (``region_side_vectors``): ``cute_mma_dag_side`` has a subject.
    side_vectors: bool = False
    # Region programs whose one ring loop is a fresh dot and the derived
    # values over it (``region_lookahead``): the loop and the dot's slot
    # ``cute_mma_dag_lookahead='on'`` runs one iteration ahead (-1: none).
    lookahead_loop: int = -1
    lookahead_slot: int = -1
    # Region programs: the ring loops whose leading fresh dot
    # ``cute_mma_dag_lookahead='on'`` issues with the previous iteration's
    # last batch (``cute_mma_dag_tcgen05_regions.region_ahead_loops``: an
    # online-softmax loop, whose reductions keep it off the schedule above).
    ahead_loops: tuple[int, ...] = ()
    # Region programs: the fp32 A operands the tensor core may read from
    # tensor memory and the ``X @ X`` dots exchanging one tile for both
    # operands (``cute_mma_dag_exchange='auto'`` has a subject;
    # ``cute_mma_dag_tcgen05_regions.tmem_a_candidates`` /
    # ``shared_operand_dots``).
    tmem_operands: int = 0
    # Region programs: why the program cannot run as a persistent launch
    # (``cute_mma_dag_persistent``; None: it can, given the shared memory
    # of the persistent layout and a program-order schedule).
    persistent_reason: str | None = None
    # Proved multi-layer vertical GEMM chain facts (``cute_mma_dag_tcgen05_vertical``).
    vertical_chain: VerticalChainFacts | None = None
    # Region programs the pair split can lower (``cute_mma_dag_split =
    # "pair"``, ``cute_mma_dag_tcgen05_regions.region_pair``): the index in
    # ``items`` of the B ring tile, of which a CTA of the pair stages half
    # the columns (``pair_items``); -1: no subject.
    pair_item: int = -1
    # Whether TMA can stage both tiles of that dot for the bound tensors
    # (``cute_mma_dag_tcgen05_regions.pair_operands_direct``).  The search
    # surface does not read it: two binds of one kernel that differ in an
    # operand's alignment keep one config space
    # (``ConfigSpec.structural_fingerprint``); the normalization and the
    # seeds do (``cute_mma_dag.pair_bind_reason``).
    pair_direct: bool = True


@dataclasses.dataclass(frozen=True)
class Tcgen05SmemItem:
    """A shared-memory item of a region program: an operand tile (``copies``
    0: one per ring stage), the raw source tile beside a converted operand,
    an exchange tile, a staging buffer or the vector scratch; ``rows`` /
    ``cols`` are axis indices."""

    kind: str
    frame: int
    rows: int
    cols: int
    elem_bytes: int
    copies: int
    # Root items live within one root segment (the k-th run of root steps
    # between the loops; 0 is the prologue for a raw tile settled there)
    # overlay the loop frames, which are dead then (-1: live across loops).
    segment: int = -1
    # An exchange item of a pass chain root: under ``cute_mma_dag_derived
    # ='pass'`` it is a ring tile of its loop instead (``derived_items``).
    pass_ring: bool = False
    # An aux item a pass chain's derived pass reads: never left out of the
    # layout under ``pass`` (``region_aux_skip``), the pass needs it staged.
    pass_source: bool = False
    # The B ring tile under the pair split: a CTA stages half of its
    # columns (``pair_items``; the pair's other CTA holds the other half).
    halved: bool = False


def derived_items(
    items: Sequence[Tcgen05SmemItem], derived: str
) -> tuple[Tcgen05SmemItem, ...]:
    """The region items under the ``cute_mma_dag_derived`` route
    ``derived``: a pass chain's exchange tile becomes a ring tile of its
    loop frame (one slot per stage, no segment phase) under ``pass``."""
    if derived == MMA_DAG_DERIVED_EXCHANGE:
        return tuple(items)
    return tuple(
        dataclasses.replace(item, kind="tile", copies=0, segment=-1)
        if item.pass_ring
        else item
        for item in items
    )


def pair_items(
    items: Sequence[Tcgen05SmemItem], pair_item: int
) -> tuple[Tcgen05SmemItem, ...]:
    """The region items under the pair split (``cute_mma_dag_split =
    "pair"``): the B ring tile at ``pair_item`` holds half of its columns
    per CTA (the two CTAs of a pair read each other's half through the
    ``cta_group::2`` MMA)."""
    assert 0 <= pair_item < len(items)
    return tuple(
        dataclasses.replace(item, halved=True) if index == pair_item else item
        for index, item in enumerate(items)
    )


def _tma_dims(access: Access) -> tuple[int, ...]:
    """The tensor dims of ``access`` in TMA order (innermost first), unit
    dims dropped.  A dim is a unit dim when it is provably 1
    (``_static_int``, which installs no guard): reading a runtime size (a
    dynamic-shape kernel's M) as an int would guard the binding on its
    hint."""
    dims = [d for d, size in enumerate(access.fake.shape) if _static_int(size) != 1]
    dims.sort(key=lambda d: access.strides[d])
    return tuple(dims)


def fits_tensor_map(access: Access) -> bool:
    """Whether a tensor map can describe ``access``.

    A map has at most ``TMA_MAX_RANK`` dims and takes the innermost one of
    ``_tma_dims`` as contiguous. The rows of ``b = row.expand(384, -1)`` have
    stride 0 and sort ahead of its columns, so the copies would fetch b[1]
    from the bytes behind ``row``. The windows of ``x.unfold(0, 64, 1)`` have
    two dims of stride 1.
    """
    strides = [access.strides[d] for d in _tma_dims(access)]
    return len(strides) <= TMA_MAX_RANK and all(
        stride == 1 if position == 0 else stride > 1
        for position, stride in enumerate(strides)
    )


def falls_back_to_threads(route: str, load: Access, rows: int, cols: int) -> bool:
    """Whether threads have to copy a tile of ``rows`` x ``cols`` elements that ``route``
    gives to TMA: no tensor map describes the source, or a box cannot hold the tile.

    A tile that threads convert is loaded by one box. The others take one for each 128
    bytes of their rows, so a box holds these however long the rows are."""
    if route == ROUTE_SYNC:
        return False
    return not fits_tensor_map(load) or (
        route == ROUTE_CONVERT and max(rows, cols) > TMA_MAX_BOX
    )


def operand_k_major(operand: Operand) -> bool:
    """Whether the operand's K dim runs along its shared tile's columns."""
    return not operand.trans


def _whole_packets(env: CompileEnvironment, operand: Operand) -> bool:
    """Whether 16-byte packets copied as they are make the tile of ``operand``
    (``Tcgen05MmaDagEmitter.emit_packet_pass``) and of every other reader of its
    load: products alone read it, unconverted, in 16-bit elements (an fp32 tile
    takes a tensor-map box)."""
    load = operand.load
    assert load is not None
    readers, products = [load.node], True
    while readers and products:
        for user in readers.pop().users:
            if _is_swap_permute(user):
                readers.append(user)
            else:
                products = products and _is_dot(user)
    return (
        products
        and operand.dtype in (torch.bfloat16, torch.float16)
        and async_tile_reason(env, load, operand.cols_pos) is None
    )


def tcgen05_facts(program: MmaDagProgram) -> Tcgen05Facts | None:
    """The tcgen05 admission facts of ``program`` (None: not admitted on this
    target or program shape)."""
    env = CompileEnvironment.current()
    target = env.config_spec.target_device_capability
    if target is None or target[0] != 10:
        return None
    if tensor_memory_folded_pass_reason(program) is not None:
        # A folded tile's row limit that a pass would drop: the planner
        # declines every config (``plan_mma_dag``), so the mode is no
        # choice of the search, its seeds or a config that names tiles alone.
        return None
    gathered = {access.node for access in program.accesses if access.gather is not None}
    if (
        gathered
        - {
            operand.load.node
            for dot in program.dots
            for operand in (dot.a, dot.b)
            if operand.load is not None
            and operand.load.node in gathered
            and _whole_packets(env, operand)
        }
        - {
            store.access.node
            for store in program.stores
            if store.region == "epilogue" and not store.swap
        }
    ):
        # Rows at computed indices are an operand's whole packets here, or the
        # rows of a result, each written by the thread that holds it.  A side value
        # at such rows, a pass over them, a store inside the loops and one of the
        # result transposed, whose columns they are, stay with the warp mode.
        return None
    if not program.loops or program.scans or program.windowed_stores:
        # A loop-less program (one GEMM over tiles staged once per CTA
        # with a fused epilogue) runs on the warp emitter: neither
        # tensor-memory renderer has been exercised without a loop whose
        # ring feeds the accumulators.  A prefix sum of a fragment is the
        # warp emitter's as well (a shuffle scan over the mma.sync layout),
        # and so is a windowed store (rows at a runtime offset under a
        # runtime limit: the TMA / staged stores here do not drop rows).
        return None
    if any(dot.a.dtype == torch.int8 for dot in program.dots) or (
        cute_fp32_dot_uses_3xtf32()
        and any(dot.a.dtype == torch.float32 for dot in program.dots)
    ):
        # The int8 dots and the 3xTF32 fp32 dots run on the warp emitter's
        # INT8 / split-TF32 mma.sync forms only.
        return None
    if program.windowed:
        # A windowed load (its tile's rows at a runtime offset, zero at and
        # past a runtime limit) is the region renderer's: its TMA box lands
        # at the offset and every read of the tile's elements by a pass is
        # masked by the limit (``_Evaluator.tile_leaf``).  The single-loop
        # emitter feeds its tiles to the MMA as they land, and so would a
        # windowed operand tile without a pass (a bf16 tile read as it is):
        # neither is admitted (``plan_tcgen05_regions`` refuses the routes
        # without a pass as well).
        if program.simple:
            return None
        for dot in program.dots:
            for operand in (dot.a, dot.b):
                load = operand.load
                if (
                    load is not None
                    and load.windows
                    and not (operand.pointwise or load.dtype != operand.dtype)
                ):
                    return None
    from .cute_mma_dag import cluster_split_axis
    from .cute_mma_dag import padded_row_axes

    fragment_rows = padded_fragment_rows(program)
    if (padded_row_axes(program) & program.tiled_axes()) - fragment_rows:
        # A padded row (a K of 49 on a 64-wide row) stays with the warp
        # emitter, whose staging guards the elements past the extent
        # (``in_bounds``). The tensor-memory renderers keep whole tiles: their
        # synchronous pass of a [1024, 49] bf16 A (98-byte rows, which TMA
        # cannot fetch) in a loop over N tiles loads every column up to 63,
        #     md_lo = _helion_mma_dag.ldg_bf16_as_f32(md_base + cutlass.Int64(md_spr_t0_0) * 98 + cutlass.Int64(md_spc_t0_0) * 4, nc=True)
        # reading the next row's elements into columns 49-63 and, from the
        # last row, past the tensor.  The padded rows the config sizes (the
        # query rows of a head group that is not a power of two) are dead
        # past their extent (``Tcgen05MmaDagEmitter.row_limits_guard``): no
        # box writes them, so they must meet no other row
        # (``padded_fragment_rows``: not a dot's K, which would sum what
        # shared memory held there).
        return None
    vector_steps = (*program.reduces, *program.vec_ops, *program.vec_stores)
    split = cluster_split_axis(program)
    if (
        not program.simple
        or gathered
        or (vector_steps and all(step.loop < 0 for step in vector_steps))
        or (split is not None and split.extent > TCGEN05_MAX_N)
        or any(step.loop < 0 for step in program.derived)
        or any(loop.varying_end for loop in program.loops)
        or any(
            carry.init_frag is not None or carry.init_value is not None
            for carry in program.carries
        )
    ):
        # The region renderer lowers the general shapes, a single-loop
        # program whose epilogue has vector values (row sums and the vector
        # ops / stores over them: a GEMM with a layer-norm epilogue) or
        # epilogue derived values the emitter below has no place for, a
        # full-slice fragment axis wider than one tcgen05 tile, which only
        # the renderer's cluster split (``cute_mma_dag_cluster``) can hold,
        # the varying-bound loops (per-CTA trip counts), and fragment- or
        # value-seeded carries (``init_frag`` / ``init_value``).  Vector values
        # inside the loop stay declined.
        from .cute_mma_dag_tcgen05_regions import region_facts

        return region_facts(program)
    if program.region_forms:
        # (``MmaDagProgram.region_forms``: this emitter implements none.)
        return None
    if any(axis.kind == AXIS_LOOP for axis in program.tile_index_loads.values()):
        # A derived value reads a loop axis's ``tile.index`` (gdn_fwd_h's
        # token mask ``t_i.index < seqlen``).  This emitter evaluates the
        # loop's derived values ahead of the loop (the table prologue) and
        # one iteration ahead inside it with the current iteration's loop
        # axis base (``axis_base``): the position would be undefined there
        # and off by one tile here.  The warp emitter evaluates them inside
        # their iteration (the region renderer, dispatched above, walks the
        # iteration it evaluates).
        return None
    # A loop output computed in another slot (a no-acc dot over the carry,
    # a rescaled accumulator whose leaf an operand reads) is copied back into
    # the carry's registers at the iteration end by the warp emitter; this
    # emitter's TMEM carry has no such copy, so the next iteration's exchange
    # and the epilogue would read the carry's columns unchanged.  (The region
    # renderer copies the output into the carry's slot: wy's Neumann chain.)
    for carry in program.carries:
        output = program.resolve(carry.output)
        if output is not carry.placeholder and program.frag_slots[output] != carry.slot:
            return None
    # The single-loop emitter packs 16-bit operands only (tf32 dots take the
    # region renderer).
    if any(
        operand.dtype not in (torch.bfloat16, torch.float16)
        for dot in program.dots
        for operand in (dot.a, dot.b)
    ):
        return None
    # What this emitter renders: the loop's dots over staged (passed /
    # exchanged) operands accumulating into TMEM carries, the carries'
    # snapshots and body stores, derived fragment values of the loop, the
    # epilogue's dots and fragment stores.  Vector values -- reductions of
    # a fragment, vector ops, vector / scalar stores -- are the region
    # renderer's; here they would be dropped (``s_out[idx, tile_d] =
    # s_in[...] + h.sum(-1) * scale`` inside the recurrence rendered
    # without the reduction, the load or the store).
    if program.reduces or program.vec_ops or program.vec_stores or program.vec_leaves:
        return None
    # This emitter's epilogue issues dots and stores only: a derived value
    # there (a pointwise value over a fragment and a 2-D tile input) would
    # be dropped, its store staging the input fragment instead.
    tiles: list[Tcgen05TileFacts] = []
    exchanges: list[Tcgen05ExchangeFacts] = []
    seen: set[tuple[object, ...]] = set()
    for dot in program.dots:
        for operand in (dot.a, dot.b):
            if operand.chain_key in seen:
                continue
            seen.add(operand.chain_key)
            if operand.kind == "load":
                load = operand.load
                assert load is not None
                tiles.append(
                    Tcgen05TileFacts(
                        rows=operand.rows.index,
                        cols=operand.cols.index,
                        elem_bytes=operand.dtype.itemsize,
                        source_bytes=load.dtype.itemsize,
                        region=dot.region,
                        mn_major=not operand_k_major(operand),
                        passed=operand.pointwise or load.dtype != operand.dtype,
                    )
                )
            else:
                assert operand.frag is not None
                slot = program.frag_slots[operand.frag]
                exchanges.append(
                    Tcgen05ExchangeFacts(
                        slot=slot,
                        rows=operand.rows.index,
                        cols=operand.cols.index,
                        elem_bytes=operand.dtype.itemsize,
                        region=dot.region,
                        mn_major=not operand_k_major(operand),
                    )
                )
    loop_stores = tuple(
        (program.frag_slots[store.frag], store.access.dtype.itemsize)
        for store in program.stores
        if store.region == "loop"
    )
    epilogue_stores = tuple(
        (program.frag_slots[store.frag], store.access.dtype.itemsize)
        for store in program.stores
        if store.region == "epilogue"
    )
    derived_cols = tuple(
        (
            *(program.slots[program.frag_slots[frag]][1].index for frag in step.frags),
            step.cols.index,
        )
        for step in program.derived
    )
    return Tcgen05Facts(
        tiles=tuple(tiles),
        exchanges=tuple(exchanges),
        loop_stores=loop_stores,
        epilogue_stores=epilogue_stores,
        derived_cols=derived_cols,
        general_loop=program_order_loop(program),
        derived_frags=derived_frag_axes(program),
    )


def derived_frag_axes(
    program: MmaDagProgram,
) -> tuple[tuple[tuple[int, int], ...], ...]:
    """Per derived value, the (rows, cols) axis indices of the fragments it
    reads plus its own (``Tcgen05Facts.derived_frags``)."""
    return tuple(
        (
            *(
                (
                    program.slots[program.frag_slots[frag]][0].index,
                    program.slots[program.frag_slots[frag]][1].index,
                )
                for frag in step.frags
            ),
            (step.rows.index, step.cols.index),
        )
        for step in program.derived
    )


def program_order_loop(program: MmaDagProgram) -> bool:
    """The loop body has steps beyond "rescale the carries, every dot, then
    the snapshots": fragments as loop operands, derived values, mid-iteration
    stores (the delta-rule state shapes) or a dot prepared (rescaled or
    copied) from a result of the same iteration (``h = dot(acc=dot(acc=h) *
    0.5)``); it is emitted as blocks in program order."""
    loop_dots = program.dots_in("loop")
    results = {dot.node for dot in loop_dots}
    return (
        bool(program.derived)
        or any(
            operand.kind == "frag" for dot in loop_dots for operand in (dot.a, dot.b)
        )
        or any(store.source == "body" for store in program.stores)
        or any(
            dot.acc_frag in results
            and (
                dot.slot != dot.acc_slot
                or (dot.acc is not None and strip_new_vars(dot.acc) is not dot.acc_frag)
            )
            for dot in loop_dots
        )
    )


def _align(value: int, alignment: int) -> int:
    return -(-value // alignment) * alignment


def tcgen05_atom_bytes(row_bytes: int) -> int | None:
    """The swizzle atom row of a UMMA tile whose rows are ``row_bytes`` wide
    (None: no canonical swizzled layout covers the row)."""
    if row_bytes in _SWIZZLE_BY_ROW_BYTES:
        return row_bytes
    if row_bytes % ATOM_MAX_BYTES == 0:
        return ATOM_MAX_BYTES
    return None


def tcgen05_tmem_cols(total: int) -> int:
    cols = 32
    while cols < total:
        cols *= 2
    return cols


def tcgen05_half_cols(rows: int, cols: int) -> bool:
    """Whether a 64-row fragment of ``cols`` columns is read with
    ``tcgen05.ld.16x32bx2``: lanes 0-15 of a warp hold the first half of
    their row's columns, lanes 16-31 the second, so every lane carries data
    (the ``32x32b`` shape leaves lanes 16-31 idle).  The half must be a
    power of two of at least one 16-byte packet."""
    half = cols // 2
    return (
        rows == 64
        and cols >= 16
        and half & (half - 1) == 0
        and half <= 2 * TCGEN05_LD_COLS
    )


def tcgen05_thread_cols(rows: int, cols: int, split: bool = False) -> int:
    """fp32 columns of a ``rows x cols`` fragment one epilogue thread holds:
    the row (the ``row`` epilogue), half of it under the split epilogue
    (its warp pair shares the row), and half again where the 64-row tile's
    lane halves split the warp's columns (``tcgen05_half_cols``)."""
    if split:
        cols //= 2
    return cols // 2 if tcgen05_half_cols(rows, cols) else cols


def tcgen05_live_cols(
    resolved: Sequence[int],
    cols: Sequence[int],
    frags: Sequence[tuple[int, int]],
    split: bool,
) -> int:
    """The register budget's count of one derived value's live set: whole
    rows (``cols``, the column axes) under the row epilogue -- its 64-row
    tiles hold half rows, a margin the measured kernels keep -- and the
    thread's columns of each (rows, cols) fragment under the split."""
    if not split:
        return sum(resolved[axis] for axis in cols)
    return sum(
        tcgen05_thread_cols(resolved[rows], resolved[columns], split=True)
        for rows, columns in frags
    )


def resident_slots(
    tc: Tcgen05Facts, resolved: Sequence[int], split: bool = False
) -> tuple[int, ...]:
    """The register carries (``Tcgen05Facts.register_carries``) resident at
    the resolved block sizes: every derived value of the carry's loop keeps
    its live rows plus the carry's within the register budget (the
    thread's columns of them under the split epilogue)."""
    resident = []
    for carry in tc.register_carries:
        # (Facts without the axis pairs keep the row accounting.)
        frags = carry.live_frags if split and carry.live_frags else None
        if all(
            tcgen05_live_cols(
                resolved,
                live,
                frags[index] if frags is not None else (),
                frags is not None,
            )
            <= TCGEN05_MAX_DERIVED_COLS
            for index, live in enumerate(carry.live)
        ):
            resident.append(carry.slot)
    return tuple(resident)


def tcgen05_slot_columns(
    facts: CuteMmaDagFacts,
    resolved: Sequence[int],
    split: bool = False,
    lookahead: bool = False,
) -> int:
    tc = facts.tcgen05
    if tc is not None and tc.regions:
        from .cute_mma_dag_tcgen05_regions import region_tmem_columns

        return region_tmem_columns(facts, resolved, split=split, lookahead=lookahead)
    """TMEM columns of all fragment slots at 32-column-aligned offsets."""
    return sum(
        _align(resolved[cols], TCGEN05_SLOT_ALIGN) for _rows, cols in facts.frags
    )


def tcgen05_stage_bytes(facts: Tcgen05Facts, resolved: Sequence[int]) -> int:
    """Shared memory of one ring slot: every loop operand tile (and the raw
    source tile of a converted operand) rounded up to the swizzle alignment."""
    return sum(
        _tile_bytes(tile, resolved)
        for tile in facts.tiles
        if tile.region == REGION_LOOP
    )


def _tile_bytes(tile: Tcgen05TileFacts, resolved: Sequence[int]) -> int:
    rows, cols = resolved[tile.rows], resolved[tile.cols]
    total = _align(rows * cols * tile.elem_bytes, SLAB_ALIGNMENT)
    if tile.source_bytes != tile.elem_bytes:
        total += _align(rows * cols * tile.source_bytes, SLAB_ALIGNMENT)
    return total


def tcgen05_fixed_bytes(
    facts: CuteMmaDagFacts, resolved: Sequence[int], staged: bool, ring_bytes: int
) -> int:
    """Shared memory beside the ring: the epilogue operand tiles, the
    exchange tiles, the loop staging buffers and the epilogue staging tile
    (which ``plan_tcgen05`` overlays on the drained ring when it fits in
    ``ring_bytes``)."""
    tc = facts.tcgen05
    assert tc is not None
    total = sum(
        _tile_bytes(tile, resolved)
        for tile in tc.tiles
        if tile.region == REGION_EPILOGUE
    )
    for exchange in tc.exchanges:
        total += _align(
            resolved[exchange.rows] * resolved[exchange.cols] * exchange.elem_bytes,
            SLAB_ALIGNMENT,
        )
    if staged:
        for slot, es in tc.loop_stores:
            rows, cols = facts.frags[slot]
            total += 2 * resolved[rows] * resolved[cols] * es
    epilogue_staging = 0
    for slot, es in tc.epilogue_stores:
        rows, cols = facts.frags[slot]
        epilogue_staging = max(epilogue_staging, resolved[rows] * resolved[cols] * es)
    if epilogue_staging <= ring_bytes:
        return total
    return total + epilogue_staging


def tcgen05_smem_bytes(
    facts: CuteMmaDagFacts,
    resolved: Sequence[int],
    stages: int,
    staged: bool,
    persistent: bool = False,
) -> int:
    """Shared memory of the tcgen05 config (``persistent``: a region
    program's persistent layout keeps its root items beside the frames;
    the single-loop layout is the same either way)."""
    tc = facts.tcgen05
    assert tc is not None
    if tc.regions:
        from .cute_mma_dag_tcgen05_regions import region_smem_bytes

        return region_smem_bytes(facts, resolved, stages, persistent=persistent)
    ring = stages * tcgen05_stage_bytes(tc, resolved)
    total = ring + tcgen05_fixed_bytes(facts, resolved, staged, ring)
    # Barriers (the program-order loop adds its step barrier) and the TMEM
    # slot.
    total += 8 * (stages + 3 + int(tc.general_loop)) + 16
    if persistent:
        staging = 0
        for slot, es in tc.epilogue_stores:
            rows, cols = facts.frags[slot]
            staging = max(staging, resolved[rows] * resolved[cols] * es)
        total += tcgen05_persistent_staging(facts, staging, ring, total)
    return total


def tcgen05_persistent_staging(
    facts: CuteMmaDagFacts, staging: int, ring_bytes: int, smem: int
) -> int:
    """The bytes a persistent launch adds for its epilogue staging tile:
    the tile overlays the drained ring's last bytes in a one-tile launch
    (and in a persistent one that cannot afford more), which holds the next
    tile's boxes over those bytes back until the staging reads are done
    (the dv kernel at (8, 8, 1024, 64, 64): a 1.2-2.4k-cycle wait at every
    later tile's start); when ``smem`` plus the tile fits the capacity, the
    tile lives beside the fixed region instead and every leading box goes
    out under the epilogue.  0: no staging tile, or it already lives
    beside the ring (larger than it), or it does not fit."""
    if not staging or staging > ring_bytes:
        return 0
    if facts.smem_capacity and smem + staging > facts.smem_capacity:
        return 0
    return staging


def tcgen05_warps_reason(warps: object) -> Reason | None:
    if type(warps) is not int or warps not in TCGEN05_WARP_CHOICES:
        return Reason(
            f"{MMA_DAG_WARPS_KEY} {warps!r} must be one of {TCGEN05_WARP_CHOICES} "
            f"for {MMA_DAG_TCGEN05}",
            MMA_DAG_WARPS_KEY,
        )
    return None


def tcgen05_config_reason(
    facts: CuteMmaDagFacts,
    resolved: Sequence[int],
    warps: int,
    stages: int,
    derived: str = MMA_DAG_DERIVED_EXCHANGE,
    epilogue: str = MMA_DAG_EPILOGUE_ROW,
    lookahead: str = MMA_DAG_LOOKAHEAD_OFF,
    persistent: bool = False,
    pass_warps: str = MMA_DAG_PASS_WARPS_OFF,
    chain_groups: int = 1,
    pair: bool = False,
) -> Reason | None:
    """Why the resolved block sizes cannot run the tcgen05 mode (None: they
    can).  The caller checked the warp / stage choices, the power-of-two and
    divisibility rules and the dot K step; ``derived`` is the
    ``cute_mma_dag_derived`` route (it sizes the region programs' items),
    ``epilogue`` the ``cute_mma_dag_epilogue`` layout (the split counts the
    thread's half rows in the derived-value register budget), ``lookahead``
    the ``cute_mma_dag_lookahead`` schedule (it doubles the ring loop's dot
    slot in tensor memory), ``persistent`` the ``cute_mma_dag_persistent``
    launch (a region program's root items then live beside the frames),
    ``pass_warps`` the ``cute_mma_dag_pass_warps`` schedule (``mma``: the
    region programs' streamed loops take ``ready`` barriers and must keep
    their accumulators in tensor memory), ``pair`` the pair split
    (``cute_mma_dag_split = "pair"``: a region program's B ring tile is half
    the slice per CTA)."""
    tc = facts.tcgen05
    if tc is None:
        return Reason(
            f"the kernel or the target does not admit {MMA_DAG_TCGEN05}", MMA_DAG_KEY
        )
    if pair and (not tc.regions or tc.pair_item < 0):
        # (A vertical chain is never the subject: ``region_pair`` takes
        # programs of one dot, so the pair split is refused here ahead of
        # the chain schedule, which reads no split.)
        return Reason(
            f"{MMA_DAG_SPLIT_KEY}={MMA_DAG_SPLIT_PAIR!r} has no subject in this "
            "program",
            MMA_DAG_SPLIT_KEY,
        )
    if epilogue == MMA_DAG_EPILOGUE_CHAIN:
        from .cute_mma_dag_tcgen05_vertical import vertical_chain_config_reason

        if persistent:
            return Reason(
                f"{MMA_DAG_EPILOGUE_KEY}={MMA_DAG_EPILOGUE_CHAIN!r} manages its "
                "own persistent loop",
                MMA_DAG_EPILOGUE_KEY,
            )
        return vertical_chain_config_reason(
            facts, resolved, warps, stages, n_groups=chain_groups
        )
    if chain_groups != 1:
        return Reason(
            f"cute_mma_dag_chain_groups={chain_groups} requires "
            f"{MMA_DAG_EPILOGUE_KEY}={MMA_DAG_EPILOGUE_CHAIN!r}"
        )
    split = epilogue == MMA_DAG_EPILOGUE_SPLIT
    if split:
        from .cute_mma_dag import mma_dag_epilogue_reason

        reason = mma_dag_epilogue_reason(facts, warps, MMA_DAG_TCGEN05)
        if reason is not None:
            return Reason(
                f"{MMA_DAG_EPILOGUE_KEY}={epilogue!r}: {reason}", MMA_DAG_EPILOGUE_KEY
            )
    ahead = lookahead == MMA_DAG_LOOKAHEAD_ON
    if ahead:
        from .cute_mma_dag import mma_dag_lookahead_reason

        reason = mma_dag_lookahead_reason(facts, stages, MMA_DAG_TCGEN05)
        if reason is not None:
            return Reason(
                f"{MMA_DAG_LOOKAHEAD_KEY}={lookahead!r}: {reason}",
                MMA_DAG_LOOKAHEAD_KEY,
            )
    if (
        facts.split_axis >= 0
        and resolved[facts.split_axis] != facts.axes[facts.split_axis].extent
        and not tc.regions
    ):
        return Reason(
            "the cluster split of a full-slice axis needs the region renderer",
            MMA_DAG_CLUSTER_KEY,
        )
    for rows, cols in facts.frags:
        bm, bn = resolved[rows], resolved[cols]
        if bm not in TCGEN05_M_CHOICES:
            return Reason(f"a tcgen05 tile needs {TCGEN05_M_CHOICES} rows, not {bm}")
        if bn % 8 or bn > TCGEN05_MAX_N:
            return Reason(
                "a tcgen05 tile needs columns in multiples of 8 up to "
                f"{TCGEN05_MAX_N}, not {bn}"
            )
        if split and tcgen05_thread_cols(bm, bn, split=True) < TCGEN05_SPLIT_MIN_COLS:
            # The exchange tiles, staging tiles and aux reads move 16-byte
            # packets of the thread's columns: eight 16-bit elements at least.
            return Reason(
                f"the split epilogue leaves a thread {tcgen05_thread_cols(bm, bn, split=True)} "
                f"columns of a {bm}x{bn} fragment (at least {TCGEN05_SPLIT_MIN_COLS})"
            )
    columns = tcgen05_slot_columns(facts, resolved, split, ahead)
    if columns > TCGEN05_MAX_TMEM_COLS:
        return Reason(
            f"the fragments need {columns} TMEM columns (limit {TCGEN05_MAX_TMEM_COLS})"
        )
    for tile in tc.tiles:
        rows, cols = resolved[tile.rows], resolved[tile.cols]
        if rows > TCGEN05_MAX_ROWS:
            return Reason(f"an operand tile of {rows} rows exceeds the TMA box")
        if tcgen05_atom_bytes(cols * tile.elem_bytes) is None:
            return Reason(
                f"an operand tile of {cols} contiguous {tile.elem_bytes}-byte "
                "elements has no swizzled UMMA layout (32 / 64 bytes or "
                "multiples of 128)"
            )
    for exchange in tc.exchanges:
        cols = resolved[exchange.cols]
        if tcgen05_atom_bytes(cols * exchange.elem_bytes) is None:
            return Reason(
                f"a fragment operand of {cols} columns has no swizzled UMMA "
                "layout (32 / 64 bytes or multiples of 128)"
            )
    for tile in tc.tiles:
        if tile.passed and tile.elem_bytes == 4 and tile.source_bytes == 4:
            return Reason("no in-place pass over fp32 (the pass rewrites 16-bit pairs)")
    for index, cols in enumerate(tc.derived_cols):
        frags = tc.derived_frags[index] if split and tc.derived_frags else ()
        live = tcgen05_live_cols(resolved, cols, frags, split and bool(frags))
        if live > TCGEN05_MAX_DERIVED_COLS:
            return Reason(
                f"a derived value holds {live} fp32 columns per thread in "
                f"registers (limit {TCGEN05_MAX_DERIVED_COLS})"
            )
    if tc.regions:
        from .cute_mma_dag_tcgen05_regions import region_config_reason

        return region_config_reason(
            facts,
            resolved,
            stages,
            derived=derived,
            split=split,
            lookahead=ahead,
            persistent=persistent,
            mma_warp=pass_warps == MMA_DAG_PASS_WARPS_MMA,
            pair=pair,
        )
    smem = tcgen05_smem_bytes(facts, resolved, stages, True)
    if facts.smem_capacity and smem > facts.smem_capacity:
        return Reason(
            f"{stages} tcgen05 stages need {smem} B of shared memory "
            f"(capacity {facts.smem_capacity})",
            MMA_DAG_STAGES_KEY,
        )
    return None


def region_warps_matter(facts: CuteMmaDagFacts, sizes: Mapping[int, int]) -> bool:
    """Whether a region program's render changes with the warp count at the
    tile ``sizes``: only the per-packet work spreads over every warp -- the
    operand passes (``Tcgen05Facts.pass_tiles``) and the packet drains of
    staging tiles whose rows are not one swizzle atom (the others store by
    TMA from one thread); exchanges, derived values, reductions and stores'
    stage-ins run on the four epilogue warps."""
    tc = facts.tcgen05
    assert tc is not None
    if tc.pass_tiles:
        return True
    for item in tc.items:
        if item.kind != "staging":
            continue
        cols = facts.block_size(item.cols, sizes)
        if cols is None or cols * item.elem_bytes not in (16, 32, 64, 128):
            return True
    return False


def region_iterations(
    facts: CuteMmaDagFacts,
    tunable: Sequence[tuple[int, AxisFacts]],
    choice: Sequence[int],
) -> int:
    """Innermost-loop iterations per CTA of a region program at the tile
    ``choice`` of the ``tunable`` axes: for every innermost loop the product
    of the trip counts of the loops enclosing it (a loop without a tile
    axis counts one)."""
    trips: dict[int, int] = {}
    for (_index, axis), tile in zip(tunable, choice, strict=True):
        if axis.kind == AXIS_LOOP and axis.loop >= 0:
            trips[axis.loop] = trips.get(axis.loop, 1) * (axis.extent // tile)
    total = 0
    for index, loop in enumerate(facts.loops):
        if not loop.innermost:
            continue
        count = 1
        while index >= 0:
            count *= trips.get(index, 1)
            index = facts.loops[index].parent
        total += count
    return total


def _ladder_for(facts: CuteMmaDagFacts, index: int) -> tuple[int, ...]:
    """The seed ladder of tunable axis ``index``: fragment rows take the
    {64, 128} M ladder, the cluster-split axis its per-CTA slices (the
    extent over every cluster size), non-region non-derived non-loop fragment
    column axes take ``(256, *TCGEN05_N_LADDER)``, and everything else takes
    ``TCGEN05_N_LADDER``."""
    if index == facts.split_axis:
        from .cute_mma_dag import MMA_DAG_CLUSTER_CHOICES
        from .cute_mma_dag import MMA_DAG_CLUSTER_MAX

        # The slices of a portable cluster (every seed also gets a fixup
        # twin at the same slice; the wider fixup splits are the search's).
        extent = facts.axes[index].extent
        return tuple(
            extent // cluster
            for cluster in MMA_DAG_CLUSTER_CHOICES
            if cluster <= MMA_DAG_CLUSTER_MAX and extent % cluster == 0
        )
    if any(rows == index for rows, _cols in facts.frags):
        return TCGEN05_TILE_LADDER
    tc = facts.tcgen05
    if (
        tc is not None
        and not tc.regions
        and not tc.derived_cols
        and facts.axes[index].kind != AXIS_LOOP
        and any(cols == index for _rows, cols in facts.frags)
    ):
        return (256, *TCGEN05_N_LADDER)
    return TCGEN05_N_LADDER


def _configured_ladder(facts: CuteMmaDagFacts, block_id: int) -> tuple[int, ...]:
    """The sizes of configured block ``block_id`` within its range at which
    every fragment rdim it sizes is a tile of that rdim's ladder
    (``_ladder_for``), in the first such rdim's ladder order: a ``q_block``
    of 16 or 32 for rows of ``4 * q_block``, 4, 8, 2 or 1 pages for columns
    of ``16 * pages``.  Empty where no size does (a decode bucket's
    ``q_block`` of one)."""
    low, high = next(
        (low, high) for block, low, high in facts.configured_ranges if block == block_id
    )
    rdims = [
        index
        for index, axis in enumerate(facts.axes)
        if axis.configured is not None
        and axis.configured[0] == block_id
        and any(index in frag for frag in facts.frags)
    ]
    if not rdims:
        return ()
    ladders = [_ladder_for(facts, index) for index in rdims]
    ranked: list[tuple[int, int]] = []
    for size in (1 << shift for shift in range(12)):
        if not low <= size <= high:
            continue
        tiles = [facts.block_size(index, {block_id: size}) for index in rdims]
        if all(tile in ladder for tile, ladder in zip(tiles, ladders, strict=True)):
            ranked.append((ladders[0].index(cast("int", tiles[0])), size))
    return tuple(size for _rank, size in sorted(ranked))


def _tunable_axes(facts: CuteMmaDagFacts) -> list[tuple[int, AxisFacts]]:
    """The axes a tcgen05 seed / repair chooses sizes for: the root and
    loop tiles and the cluster-split axis's per-CTA slice."""
    return [
        (index, axis)
        for index, axis in enumerate(facts.axes)
        if axis.kind in (AXIS_ROOT, AXIS_LOOP) or index == facts.split_axis
    ]


def _fixed_sizes(facts: CuteMmaDagFacts) -> dict[int, int]:
    """The block sizes of the other axes: one row per lead, the extent."""
    return {
        axis.block_id: 1 if axis.kind == AXIS_LEAD else axis.extent
        for index, axis in enumerate(facts.axes)
        if axis.kind not in (AXIS_ROOT, AXIS_LOOP) and index != facts.split_axis
    }


def tcgen05_repair(
    facts: CuteMmaDagFacts,
    sizes: Mapping[int, object],
    warps: object,
    stages: object,
) -> tuple[dict[int, int], int, int] | None:
    """A legal tcgen05 ``(sizes, warps, stages)`` near the request: fewer
    stages first, then the other warp count, then the tunable tiles from
    the ladders (None: nothing legal).  The blocks the configured rdims
    are multiples of walk the sizes that put their fragment rdims on the
    ladders (``_configured_ladder``), after the requested size."""
    from .cute_mma_dag import mma_dag_config_reason
    from .cute_mma_dag import mma_dag_configured_repair_sizes

    tc = facts.tcgen05
    if tc is None:
        return None
    tunable = _tunable_axes(facts)
    current: dict[int, int] = _fixed_sizes(facts)
    for index, axis in tunable:
        value = sizes.get(axis.block_id)
        if type(value) is int:
            current[axis.block_id] = value
        else:
            current[axis.block_id] = axis.extent if index == facts.split_axis else 64
    configured = mma_dag_configured_repair_sizes(facts, sizes)
    current.update(configured)
    warps_now = warps if warps in TCGEN05_WARP_CHOICES else TCGEN05_DEFAULT_WARPS
    stages_now = stages if stages in MMA_DAG_STAGE_CHOICES else TCGEN05_DEFAULT_STAGES
    assert type(warps_now) is int and type(stages_now) is int
    stage_ladder = [
        s for s in sorted(MMA_DAG_STAGE_CHOICES, reverse=True) if s <= stages_now
    ] or [1]
    ladders = [
        (current[axis.block_id], *_ladder_for(facts, index)) for index, axis in tunable
    ] + [
        tuple(dict.fromkeys((size, *_configured_ladder(facts, block_id))))
        for block_id, size in configured.items()
    ]
    for full_choice in itertools.product(*ladders):
        choice = full_choice[: len(tunable)]
        candidate = dict(current)
        candidate.update(zip(configured, full_choice[len(tunable) :], strict=True))
        for (_index, axis), tile in zip(tunable, choice, strict=True):
            if axis.extent % tile:
                break
            candidate[axis.block_id] = tile
        else:
            for w in (warps_now, *(w for w in TCGEN05_WARP_CHOICES if w != warps_now)):
                for s in stage_ladder:
                    if (
                        mma_dag_config_reason(facts, candidate, w, s, MMA_DAG_TCGEN05)
                        is None
                    ):
                        return candidate, w, s
    return None


def _seed_choices(
    ladders: Sequence[Sequence[int]],
) -> Iterator[tuple[int, ...] | None]:
    """Every tile choice, a ``None`` marker, then every tile choice again
    (the second pass is the fallback stage depth, taken only when the
    first produced no seed)."""
    yield from itertools.product(*ladders)
    yield None
    yield from itertools.product(*ladders)


def tcgen05_persistent_ctas(
    facts: CuteMmaDagFacts, sizes: Mapping[int, int], stages: int
) -> int:
    """The CTAs per SM a persistent launch of the tcgen05 config should
    run: the shared- and tensor-memory occupancy of one CTA (capped at the
    knob's largest choice; a region program's persistent layout, which 0
    when it does not fit or the program excludes the launch), 0 when the
    grid would not fill two waves of them (nothing to amortize)."""
    from .cute_mma_dag import MMA_DAG_PERSISTENT_CHOICES

    tc = facts.tcgen05
    assert tc is not None
    resolved = [cast("int", facts.block_size(i, sizes)) for i in range(len(facts.axes))]
    if tc.regions:
        from .cute_mma_dag_tcgen05_regions import region_config_reason

        if region_config_reason(facts, resolved, stages, persistent=True) is not None:
            return 0
    smem = tcgen05_smem_bytes(facts, resolved, stages, True, persistent=True)
    tmem = tcgen05_tmem_cols(tcgen05_slot_columns(facts, resolved))
    ctas = mma_dag_ctas_per_sm(
        smem, facts.smem_capacity, tmem, max(MMA_DAG_PERSISTENT_CHOICES)
    )
    grid = facts.grid_blocks
    for index, (axis, size) in enumerate(zip(facts.axes, resolved, strict=True)):
        if axis.kind == AXIS_ROOT or index == facts.split_axis:
            grid *= axis.extent // size
    if not facts.sm_count or grid < 2 * ctas * facts.sm_count:
        return 0
    return ctas


def tcgen05_wider_fixup_seed(
    facts: CuteMmaDagFacts, sizes: Mapping[int, int]
) -> tuple[dict[int, int], int, int] | None:
    """The fixup grid at twice the split of the tensor-memory seed ``sizes``
    (``(sizes, warps, stages)``): half the split axis's slice per CTA, four
    warps, and the deepest ring with which two CTAs share an SM (None: the
    program has no fixup split, the grid holds no more tiles, or no depth
    leaves the room).

    A portable cluster holds eight CTAs and the fixup grid sixteen tiles of
    a row, so the seeds' ladder ends at the cluster's slices
    (``_ladder_for``).  The narrower slice halves a thread's epilogue row
    and its CTA's ring, and two CTAs per SM run the grid in one wave.  That
    takes the shared memory of both, which bounds the ring, and their
    registers, which four warps leave and eight do not: matmul_layernorm at
    2048^3 (fp16, GB300) reads 20.5 us per call at 16 x 128 columns, three
    stages and four warps, 34.8 at eight warps, 30 at four stages, and 21.4
    at the seeds' 8 x 256 columns and four stages.  The search reaches it
    from the seeds only by moving the split, the ring and the warps at once.
    """
    from .cute_mma_dag import MMA_DAG_FIXUP_MAX_TILES
    from .cute_mma_dag import fixup_admitted
    from .cute_mma_dag import mma_dag_config_reason

    if facts.tcgen05 is None or not fixup_admitted(facts):
        return None
    if facts.looped_split_reduces:
        # (No new seed on a round inside a loop: ``fixup_admitted``.)
        return None
    axis = facts.axes[facts.split_axis]
    size = sizes[axis.block_id]
    if size % 2 or 2 * (axis.extent // size) > MMA_DAG_FIXUP_MAX_TILES:
        return None
    wider = {**sizes, axis.block_id: size // 2}
    resolved = [cast("int", facts.block_size(i, wider)) for i in range(len(facts.axes))]
    if 2 * tcgen05_tmem_cols(tcgen05_slot_columns(facts, resolved)) > (
        TCGEN05_MAX_TMEM_COLS
    ):
        return None
    trip = max(
        (
            other.extent // wider[other.block_id]
            for other in facts.axes
            if other.kind == AXIS_LOOP
        ),
        default=0,
    )
    warps = TCGEN05_DEFAULT_WARPS
    for stages in sorted(MMA_DAG_STAGE_CHOICES, reverse=True):
        if (trip and stages > trip) or (
            facts.smem_capacity
            and mma_dag_ctas_per_sm(
                tcgen05_smem_bytes(facts, resolved, stages, True),
                facts.smem_capacity,
            )
            < 2
        ):
            continue
        if mma_dag_config_reason(facts, wider, warps, stages, MMA_DAG_TCGEN05) is None:
            return wider, warps, stages
    return None


def tcgen05_split_seed(
    facts: CuteMmaDagFacts,
) -> tuple[dict[int, int], int, int] | None:
    """The split epilogue's seed (``cute_mma_dag_epilogue='split'``, eight
    warps): the largest root tile the split admits, at the best region rank
    among its stage depths (None: the program or no tile admits it).  The
    tile the row layout's budget refuses -- 128 x 128 over a derived carry,
    the sparse-attention indexer's logits -- is the split's subject: one
    wave of 128 CTAs, every warp over half a row."""
    if not any(axis.kind == AXIS_ROOT for axis in facts.axes):
        # (A program without a root tile keeps the knob to the search.)
        return None
    seeds = tcgen05_seed_configs(facts, epilogue=MMA_DAG_EPILOGUE_SPLIT)
    if not seeds:
        return None

    def root_area(sizes: Mapping[int, int]) -> int:
        area = 1
        for axis in facts.axes:
            if axis.kind == AXIS_ROOT:
                area *= sizes[axis.block_id]
        return area

    largest = max(root_area(sizes) for sizes, _warps, _stages in seeds)
    return next(seed for seed in seeds if root_area(seed[0]) == largest)


def tcgen05_split_twins(
    facts: CuteMmaDagFacts, seed: tuple[Mapping[int, int], int, int]
) -> list[tuple[dict[int, int], int, int]]:
    """The split epilogue's twins of a four-warp tensor-memory ``seed``
    (``(sizes, warps, stages)``): its tile with the fragment rows doubled,
    and with the fragment columns doubled, at eight warps and its stages.
    A thread of the eight-warp split holds the registers of a thread of the
    four-warp row layout over half the tile, so each twin runs the seed's
    epilogue budget over twice the tile: twice the rows is the M=128 MMA
    shape (the tensor core's full rate; M=64 runs at half), twice the
    columns halves the operand traffic per output element (the indexer at
    (512, 4096), B200: 64 x 64 at four warps 38.5 us; 128 x 64 split
    32.5, 64 x 128 split 30.6 against Triton's 29.8).  Twins the extent
    does not divide, the row layout's 128-row tiles, or configs the split
    refuses are left out (empty: none)."""
    from .cute_mma_dag import mma_dag_config_reason

    sizes, warps, stages = seed
    tc = facts.tcgen05
    if tc is None or not (tc.regions and tc.split_epilogue):
        return []
    if warps != TCGEN05_DEFAULT_WARPS or not any(
        axis.kind == AXIS_ROOT for axis in facts.axes
    ):
        # (A program without a root tile keeps the knob to the search, as
        # ``tcgen05_split_seed`` does.)
        return []
    twins: list[tuple[dict[int, int], int, int]] = []
    for position in (0, 1):
        axes = {rows_cols[position] for rows_cols in facts.frags}
        candidate = dict(sizes)
        for index in sorted(axes):
            axis = facts.axes[index]
            if axis.kind not in (AXIS_ROOT, AXIS_LOOP):
                break
            doubled = 2 * sizes[axis.block_id]
            if axis.extent % doubled or (
                position == 0 and doubled > max(TCGEN05_M_CHOICES)
            ):
                break
            candidate[axis.block_id] = doubled
        else:
            if (
                axes
                and candidate != dict(sizes)
                and mma_dag_config_reason(
                    facts,
                    candidate,
                    TCGEN05_SPLIT_WARPS,
                    stages,
                    MMA_DAG_TCGEN05,
                    epilogue=MMA_DAG_EPILOGUE_SPLIT,
                )
                is None
            ):
                twins.append((candidate, TCGEN05_SPLIT_WARPS, stages))
    return twins


def tcgen05_lookahead_stages(
    facts: CuteMmaDagFacts,
    sizes: Mapping[int, int],
    warps: int,
    stages: int,
    split: bool,
) -> int:
    """The ring depth of a lookahead seed over the tile ``sizes``: two slots
    at least (the next tile lands under the epilogue), three where the tile
    runs one CTA per SM at two -- with no co-resident CTA to overlap the
    refill's latency, the ring must hold the slot the in-flight dot reads,
    the next tile landed and one in flight (the indexer's 128 x 128 split
    at (512, 4096), B200: three stages 29.3 us against two 32.5; the
    128 x 64 split at two CTAs per SM: two 31.6 against three 32.9).  The
    seed's deeper ring is kept where it is one already."""
    from .cute_mma_dag import mma_dag_config_reason
    from .cute_mma_dag import mma_dag_cta_count
    from .cute_mma_dag import mma_dag_ctas_per_sm

    stages = max(stages, 2)
    if stages >= 3:
        return stages
    resolved = [cast("int", facts.block_size(i, sizes)) for i in range(len(facts.axes))]
    smem = tcgen05_smem_bytes(facts, resolved, stages, True)
    tmem = tcgen05_tmem_cols(tcgen05_slot_columns(facts, resolved, split, True))
    resident = mma_dag_ctas_per_sm(smem, facts.smem_capacity, tmem)
    if facts.sm_count:
        # A grid below the SM count leaves every SM one CTA, whatever the
        # occupancy admits.
        resident = min(
            resident, -(-mma_dag_cta_count(facts, resolved) // facts.sm_count)
        )
    if resident >= 2:
        return stages
    epilogue = MMA_DAG_EPILOGUE_SPLIT if split else MMA_DAG_EPILOGUE_ROW
    if (
        mma_dag_config_reason(
            facts,
            sizes,
            warps,
            3,
            MMA_DAG_TCGEN05,
            epilogue=epilogue,
            lookahead=MMA_DAG_LOOKAHEAD_ON,
        )
        is not None
    ):
        return stages
    return 3


def tcgen05_seed_configs(
    facts: CuteMmaDagFacts,
    epilogue: str = MMA_DAG_EPILOGUE_ROW,
    lookahead: str = MMA_DAG_LOOKAHEAD_OFF,
) -> list[tuple[dict[int, int], int, int]]:
    """Ranked tcgen05 ``(sizes, warps, stages)`` seeds: fragment rows from
    the {64, 128} ladder, non-region non-derived non-loop fragment columns
    from {256, 64, 128, 32, 16}, other tunable axes from {64, 128, 32, 16},
    four warps then eight, stages 8 then 4 (a tile loop: also 2 and 1, never
    deeper than its trip count).  Under ``epilogue='split'`` the seeds are
    the eight-warp configs legal for the split epilogue (empty where the
    program has no subject for it).

    Ranked by CTAs >= 128, then fitting the grid in one wave: a grid beyond
    the SM count wants two CTAs per SM of shared memory *and* tensor memory
    (the K-loop kernels overlap one CTA's epilogue with the other's loop:
    fwd_o at s2 runs 136 us with one 128-deep stage at two CTAs per SM
    and 214 us with four 64-deep stages at one; the state recurrence at
    s1 wants four stages, 25 vs 31 us, where at s2 its 128 CTAs fit one
    wave and eight stages win, 104 vs 120), then the largest and squarest
    root tile, the loop tile, the stage depth and the warp count."""
    from .cute_mma_dag import mma_dag_config_reason

    tc = facts.tcgen05
    if tc is None:
        return []
    split = epilogue == MMA_DAG_EPILOGUE_SPLIT
    if split and not (tc.regions and tc.split_epilogue):
        return []
    warp_choices = (TCGEN05_SPLIT_WARPS,) if split else TCGEN05_SEED_WARPS
    if facts.configured_ranges:
        return _configured_seed_configs(facts, epilogue, lookahead, warp_choices)
    tunable = _tunable_axes(facts)
    fixed = _fixed_sizes(facts)
    ladders = [
        [tile for tile in _ladder_for(facts, index) if axis.extent % tile == 0]
        for index, axis in tunable
    ]
    ranked: list[tuple[tuple[int, ...], tuple[dict[int, int], int, int]]] = []
    # Serial chains with derived values (the delta-rule state kernels) run
    # waves of one CTA per SM whose iteration cost grows with the tile:
    # every stage depth is a candidate and the rank is fewest waves, then
    # the narrowest tile (dstate at s2: [32] 441 us vs [64] 557 vs [16],
    # two waves, 767; at s1 [64] 76 vs [32] 118).
    chain = bool(tc.derived_cols)
    # A region program's loop without a tile axis (``hl.grid`` / a fixed
    # step: no ring; its dots run on fragments and staged tiles).
    loop_axes = {axis.loop for axis in facts.axes if axis.kind == AXIS_LOOP}
    chain_loop = tc.regions and any(
        index not in loop_axes for index in range(len(facts.loops))
    )
    # A region program whose every loop is a streamed K loop
    # (``cute_mma_dag_tcgen05_regions.streamed_loop_candidates``: the K-loop
    # GEMMs with a passed operand), ranked by its own cost below.
    streamed = (
        tc.regions
        and not chain_loop
        and bool(facts.loops)
        and tc.streamed_loops == len(facts.loops)
    )
    fallback = False
    for choice in _seed_choices(ladders):
        if choice is None:
            # No tile fits eight or four stages: seed two stages instead.
            if (
                ranked
                or chain
                or any(axis.kind == AXIS_LOOP for _index, axis in tunable)
            ):
                break
            fallback = True
            continue
        sizes: dict[int, int] = dict(fixed)
        # The deepest ring any loop fills (a region program's loops each
        # own a ring of ``stages`` slots; a one-trip loop beside a four-trip
        # one does not cap the depth).
        trip = 0
        for (_index, axis), tile in zip(tunable, choice, strict=True):
            sizes[axis.block_id] = tile
            if axis.kind == AXIS_LOOP:
                trip = max(trip, axis.extent // tile)
        stage_choices: tuple[int, ...] = TCGEN05_SEED_STAGES
        if trip:
            stage_choices = tuple(
                s for s in sorted(MMA_DAG_STAGE_CHOICES, reverse=True) if s <= trip
            )
        elif chain:
            stage_choices = TCGEN05_SEED_STAGES + TCGEN05_FALLBACK_STAGES
        if fallback:
            stage_choices = TCGEN05_FALLBACK_STAGES
        for stages, warps in itertools.product(stage_choices, warp_choices):
            if (
                mma_dag_config_reason(
                    facts,
                    sizes,
                    warps,
                    stages,
                    MMA_DAG_TCGEN05,
                    epilogue=epilogue,
                    lookahead=lookahead,
                )
                is not None
            ):
                continue
            if (
                not split
                and tc.regions
                and warps > TCGEN05_DEFAULT_WARPS
                and not region_warps_matter(facts, sizes)
            ):
                # The extra warps would idle: the render is the four-warp one
                # (state_du_kda [16] rendered identically at four and eight).
                continue
            ctas = facts.grid_blocks
            root_area = 1
            root_perimeter = 0
            loop_area = 1
            slices = 1
            for (index, axis), tile in zip(tunable, choice, strict=True):
                if index == facts.split_axis:
                    # The cluster's CTAs each take a slice of the axis.
                    slices = axis.extent // tile
                    ctas *= slices
                elif axis.kind == AXIS_ROOT:
                    ctas *= axis.extent // tile
                    root_area *= tile
                    root_perimeter += tile
                else:
                    loop_area *= tile
            resolved = [
                cast("int", facts.block_size(i, sizes)) for i in range(len(facts.axes))
            ]
            smem = tcgen05_smem_bytes(facts, resolved, stages, True)
            tmem = tcgen05_tmem_cols(
                tcgen05_slot_columns(
                    facts, resolved, split, lookahead == MMA_DAG_LOOKAHEAD_ON
                )
            )
            two_per_sm = (
                not facts.smem_capacity or 2 * smem <= facts.smem_capacity
            ) and 2 * tmem <= TCGEN05_MAX_TMEM_COLS
            fits_wave = not facts.sm_count or ctas <= facts.sm_count or two_per_sm
            if streamed:
                if (
                    facts.pass_chains
                    and mma_dag_config_reason(
                        facts,
                        sizes,
                        warps,
                        stages,
                        MMA_DAG_TCGEN05,
                        MMA_DAG_DERIVED_PASS,
                        epilogue=epilogue,
                        lookahead=lookahead,
                    )
                    is not None
                ):
                    # The pass route leads these programs (the heuristic's
                    # twin order): a ring the chain's tiles do not fit would
                    # seed the exchange route with the chain's sources left
                    # to the lanes.
                    continue
                # A streamed K loop's passes rewrite an A and a B tile per
                # iteration on every warp, redone by every CTA of the output
                # tile's row and column: the work per SM is the CTAs it
                # hosts over the wave times the root tile's perimeter, the
                # tensor core and the ring behind it.  se_block dx at
                # 1024x512 (B200): [64, 64] 8w s4 9.9 us against [64, 32] s4
                # 17.2 (two CTAs per SM, half the tile), [64, 128] s2 14.4
                # (half the SMs) and [64, 16] 4w s2 21.0 (the two-per-SM rank
                # above); at 4096x1024 [128, 128, 32] s4 57 us against
                # [128, 64, 64] 4w s2 118 and [64, 64, 64] 8w s4 109.  Eight
                # warps spread the passes (9.9 against 10.9 at four); the
                # ring deepens to four slots first, then the bytes in flight
                # ([128, 128, 32] s4 57 against [128, 128, 64] s2 67; [64,
                # 64, 64] s4 9.9 against [64, 64, 32] s8 11.5).
                waves = -(-ctas // facts.sm_count) if facts.sm_count else 1
                rank = (
                    int(ctas >= 128),
                    -(waves * root_perimeter),
                    root_area,
                    warps,
                    min(stages, 4),
                    stages * loop_area,
                    loop_area,
                )
            elif tc.regions:
                # Region programs (many small CTAs, a few iterations each):
                # two CTAs per SM of shared memory and TMEM first (one CTA
                # leaves the SM idle through every commit round trip: wy_dL
                # at s2 [64, 32, 16] s2 677 us against [32, 32, 32] s2 403;
                # dk [64] s3 at one per SM 241 against s2 at two 150), a ring
                # that pipelines (two stages: [32, 32, 128] s1 443 against s2
                # 392), then the fewest innermost-loop iterations per
                # resident CTA (``TCGEN05_REGION_SEED_CTAS``) -- every
                # iteration is at least one commit round trip, overlapped by
                # the CTAs sharing the SM (dqkw at s2: [32, 32, 32] s2 662 us
                # with 20 against [64, 16, 16] 1311 with 66; wy_dL [32, 32,
                # 128] s2 392 with 9 against [16, 16, 16] 488 with 24) -- the
                # stage depth, the loop area and the warp count.  A program
                # with a chain loop -- a loop without a tile axis, whose
                # iterations are MMA commit round trips with no ring to
                # overlap them (wy's Neumann doubling) -- ranks by the CTAs
                # per SM up to four ahead of the ring depth: only the
                # co-resident CTAs overlap the chain (wy at s2: [128, 32, 32]
                # s2 at four per SM 332 us against [128, 64, 64] s2 at three
                # 407 and [128, 64, 64] s1 at four 373; wy_dL measured four
                # no better than three).
                per_sm = mma_dag_ctas_per_sm(smem, facts.smem_capacity, tmem)
                cap = (
                    TCGEN05_CHAIN_SEED_CTAS if chain_loop else TCGEN05_REGION_SEED_CTAS
                )
                resident = max(min(per_sm, cap), 1)
                # Iterations per resident CTA, exact in twelfths (the lcm of
                # one to four residents).
                rank = (
                    int(ctas >= 128),
                    min(per_sm, cap) if chain_loop else int(per_sm >= 2),
                    int(stages >= 2),
                    -(region_iterations(facts, tunable, choice) * 12) // resident,
                    stages,
                    loop_area,
                    -warps,
                    # A cluster split's slices: more CTAs.  (Root tiles that
                    # tie keep the ladders' order, ``TCGEN05_N_LADDER``.)
                    slices,
                )
            elif chain:
                waves = -(-ctas // facts.sm_count) if facts.sm_count else 1
                rank = (-waves, -root_area, stages, -warps)
            else:
                rank = (
                    int(ctas >= 128),
                    int(fits_wave),
                    root_area,
                    -root_perimeter,
                    loop_area,
                    stages,
                    -warps,
                )
            ranked.append((rank, (sizes, warps, stages)))
    ranked.sort(key=operator.itemgetter(0), reverse=True)
    return [seed for _rank, seed in ranked]


def _configured_seed_configs(
    facts: CuteMmaDagFacts,
    epilogue: str,
    lookahead: str,
    warp_choices: Sequence[int],
) -> list[tuple[dict[int, int], int, int]]:
    """``tcgen05_seed_configs`` of a program whose fragments are sized by
    config-sized rdims (``AxisFacts.configured``: rows of ``4 * q_block``,
    columns of ``16 * pages``): the blocks those rdims are multiples of
    walk the powers of two of their ranges, kept where the mode runs the
    tile (64 or 128 rows).  Ranked by two CTAs per SM of shared and tensor
    memory (the chains of two CTAs overlap on one SM: paged attention at
    [32, 4, 4], B200: 0.357 ms at two against 0.495 at one), then fragment
    columns nearest 64 (twice the columns take twice as long an iteration,
    half of them twice the iterations: the same tile at 32, 64 and 128
    keys ran 0.340, 0.343 and 0.413 ms), the most fragment rows (a batch of
    long prefills wants 128, one of mostly decode rows 64: both lead the
    list), a ring of two slots, four warps.  One seed a tile, at its best
    ring and warps."""
    from .cute_mma_dag import mma_dag_config_reason

    blocks = [block_id for block_id, _low, _high in facts.configured_ranges]
    ladders = [
        [size for size in (1 << shift for shift in range(12)) if low <= size <= high]
        for _block_id, low, high in facts.configured_ranges
    ]
    fixed = _fixed_sizes(facts)
    ranked: list[tuple[tuple[int, ...], tuple[dict[int, int], int, int]]] = []
    for choice in itertools.product(*ladders):
        sizes: dict[int, int] = dict(fixed)
        sizes.update(zip(blocks, choice, strict=True))
        resolved = [facts.block_size(i, sizes) for i in range(len(facts.axes))]
        if any(size is None for size in resolved):
            continue
        sized = cast("list[int]", resolved)
        rows = max(sized[rows_axis] for rows_axis, _cols in facts.frags)
        spread = sum(
            abs(sized[cols].bit_length() - 7)
            for _rows, cols in facts.frags
            if facts.axes[cols].configured is not None
        )
        for stages, warps in itertools.product((2, 3, 4, 1), warp_choices):
            if (
                mma_dag_config_reason(
                    facts,
                    sizes,
                    warps,
                    stages,
                    MMA_DAG_TCGEN05,
                    epilogue=epilogue,
                    lookahead=lookahead,
                )
                is not None
            ):
                continue
            smem = tcgen05_smem_bytes(facts, sized, stages, True)
            tmem = tcgen05_tmem_cols(tcgen05_slot_columns(facts, sized, split=False))
            two_per_sm = (
                not facts.smem_capacity
                or 2 * (smem + 1024) <= facts.smem_capacity + 1024
            ) and 2 * tmem <= TCGEN05_MAX_TMEM_COLS
            ranked.append(
                (
                    (not two_per_sm, spread, -rows, stages != 2, warps, *choice),
                    (dict(sizes), warps, stages),
                )
            )
    ranked.sort(key=operator.itemgetter(0))
    seeds: list[tuple[dict[int, int], int, int]] = []
    tiles: set[tuple[int, ...]] = set()
    for key, seed in ranked:
        tile = key[5:]
        if tile not in tiles:
            tiles.add(tile)
            seeds.append(seed)
    return seeds


def tcgen05_corner_seeds(
    facts: CuteMmaDagFacts,
    ranked: Sequence[tuple[dict[int, int], int, int]],
    seeded: Sequence[tuple[dict[int, int], int, int]],
) -> list[tuple[dict[int, int], int, int]]:
    """The opposite corner of the ranked seeds' tile / warp / stage box for
    a region program: for each of the first two fragment-row tiles in
    ``ranked``, the largest column tile at the most warps and the fewest
    stages (the highest-ranked such entry), minus those in ``seeded``.

    The ranking's priors all pull one way -- small column tiles for the CTA
    count, four warps, a two-stage ring -- and the autotuner's polish moves
    one knob at a time.  Where the priors are wrong they tend to be wrong
    together (chunk_scan at s2: [128, 64, 64] at eight warps and one stage
    runs 13.8 us against 14.3 for the four-warp two-stage form and 38 for
    the 16-column tile; both single-knob neighbours of the ranked form are
    slower than it), so the far corner is seeded too and the search starts
    from both ends of the trade-off."""
    tc = facts.tcgen05
    if tc is None or not tc.regions or not ranked or facts.configured_ranges:
        # (Config-sized fragments: the ranked seeds walk their box already.)
        return []
    rows_axes = sorted({rows for rows, _cols in facts.frags})
    root_axes = [
        index
        for index, axis in enumerate(facts.axes)
        if axis.kind == AXIS_ROOT and index not in rows_axes
    ]

    def rows_key(sizes: dict[int, int]) -> tuple[int, ...]:
        return tuple(sizes[facts.axes[index].block_id] for index in rows_axes)

    def cols_area(sizes: dict[int, int]) -> int:
        area = 1
        for index in root_axes:
            area *= sizes[facts.axes[index].block_id]
        return area

    corners: list[tuple[dict[int, int], int, int]] = []
    row_tiles: list[tuple[int, ...]] = []
    for sizes, _warps, _stages in ranked:
        key = rows_key(sizes)
        if key not in row_tiles:
            row_tiles.append(key)
        if len(row_tiles) == 2:
            break
    for key in row_tiles:
        group = [entry for entry in ranked if rows_key(entry[0]) == key]
        area = max(cols_area(entry[0]) for entry in group)
        group = [entry for entry in group if cols_area(entry[0]) == area]
        warps = max(entry[1] for entry in group)
        group = [entry for entry in group if entry[1] == warps]
        stages = min(entry[2] for entry in group)
        corner = next(entry for entry in group if entry[2] == stages)
        if corner not in seeded and corner not in corners:
            corners.append(corner)
    return corners


# ---------------------------------------------------------------------------
# Plan
# ---------------------------------------------------------------------------


@dataclasses.dataclass(frozen=True)
class TmaSpec(_TmaMap):
    """One host-built tensor map (``_TmaMap``: the kernel parameter, the
    tensor dims in TMA order, the box, the swizzle) and the shared slab it
    fills."""

    # Position (in ``dims``) of the contiguous dim the slabs step along, and
    # the step in elements (the atom width).
    slab_dim: int
    slab_elems: int
    slabs: int
    slab_bytes: int
    # Byte offset of the first slab: within a ring slot (loop tiles) or
    # within the fixed region (epilogue tiles).
    offset: int
    # A row-mapped access (``RowMap``): the box spans the trailing row parts
    # (``box_parts``: position in ``dims`` -> part index; the tile rows of
    # one box are consecutive) and every index of the leading parts -- a
    # page of ``key_cache[page_ids, ...]``, whose ids a table holds -- is an
    # issue of its own: ``groups`` boxes of ``group_rows`` rows per slab,
    # ``group_parts`` the (position in ``dims``, part index, digit divisor)
    # of the leading parts.
    box_parts: tuple[tuple[int, int], ...] = ()
    group_parts: tuple[tuple[int, int, int], ...] = ()
    groups: int = 1
    group_rows: int = 0
    # The bytes the boxes of a slab deliver where they fill fewer rows than
    # the slab holds (a padded folded tile, ``mapped_box``); 0: the slab.
    box_bytes: int = 0
    # The pair split's B tile: the elements along ``slab_dim`` a CTA of the
    # pair stages; the second CTA's box starts that far into the tile (0:
    # the whole tile in one CTA).
    half_elems: int = 0

    @property
    def bytes(self) -> int:
        return self.slabs * (self.box_bytes or self.slab_bytes)


@dataclasses.dataclass(frozen=True)
class Tcgen05Tile:
    """A UMMA shared tile: an operand tile (loop: one per ring slot, epilogue:
    once) or an exchange tile written from a fragment.  ``offset`` is
    relative to the ring slot for loop tiles and to the fixed region
    otherwise."""

    key: tuple[object, ...]
    # Short unique tag (the passes' fixed per-packet names).
    tag: str
    region: str
    operand: Operand
    route: str
    rows: int
    cols: int
    elem_bytes: int
    atom_bytes: int
    swizzle: str
    slabs: int
    offset: int
    tma: TmaSpec | None = None
    # Converted operands: the raw source tile beside the operand tile.
    raw_offset: int = 0
    raw_row_bytes: int = 0
    raw_tma: TmaSpec | None = None
    # Exchange tiles: the fragment slot they are written from.
    source_slot: int | None = None
    # Region programs: the frame holding the tile and whether it is a ring
    # tile of that frame's loop (``offset`` is then within the ring slot).
    frame: int = -1
    ring: bool = False

    @property
    def row_bytes(self) -> int:
        return self.cols * self.elem_bytes

    @property
    def slab_bytes(self) -> int:
        return self.rows * self.atom_bytes

    @property
    def bytes(self) -> int:
        return self.rows * self.row_bytes

    @property
    def chunks_per_atom(self) -> int:
        return self.atom_bytes // 16

    @property
    def chunks_per_row(self) -> int:
        return self.row_bytes // 16

    @property
    def k_elems(self) -> int:
        """Elements per MMA K step: 32 bytes (16 of a 16-bit type, 8 tf32)."""
        return TCGEN05_K_STEP_BYTES // self.elem_bytes

    @property
    def k_steps_per_slab(self) -> int:
        return self.atom_bytes // TCGEN05_K_STEP_BYTES

    def k_step_offset(self, step: int, k_major: bool) -> int:
        """Byte advance of the descriptor start for K step ``step``."""
        if k_major:
            slab, local = divmod(step, self.k_steps_per_slab)
            return slab * self.slab_bytes + local * TCGEN05_K_STEP_BYTES
        return step * self.k_elems * self.atom_bytes

    def leading_byte_offset(self, k_major: bool) -> int:
        """The descriptor's leading byte offset: unused for a swizzled
        K-major read (16, the conventional value) except under the 32-byte
        unit swizzle -- a row-major fp32 tile written for an MN-major B read
        and read K-major as the A of the same ``X @ X`` dot (``shared_
        operand_dots``) -- where the hardware rejects 16 (misaligned
        address) and takes the slab stride like the MN-major read."""
        if k_major and self.swizzle != ATOM_32B_SWIZZLE:
            return 16
        return self.slab_bytes

    @property
    def stride_byte_offset(self) -> int:
        """Stride between the row groups of one swizzle period: eight
        128-byte rows, four under the 32-byte-unit swizzle."""
        if self.swizzle == ATOM_32B_SWIZZLE:
            return 4 * self.atom_bytes
        return 8 * self.atom_bytes


@dataclasses.dataclass(frozen=True)
class AuxTile:
    """A 2-D tile a derived value reads at the fragment coordinates (region
    programs), fetched by TMA into the derived value's loop ring beside the
    operand tiles -- the swizzled UMMA layout, so each epilogue thread reads
    its row's 16-byte chunks conflict-free -- instead of per-element global
    loads in fragment layout (lane = row: one sector per lane per load)."""

    key: tuple[object, ...]
    tag: str
    access: Access
    frame: int
    rows: int
    cols: int
    elem_bytes: int
    atom_bytes: int
    swizzle: str
    slabs: int
    # Byte offset within the ring slot.
    offset: int
    # None: the tile is a ring operand's (the same load as loaded), brought
    # in by that operand's TMA and, when ``rewritten``, rewritten in place
    # by its pass after the aux reads.
    tma: TmaSpec | None
    raw_tma: TmaSpec | None = None
    ring: bool = True
    rewritten: bool = False
    # The owning operand tile's key when the aux reads share one (a staged
    # or hoisted owner is waited by its region's barrier before the reads).
    owner_key: tuple[object, ...] | None = None

    @property
    def chunks_per_atom(self) -> int:
        return self.atom_bytes // 16

    @property
    def slab_bytes(self) -> int:
        return self.rows * self.atom_bytes


@dataclasses.dataclass(frozen=True)
class SlotGeometry:
    rows: int
    cols: int
    # First TMEM column of the slot.
    column: int

    @property
    def ld_chunks(self) -> int:
        return -(-self.cols // TCGEN05_LD_COLS)

    def chunk_cols(self, chunk: int) -> int:
        return min(TCGEN05_LD_COLS, self.cols - chunk * TCGEN05_LD_COLS)


@dataclasses.dataclass(frozen=True)
class Tcgen05Plan:
    warps: int
    stages: int
    slots: tuple[SlotGeometry, ...]
    # Shared tiles keyed by (dot node, role).
    tiles: dict[tuple[Node, str], Tcgen05Tile]
    loop_tiles: tuple[Tcgen05Tile, ...]
    epilogue_tiles: tuple[Tcgen05Tile, ...]
    exchange_tiles: tuple[Tcgen05Tile, ...]
    tma: tuple[TmaSpec, ...]
    stage_bytes: int
    tx_bytes: int
    # Fixed region (after the ring): epilogue tiles, exchange tiles, staging.
    fixed_offset: int
    epilogue_tx_bytes: int
    staged_stores: tuple[Store, ...]
    staging_offsets: dict[Node, int]
    epilogue_staging_offset: int
    tmem_cols: int
    smem_bytes: int
    # The epilogue staging tile's size (it starts at epilogue_staging_offset).
    epilogue_staging_bytes: int = 0
    # Region programs (``cute_mma_dag_tcgen05_regions``).
    regions: bool = False
    ring_offsets: dict[int, int] = dataclasses.field(default_factory=dict)
    ring_bytes: dict[int, int] = dataclasses.field(default_factory=dict)
    ring_tiles: dict[int, tuple[Tcgen05Tile, ...]] = dataclasses.field(
        default_factory=dict
    )
    ring_tx: dict[int, int] = dataclasses.field(default_factory=dict)
    staged_tiles: dict[int, tuple[Tcgen05Tile, ...]] = dataclasses.field(
        default_factory=dict
    )
    staged_tx: dict[int, int] = dataclasses.field(default_factory=dict)
    # Region programs: the derived values' tile inputs riding each loop's
    # ring (``ring_tx`` counts their bytes).
    aux_tiles: dict[int, tuple[AuxTile, ...]] = dataclasses.field(default_factory=dict)
    scratch_offset: int = -1
    # The fragment slots holding tensor-memory columns (the others stay in
    # registers).
    tmem_slots: tuple[int, ...] = ()
    # The loop carries living in the epilogue registers at this config
    # (``resident_slots``): never loaded from or stored to tensor memory.
    register_carries: tuple[int, ...] = ()
    # Loop stores whose staging tile goes to global memory by TMA (store
    # access node -> its tensor map), one bulk group per issue point.
    store_tma: dict[Node, TmaSpec] = dataclasses.field(default_factory=dict)
    # Warps 4-7 rewrite the loop's operand tiles (the passes) one tile ahead
    # of the epilogue warps' chain, handing each over through a per-stage
    # mbarrier (``cute_mma_dag_pass_warps``); the stores then take the
    # four-warp path.
    pass_warps: bool = False
    # Region programs under ``cute_mma_dag_epilogue='split'``: all eight
    # warps run the epilogue, warp w + 4 over the second half of warp w's
    # rows' columns (``tcgen05_thread_cols``).
    split_epilogue: bool = False
    # Region programs under ``cute_mma_dag_lookahead='on'``: the ring
    # loop's dot (``Tcgen05Facts.lookahead_loop`` / ``lookahead_slot``) is
    # issued one iteration ahead of its epilogue into the slot's twin
    # columns (the slot spans ``2 * lookahead_width``) by iteration parity.
    lookahead: bool = False
    lookahead_width: int = 0
    lookahead_loop: int = -1
    lookahead_slot: int = -1
    # Region programs under ``cute_mma_dag_lookahead='on'`` without the
    # twin-slot subject: the ring loops whose leading dot is issued with the
    # previous iteration's last batch (``Tcgen05Facts.ahead_loops``).
    ahead_loops: tuple[int, ...] = ()
    # Region programs under ``cute_mma_dag_exchange='auto'``: the A operands
    # read from tensor memory, (dot node, role) -> the fragment slot (no
    # shared tile exists for them; ``tile`` must not be asked).
    tmem_operands: dict[tuple[Node, str], int] = dataclasses.field(default_factory=dict)
    # Region programs under ``cute_mma_dag_pass_warps='mma'``: one warp
    # beyond ``warps`` issues the streamed loops' MMAs and ring refills while
    # the config's warps run the operand passes (``Tcgen05RegionMmaDagEmitter``).
    mma_warp: bool = False
    # Region programs: the loop-invariant 16-bit side vectors along a
    # fragment's columns that every CTA widens once into shared memory, as
    # (load node, columns of the CTA's tile); the epilogue threads read
    # fp32 packets from there (``side_stage_candidates``).
    side_stage: tuple[tuple[Node, int], ...] = ()
    # Region programs under ``cute_mma_dag_split = "pair"``: adjacent row
    # tiles form two-CTA clusters whose leader (the even rank) issues
    # ``cta_group::2`` MMAs over both CTAs' ring tiles; ``ring_tx`` counts
    # one CTA's bytes.
    pair: bool = False

    @property
    def store_warps(self) -> int:
        if self.pass_warps:
            return 0
        return self.warps - TCGEN05_EPILOGUE_WARPS

    def tile(self, dot: Dot, operand: Operand) -> Tcgen05Tile:
        return self.tiles[(dot.node, operand.role)]


def plan_tcgen05(
    program: MmaDagProgram,
    facts: CuteMmaDagFacts,
    sizes: tuple[int, ...],
    routes: Mapping[tuple[Node, str], str],
    warps: int,
    stages: int,
    store_mode: str,
    pass_warps: bool = False,
    loads_mode: str = MMA_DAG_LOADS_TMA,
    persistent: bool = False,
    derived_mode: str = MMA_DAG_DERIVED_EXCHANGE,
    epilogue: str = MMA_DAG_EPILOGUE_ROW,
    lookahead: str = MMA_DAG_LOOKAHEAD_OFF,
    exchange_mode: str = MMA_DAG_EXCHANGE_AUTO,
    mma_warp: bool = False,
    pair: bool = False,
    stage_side: bool = True,
) -> Tcgen05Plan:
    """The tcgen05 plan for the resolved ``sizes`` (the config passed
    :func:`tcgen05_config_reason`); ``mma_warp`` is
    ``cute_mma_dag_pass_warps='mma'``, ``pair`` ``cute_mma_dag_split =
    "pair"`` and ``stage_side`` ``cute_mma_dag_side = "staged"`` (the
    region renderer's)."""
    env = CompileEnvironment.current()
    tc = facts.tcgen05
    assert tc is not None
    if tc.regions:
        from .cute_mma_dag_tcgen05_regions import plan_tcgen05_regions

        return plan_tcgen05_regions(
            program,
            facts,
            sizes,
            routes,
            warps,
            stages,
            store_mode,
            loads_mode,
            derived_mode,
            epilogue=epilogue,
            lookahead=lookahead,
            exchange_mode=exchange_mode,
            persistent=persistent,
            mma_warp=mma_warp,
            pair=pair,
            stage_side=stage_side,
        )
    if pair:
        raise _decline(
            f"{MMA_DAG_SPLIT_KEY}={MMA_DAG_SPLIT_PAIR!r}: the single-loop renderer "
            "has no split grid"
        )
    if mma_warp:
        raise _decline(
            f"{MMA_DAG_PASS_WARPS_KEY}={MMA_DAG_PASS_WARPS_MMA!r}: the single-loop "
            "renderer has no streamed loop for the MMA warp"
        )
    if epilogue != MMA_DAG_EPILOGUE_ROW:
        raise _decline(
            f"{MMA_DAG_EPILOGUE_KEY}={epilogue!r}: the single-loop renderer "
            "keeps one row per epilogue thread"
        )
    if lookahead != MMA_DAG_LOOKAHEAD_OFF:
        raise _decline(
            f"{MMA_DAG_LOOKAHEAD_KEY}={lookahead!r}: the single-loop renderer "
            "issues its dots in program order"
        )
    if any(route == ROUTE_DERIVED for route in routes.values()):
        # (Pass chains are tile-only derived values: never a simple program.)
        raise _decline("the single-loop emitter has no derived operand pass")
    assert not any(
        carry.init_frag is not None or carry.init_value is not None
        for carry in program.carries
    ), "fragment- and value-seeded carries must route to region_facts"
    tma: list[TmaSpec] = []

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
    ) -> TmaSpec:
        dims = _tma_dims(access)
        # The tile's columns are the contiguous tensor dim (innermost in TMA
        # order), its rows the other tile dim -- by position, since both may
        # index one axis (``dL[idx, :, :]`` over one rdim).
        tile_dims = [access.subscript_index(p) for p in access.tile_positions]
        rows_dim = next(dim for dim in tile_dims if dim != dims[0])
        box = []
        slab_dim = None
        slab_elems = col_count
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
        spec = TmaSpec(
            index=len(tma),
            param=f"md_tma{len(tma)}",
            access=access,
            dims=dims,
            box=tuple(box),
            swizzle=swizzle,
            slab_dim=slab_dim,
            slab_elems=slab_elems,
            slabs=col_count // slab_elems,
            slab_bytes=row_count * slab_elems * elem_bytes,
            offset=at,
        )
        tma.append(spec)
        return spec

    tiles: dict[tuple[Node, str], Tcgen05Tile] = {}
    by_key: dict[tuple[object, ...], Tcgen05Tile] = {}
    loop_tiles: list[Tcgen05Tile] = []
    epilogue_tiles: list[Tcgen05Tile] = []
    exchange_tiles: list[Tcgen05Tile] = []
    stage_offset = 0
    fixed = 0

    def load_tile(
        dot: Dot, operand: Operand, region: str, at: int
    ) -> tuple[Tcgen05Tile, int]:
        route = routes[(dot.node, operand.role)]
        load = operand.load
        assert load is not None
        rows, cols = sizes[operand.rows.index], sizes[operand.cols.index]
        if falls_back_to_threads(route, load, rows, cols):
            route = ROUTE_SYNC
        es = operand.dtype.itemsize
        if route == ROUTE_INPLACE and es == 4:
            # The in-place pass rewrites 16-bit pairs.
            raise _decline(f"operand {operand.value.name}: no in-place pass over fp32")
        atom = tcgen05_atom_bytes(cols * es)
        assert atom is not None
        swizzle = _SWIZZLE_BY_ROW_BYTES[atom]
        tile_offset = at
        at += _align(rows * cols * es, SLAB_ALIGNMENT)
        spec = raw_spec = None
        raw_offset = raw_row_bytes = 0
        if route in (ROUTE_DIRECT, ROUTE_INPLACE):
            spec = tma_spec(
                load,
                operand.rows,
                operand.cols,
                rows,
                cols,
                es,
                swizzle,
                atom,
                tile_offset,
            )
        elif route == ROUTE_CONVERT:
            raw_offset = at
            raw_row_bytes = cols * load.dtype.itemsize
            at += _align(rows * raw_row_bytes, SLAB_ALIGNMENT)
            raw_spec = tma_spec(
                load,
                operand.rows,
                operand.cols,
                rows,
                cols,
                load.dtype.itemsize,
                "none",
                raw_row_bytes,
                raw_offset,
            )
        elif route != ROUTE_SYNC:
            raise _decline(f"operand route {route!r} is not a tcgen05 route")
        return (
            Tcgen05Tile(
                key=operand.chain_key,
                tag=f"t{len(by_key)}",
                region=region,
                operand=operand,
                route=route,
                rows=rows,
                cols=cols,
                elem_bytes=es,
                atom_bytes=atom,
                swizzle=swizzle,
                slabs=(cols * es) // atom,
                offset=tile_offset,
                tma=spec,
                raw_offset=raw_offset,
                raw_row_bytes=raw_row_bytes,
                raw_tma=raw_spec,
            ),
            at,
        )

    def exchange_tile(dot: Dot, operand: Operand, at: int) -> tuple[Tcgen05Tile, int]:
        # Every fragment operand goes through the shared tile here, whatever
        # register route the warp mode planned for it.
        assert operand.frag is not None
        slot = program.frag_slots[operand.frag]
        rows, cols = sizes[operand.rows.index], sizes[operand.cols.index]
        es = operand.dtype.itemsize
        atom = tcgen05_atom_bytes(cols * es)
        assert atom is not None
        tile = Tcgen05Tile(
            key=operand.chain_key,
            tag=f"t{len(by_key)}",
            region=REGION_EXCHANGE,
            operand=operand,
            route=ROUTE_EXCHANGE,
            rows=rows,
            cols=cols,
            elem_bytes=es,
            atom_bytes=atom,
            swizzle=_SWIZZLE_BY_ROW_BYTES[atom],
            slabs=(cols * es) // atom,
            offset=at,
            source_slot=slot,
        )
        return tile, at + _align(rows * cols * es, SLAB_ALIGNMENT)

    # Loop operand tiles share the ring; epilogue operand tiles and the
    # exchange tiles (loop and epilogue fragment operands) live once in the
    # fixed region after the ring.
    for dot in program.dots_in("loop"):
        for operand in (dot.a, dot.b):
            tile = by_key.get(operand.chain_key)
            if tile is None:
                if operand.kind == "load":
                    tile, stage_offset = load_tile(
                        dot, operand, REGION_LOOP, stage_offset
                    )
                    loop_tiles.append(tile)
                else:
                    tile, fixed = exchange_tile(dot, operand, fixed)
                    exchange_tiles.append(tile)
                by_key[operand.chain_key] = tile
            tiles[(dot.node, operand.role)] = tile
    stage_bytes = stage_offset
    tx_bytes = sum(spec.bytes for spec in tma)
    fixed_offset = stages * stage_bytes
    epilogue_specs_from = len(tma)
    for dot in program.dots_in("epilogue"):
        for operand in (dot.a, dot.b):
            tile = by_key.get(operand.chain_key)
            if tile is not None:
                tiles[(dot.node, operand.role)] = tile
                continue
            if operand.kind == "load":
                tile, fixed = load_tile(dot, operand, REGION_EPILOGUE, fixed)
                epilogue_tiles.append(tile)
            else:
                tile, fixed = exchange_tile(dot, operand, fixed)
                exchange_tiles.append(tile)
            by_key[operand.chain_key] = tile
            tiles[(dot.node, operand.role)] = tile
    epilogue_tx_bytes = sum(spec.bytes for spec in tma[epilogue_specs_from:])
    # Fragment slots: TMEM columns at 32-column-aligned offsets.
    slots: list[SlotGeometry] = []
    column = 0
    for rows_axis, cols_axis in program.slots:
        rows, cols = sizes[rows_axis.index], sizes[cols_axis.index]
        slots.append(SlotGeometry(rows=rows, cols=cols, column=column))
        column += _align(cols, TCGEN05_SLOT_ALIGN)
    # Loop stores through double-buffered staging tiles; the epilogue
    # stores through one staging tile (reusing the ring when it fits).
    staged: list[Store] = []
    staging_offsets: dict[Node, int] = {}
    store_tma: dict[Node, TmaSpec] = {}
    for store in program.stores:
        slot = slots[program.frag_slots[store.frag]]
        if store_mode != MMA_DAG_STORE_STAGED:
            continue
        reason = tensor_memory_staged_reason(
            env, store, slot.cols, tcgen05_thread_cols(slot.rows, slot.cols)
        )
        if reason is not None:
            continue
        staged.append(store)
        if store.region == "loop":
            # Double-buffered by iteration parity: a buffer drains behind
            # the barrier that follows its stage-in (a body store of the
            # first block, after the batch issue), and the next write to it
            # comes two iterations later, past at least one more barrier.
            staging_offsets[store.access.node] = fixed_offset + fixed
            fixed += 2 * slot.rows * slot.cols * store.access.dtype.itemsize
            # Without store warps the epilogue warps drain the packets on
            # the chain (59 of 259 us on fwd_h_delta at s2); the staging
            # tile's swizzle is TMA's for rows of one atom, so one thread
            # stores the whole tile by TMA instead.  Store warps drain off
            # the chain already, and the TMA issue would only add to it.
            row_bytes = slot.cols * store.access.dtype.itemsize
            # A bulk store completes at the kernel's end only (the in-loop
            # waits order the staging reads, not the global writes): any
            # other access of the storage would race it.  The matcher
            # declines programs that load a storage they store, so this is
            # about a second store to it -- the epilogue storing the same
            # tile.
            storage = _storage(store.access)
            aliased = sum(1 for a in program.accesses if _storage(a) == storage) > 1
            if (
                (warps == TCGEN05_EPILOGUE_WARPS or pass_warps)
                and not aliased
                and (row_bytes in (16, 32, 64) or row_bytes % ATOM_MAX_BYTES == 0)
                and fits_tensor_map(store.access)
                and len(tma) < TMA_MAX_MAPS
                # Rows wider than one atom are staged as 128-byte slabs
                # (``staging_address``): one box per slab; the swizzle
                # pattern needs a 1024-byte aligned base.
                and staging_offsets[store.access.node] % SLAB_ALIGNMENT == 0
            ):
                atom = min(row_bytes, ATOM_MAX_BYTES)
                rows_axis, cols_axis = program.slots[program.frag_slots[store.frag]]
                store_tma[store.access.node] = tma_spec(
                    store.access,
                    rows_axis,
                    cols_axis,
                    slot.rows,
                    slot.cols,
                    store.access.dtype.itemsize,
                    _SWIZZLE_BY_ROW_BYTES.get(atom, "none"),
                    atom,
                    staging_offsets[store.access.node],
                )
    epilogue_staging = max(
        (
            slots[program.frag_slots[store.frag]].rows
            * slots[program.frag_slots[store.frag]].cols
            * store.access.dtype.itemsize
            for store in staged
            if store.region == "epilogue"
        ),
        default=0,
    )
    general = program_order_loop(program)
    barriers = 8 * (stages + 3 + int(general) + (2 * stages if pass_warps else 0)) + 16
    if epilogue_staging <= fixed_offset:
        # A persistent launch prefetches the next tile's first ring slot under
        # this epilogue: the staging tile lives beside the fixed region when
        # the capacity allows (``tcgen05_persistent_staging``), so every
        # leading TMA box of the slot can land while it is read; otherwise
        # it overlays the ring's last bytes and the boxes over them wait
        # for the staging reads.
        if persistent and tcgen05_persistent_staging(
            facts, epilogue_staging, fixed_offset, fixed_offset + fixed + barriers
        ):
            epilogue_staging_offset = fixed_offset + fixed
            fixed += epilogue_staging
        else:
            epilogue_staging_offset = (
                (fixed_offset - epilogue_staging) // SLAB_ALIGNMENT * SLAB_ALIGNMENT
                if persistent
                else 0
            )
    else:
        epilogue_staging_offset = fixed_offset + fixed
        fixed += epilogue_staging
    smem = fixed_offset + fixed + barriers
    if facts.smem_capacity and smem > facts.smem_capacity:
        raise _decline(
            f"{smem} B of shared memory exceed the capacity {facts.smem_capacity}"
        )
    if column > TCGEN05_MAX_TMEM_COLS:
        raise _decline(f"{column} TMEM columns exceed {TCGEN05_MAX_TMEM_COLS}")
    return Tcgen05Plan(
        warps=warps,
        stages=stages,
        slots=tuple(slots),
        tiles=tiles,
        loop_tiles=tuple(loop_tiles),
        epilogue_tiles=tuple(epilogue_tiles),
        exchange_tiles=tuple(exchange_tiles),
        tma=tuple(tma),
        stage_bytes=stage_bytes,
        tx_bytes=tx_bytes,
        fixed_offset=fixed_offset,
        epilogue_tx_bytes=epilogue_tx_bytes,
        staged_stores=tuple(staged),
        staging_offsets=staging_offsets,
        epilogue_staging_offset=epilogue_staging_offset,
        epilogue_staging_bytes=epilogue_staging,
        tmem_cols=tcgen05_tmem_cols(column),
        smem_bytes=fixed_offset + fixed,
        store_tma=store_tma,
        pass_warps=pass_warps,
    )


def tensor_memory_staged_reason(
    env: CompileEnvironment, store: Store, bn: int, thread_cols: int
) -> str | None:
    """Why ``store``, a loop-entry snapshot or an epilogue's, cannot be written
    as 16-byte packets from the shared staging tile (None: it can).  One thread
    holds ``thread_cols`` of the ``bn`` columns and writes whole packets of them."""
    if (thread_cols * store.access.dtype.itemsize) % 16:
        # (Eight columns of a half row fill a packet of 16-bit elements, and
        # half a packet of fp8.)
        return "a thread holds a part of a packet"
    if store.region == "loop" and store.source == "carry_in":
        return staged_store_reason(env, store, bn)
    return epilogue_staged_reason(env, store, bn)


def epilogue_staged_reason(
    env: CompileEnvironment, store: Store, bn: int
) -> str | None:
    """Why an epilogue store cannot be written as 16-byte packets from the
    shared staging tile (None: it can): the loop snapshot rules without the
    snapshot-only restriction."""
    from .memory_ops import cute_tensor_base_is_aligned

    if store.swap:
        return "a transposed store is written element-wise"
    access = store.access
    if access.gather is not None:
        return "rows at computed indices are written by the threads that hold them"
    es = access.dtype.itemsize
    if access.tile_dim_strides[1] != 1 or (bn * es) % 16:
        return "the stored rows must be contiguous whole packets"
    if not cute_tensor_base_is_aligned(env, access.fake, 16):
        return "the tensor base is not provably 16-byte aligned"
    for stride in access.strides:
        if stride != 1 and (stride * es) % 16:
            return "a non-contiguous stride is not a multiple of 16 bytes"
    return None


def produced_nodes(dots: Sequence[Dot]) -> set[Node]:
    """The result nodes of the dots of a batch."""
    return {dot.node for dot in dots}


# ---------------------------------------------------------------------------
# Emitter
# ---------------------------------------------------------------------------


def codegen_mma_dag_tcgen05(cg: GenerateAST, plan: MmaDagPlan) -> None:
    """Render the tcgen05 program of the planned root into the current
    statements and register the tensor-map wrapper plan."""
    import ast
    import textwrap

    if plan.vertical_chain is not None:
        from .cute_mma_dag_tcgen05_vertical import codegen_tcgen05_vertical_chain

        codegen_tcgen05_vertical_chain(cg, plan)
        return
    tc = plan.tcgen05
    assert tc is not None
    df = cg.device_function
    emit_mma_dag_module_statements(cg)
    cg.ensure_module_statements(_PREAMBLE)
    if tc.regions:
        from .cute_mma_dag_tcgen05_regions import Tcgen05RegionMmaDagEmitter

        emitter: Tcgen05MmaDagEmitter = Tcgen05RegionMmaDagEmitter(cg, plan)
    else:
        emitter = Tcgen05MmaDagEmitter(cg, plan)
    source = emitter.render()
    if plan.persistent:
        # The generic persistent program ids wrap the body in the tile loop:
        # the barrier / tensor-memory setup goes ahead of it (the preamble)
        # and the dealloc after it (a post-loop statement).
        lines = source.split("\n")
        setup = "\n".join(lines[: emitter.setup_end])
        body = "\n".join(lines[emitter.setup_end : emitter.teardown_start])
        teardown = "\n".join(lines[emitter.teardown_start :])
        df.preamble.extend(ast.parse(textwrap.dedent(setup)).body)
        for statement in ast.parse(textwrap.dedent(body)).body:
            cg.add_statement(statement)
        post_loop = ast.parse(textwrap.dedent(teardown)).body
        for statement in post_loop:
            cg.add_statement(statement)
        df.cute_state.register_tcgen05_post_loop_stmts(post_loop)
    else:
        for statement in ast.parse(textwrap.dedent(source)).body:
            cg.add_statement(statement)
    wrapper_plans = cute_codegen_state(cg).wrapper_plans
    if tc.tma:
        wrapper_plans.append(
            tma_wrapper_plan(
                df, tc.tma, lambda access: emitter.tensor_names[access.node]
            )
        )
    alias_plan = mma_dag_alias_plan(df, plan.program)
    if getattr(emitter, "pdl", False):
        # The renderer placed the griddepcontrol calls itself; the launcher
        # still needs the programmatic-dependent-launch attribute.
        alias_plan["use_pdl"] = True
    wrapper_plans.append(alias_plan)
    df.cute_state.lanes.owned_root_block_dims = (plan.launch_threads, 1, 1)
    if plan.cluster > 1 and plan.split_mode in MMA_DAG_SPLIT_GRID:
        # The fixup grid: ``cluster`` N tiles per root tile folded into the
        # one launch dim (the N tile fastest, so a row tile's CTAs launch
        # together), and the workspace of their row-sum exchange, allocated
        # by the launcher (``helion_mma_dag_fixup``) and passed as an Int64
        # pointer after the ordinary arguments.  Under the pair split the
        # launch dim holds the same count in another order (the two row
        # tiles of a pair fastest, ``Tcgen05RegionMmaDagEmitter.render``),
        # in clusters of two.
        from .cute_mma_dag_tcgen05_regions import FIXUP_COUNTERS
        from .cute_mma_dag_tcgen05_regions import FIXUP_RECORD_BYTES
        from .cute_mma_dag_tcgen05_regions import Tcgen05RegionMmaDagEmitter

        assert isinstance(emitter, Tcgen05RegionMmaDagEmitter)
        df.cute_state.lanes.launch_grid_multiplier = plan.cluster
        if plan.split_mode == MMA_DAG_SPLIT_PAIR:
            df.cute_state.tcgen05.cluster_shape = (2, 1, 1)
        if emitter.split_reduces:
            wrapper_plans.append(
                {
                    "kind": "helion_mma_dag_fixup",
                    "param": FIXUP_WORKSPACE_PARAM,
                    "tiles": plan.cluster,
                    "rounds": emitter.split_rounds,
                    # The launcher sizes a slab in fp32 words per row: a
                    # partial's record is two of them.
                    "slabs": emitter.fixup_slabs * (FIXUP_RECORD_BYTES // 4),
                    # Partials per tile and slab: its rows, twice under the
                    # split epilogue (the warp pairs' halves).
                    "rows": emitter.fixup_rows * emitter.exchange_halves,
                    "counters": FIXUP_COUNTERS,
                }
            )
            df.wrapper_only_params.append(FIXUP_WORKSPACE_PARAM)
            df.wrapper_only_param_annotations[FIXUP_WORKSPACE_PARAM] = "cutlass.Int64"
    elif plan.cluster > 1:
        # The launch adds a trailing grid dim of ``cluster`` CTAs forming
        # one thread-block cluster per root tile.
        df.cute_state.lanes.grid_cluster_n = plan.cluster


class _PassEvaluator(_Evaluator):
    """The warp evaluator with the operand passes' rounding folded into the
    pack: the pointwise lowering casts a 16-bit node's result itself
    (``cutlass.BFloat16(v)``); for the pass value's root that cast is dropped
    and the fp32 value goes to ``pack_bf16x2`` / ``pack_f16x2``, whose
    round-to-nearest-even is the same rounding (one ``cvt`` per pair instead
    of two scalar ones per element)."""

    def __init__(self, emitter: MmaDagEmitterBase) -> None:
        super().__init__(emitter)
        self.round_root: Node | None = None

    def evaluate(self, node: Node, coords: Coords) -> str:
        em = cast("Tcgen05MmaDagEmitter", self.emitter)
        if em.table_recording is not None:
            if node in em.table_nodes:
                em.table_recording.append((node, coords))
                return "0.0"
        elif em.table_lookup and not em.computing_tables:
            register = em.table_regs.get((node, coords))
            if register is not None:
                return register
        lane_value = em.row_lanes.get(node)
        if lane_value is not None:
            # A row-only value of the pass at a packet round's row: the lane
            # holding that row computed it once (``emit_row_lanes``).
            for coord in coords:
                found = em.round_of.get(coord)
                if found is None:
                    continue
                key = (node, coords)
                cached = self._lookup(key)
                if cached is not None:
                    return cached
                first, cpr = found
                result = em.bind(
                    "md_v",
                    f"cute.arch.shuffle_sync({lane_value}, {first} + md_lane // {cpr})",
                )
                self.scopes[-1][key] = result
                return result
        return super().evaluate(node, coords)

    def _load(self, node: Node, coords: Coords) -> str:
        em = cast("Tcgen05MmaDagEmitter", self.emitter)
        access = em.accesses[node]
        if access.grouped:
            # These scalar accesses have no affine vector prefetch protocol.
            return super()._load(node, coords)
        if len(access.tile_dims) == 2:
            # A tile leaf: nothing to record (the scratch render has none).
            if em.table_recording is not None:
                return "0.0"
            return super()._load(node, coords)
        key = (node, coords)
        if em.computing_tables:
            # The table's vectors: registers loaded an iteration earlier.
            if em.table_load_recording is not None:
                em.table_load_recording.append(key)
            else:
                register = em.table_loads.get(key)
                if register is not None:
                    return em.bind("md_v", em.typed(register, access.dtype))
            return super()._load(node, coords)
        register = em.prefetched.get(key)
        if register is not None:
            return em.bind("md_v", em.typed(register, access.dtype))
        if em.recording is not None:
            em.recording.append(key)
        packet = self._packet_load(node, access, coords)
        if packet is not None:
            return packet
        return super()._load(node, coords)

    def _packet_load(self, node: Node, access: Access, coords: Coords) -> str | None:
        """A loop-invariant side vector read at this thread's static columns
        (``weight[:]`` along the fragment's columns in a row epilogue) comes
        in 16-byte packets: the first element of a packet loads the eight
        16-bit (four fp32) elements of its aligned group once, the others
        read the registers.  None where the renderer has no packet cache,
        the access varies with a loop, is not contiguous, or the column is
        not a static local column (``(md_cb{slot} + j)`` or ``j``)."""
        em = cast("Tcgen05MmaDagEmitter", self.emitter)
        packets = em.side_packets
        if packets is None or len(access.tile_dims) != 1 or em.loop_dependent(access):
            return None
        # A vector the CTA staged as fp32 in shared memory is read from
        # there, whatever the tensor's alignment.
        staged = em.side_staged.get(node) if em.side_ready else None
        if access.dtype not in _PACKET_DTYPES:
            return None
        if staged is None and not em.packets_aligned(access):
            return None
        position = access.tile_positions[0]
        column = coords[position]
        match = _STATIC_COLUMN.fullmatch(column)
        if match is None:
            return None
        base, j = match.group(1) or "", int(match.group(2))
        per_packet = 16 // access.dtype.itemsize
        if base:
            # The half-row's first column (``md_cb{slot}``) must keep the
            # packets aligned: a multiple of the packet's elements.
            slot = int(base[len("md_cb") :])
            if em.local_cols(slot) % per_packet:
                return None
        first = j - j % per_packet
        key = (
            node,
            base,
            first,
            tuple(c for p, c in enumerate(coords) if p != position),
        )
        values = packets.get(key)
        if values is None and staged is not None:
            # The packet's elements as fp32, widened once per CTA: two
            # 16-byte shared packets instead of a global packet, its
            # unpacks and a conversion per element in every thread.  Each
            # register stands for its 16-bit element (``retyped``: the
            # lowering's widening reads the register).
            values = []
            for part in range(0, per_packet, 4):
                column = f"({base} + {first + part})" if base else str(first + part)
                registers = [em.df.new_var("md_pf") for _ in range(4)]
                em.emit(
                    f"{', '.join(registers)} = {_RUNTIME}.lds_v4_f32({staged} + {column} * 4)"
                )
                values.extend(
                    em.retyped(register, access.dtype) for register in registers
                )
            packets[key] = values
        if values is None:
            start = list(coords)
            start[position] = f"({base} + {first})" if base else str(first)
            address = em.address(access, tuple(start))
            words = [em.df.new_var("md_pw") for _ in range(4)]
            em.emit(f"{', '.join(words)} = {_RUNTIME}.ldg_v4_b32({address})")
            values = []
            if access.dtype == torch.float32:
                for word in words:
                    values.append(em.bind("md_pv", f"{_RUNTIME}.bits_f32({word})"))
            else:
                unpack = (
                    "unpack_f16x2" if access.dtype == torch.float16 else "unpack_bf16x2"
                )
                for word in words:
                    lo, hi = em.df.new_var("md_pv"), em.df.new_var("md_pv")
                    em.emit(f"{lo}, {hi} = {_RUNTIME}.{unpack}({word})")
                    values.extend((lo, hi))
            packets[key] = values
        return values[j - first]

    def _lowered(self, node: Node, coords: Coords) -> str:
        import ast

        result, statements = self._lower_pointwise(node, coords)
        em = self.emitter
        if node is self.round_root:
            val = node.meta.get("val")
            dtype = val.dtype if isinstance(val, torch.Tensor) else None
            # (The packs take fp32: an fp64 value would round twice.)
            if dtype in PAIR_PACKS and not any(
                isinstance(value := source.meta.get("val"), torch.Tensor)
                and value.dtype == torch.float64
                for source in node.all_input_nodes
            ):
                cast_name = em.env.backend.dtype_str(dtype)
                # The cast is the result expression, or the last statement
                # the result names.
                if (
                    isinstance(result, ast.Name)
                    and statements
                    and isinstance(statements[-1], ast.Assign)
                    and len(statements[-1].targets) == 1
                    and isinstance(statements[-1].targets[0], ast.Name)
                    and statements[-1].targets[0].id == result.id
                ):
                    last = statements[-1].value
                    if (
                        isinstance(last, ast.Call)
                        and len(last.args) == 1
                        and not last.keywords
                        and ast.unparse(last.func) == cast_name
                    ):
                        statements.pop()
                        result = last.args[0]
                if (
                    isinstance(result, ast.Call)
                    and len(result.args) == 1
                    and not result.keywords
                    and ast.unparse(result.func) == cast_name
                ):
                    result = result.args[0]
        return self._emit_lowered(result, statements)


class Tcgen05MmaDagEmitter(MmaDagEmitterBase):
    """The tcgen05 renderer: the warp emitter's evaluator, addressing and
    pointwise machinery over TMEM-resident fragments (one row per epilogue
    thread, 64 columns per load) and UMMA-swizzled shared tiles."""

    # A windowed tile's TMA box lands its whole rows: the passes mask the
    # rows at and past the limit as they read them (``_Evaluator.tile_leaf``).
    masked_tile_windows = True

    def __init__(self, cg: GenerateAST, plan: MmaDagPlan) -> None:
        # The warp emitter's constructor builds mma.sync warp grids and the
        # ldmatrix tile map; this mode has neither, so set up the shared
        # state by hand.
        tc = plan.tcgen05
        assert tc is not None
        self.cg = cg
        self.df = cg.device_function
        self.env = CompileEnvironment.current()
        self.plan = plan
        self.tc = tc
        self.program = plan.program
        self.lines = []
        # ``cute_mma_dag_epilogue='split'`` (region programs): every warp
        # runs the epilogue over half of its rows' columns.
        self.split = tc.split_epilogue
        self.epilogue_warps = (
            TCGEN05_SPLIT_WARPS if self.split else TCGEN05_EPILOGUE_WARPS
        )
        # The issuing warp (``lead``): tensor-memory allocation, TMA and
        # MMA issue, commits.  Warp 0, unless the renderer names another.
        self.lead_warp = 0
        # Open ``row_guard`` blocks (lane-divergent ``if md_rowok:``): no
        # CTA-wide barrier may be emitted inside one.
        self.row_guards = 0
        self.indent = ""
        self.accesses = {access.node: access for access in self.program.accesses}
        self.base_vars = {}
        self.iter_vars = {}
        self.scalar_vars = {}
        self.gathered_once = {}
        self.deferred = []
        self._defined_tiles = set()
        # The warp emitter's loop state its ``bind`` / raw-ring helpers
        # consult: this mode's single loop is ``define_iteration_bases``'s
        # ``in_loop`` form and hoists its side loads through ``prefetched``.
        self.values = {}
        self.raw_stages = {}
        # The warp emitter's ring-slot aliases of vector loads
        # (``WarpMmaDagEmitter._ring_aliases``) have no subject here: this mode's
        # ring is TMA-fed and its side loads are hoisted through
        # ``prefetched``; every vector load keeps its global read.
        self.ring_aliases = {}
        self.ring_ready = set()
        self.zero_init_first_dots: set[Node] = set()
        # Line indices splitting a persistent launch's render into the
        # once-per-CTA setup, the tile body and the teardown.
        self.setup_end = 0
        self.teardown_start = 0
        # The in-place pass being rendered: its row-only values, one row per
        # lane (node -> register), and the packet rounds' row names -> the
        # first lane holding their rows and the chunks per row.
        self.row_lanes: dict[Node, str] = {}
        self.round_of: dict[str, tuple[int, int]] = {}
        # A persistent launch that issues the next tile's first ring slots
        # under this tile's epilogue (``plan_cross_tile``): the ring phase
        # base (iterations of the CTA's earlier tiles), the next tile's
        # virtual program id, and each tile coordinate name -> its value at
        # the next tile.
        self.phase_base: str | None = None
        self.next_pid: str | None = None
        self.next_coords: dict[str, str] = {}
        self.hoists = []
        # No aux ring in this mode; ``insert_line`` walks the anchors.
        self.aux_anchors = {}
        self.loop_entries = []
        self.name_depth = {}
        self.stored_storages = {
            _storage(store.access)
            for store in (*self.program.stores, *self.program.vec_stores)
        }
        self.overlaid_keys = set()
        self.overlaid_tiles = set()
        # Padded rows no live value meets (``value_bounds``): not the rows
        # of a vector that a reduction sums into a scalar
        # (``emit_scalar_reduce`` reads every row of its family).
        vec_slots, vec_leaves = self.program.vec_slots, self.program.vec_leaves
        summed = {
            axis.index
            for reduce in self.program.reduces
            if reduce.vec is not None
            and (axis := vec_slots[vec_leaves[reduce.vec]].axis) is not None
        }
        self.dead_rows = padded_fragment_rows(self.program) - summed
        # This mode renders its passes element by element.
        self.pairs = False
        self.packable_memo = {}
        self.redirect = None
        self.scope_path = []
        self.scope_count = 0
        self.lane_bases = {}
        # This mode spells every address out (its own addressing is TMA).
        self.fold_addresses = False
        self.early_prologues = {}
        self.early_issued = set()
        self.evaluator: _Evaluator = _PassEvaluator(self)
        # 16-byte packets of loop-invariant side vectors keyed by (load
        # node, half-row base, first column, other coordinates) -> the fp32
        # element registers; None: every element loads on its own.
        self.side_packets: dict[tuple[object, ...], list[str]] | None = None
        # Side vectors staged in shared memory as fp32 (``Tcgen05Plan.
        # side_stage``): load node -> the Int32 name of the buffer's
        # address, read only once ``side_ready`` (the staging and the CTA
        # barrier behind it are emitted).
        self.side_staged: dict[Node, str] = {}
        self.side_ready = False
        self.es = self.program.elem_bytes
        self.kind = "bf16" if self.program.dtype == torch.bfloat16 else "f16"
        self.sync = "cute.arch.barrier()"
        # Inside the pass warps' branch of a warp-specialized streamed loop
        # (``emit_ws_loop``): the MMA warp cannot reach the passes there,
        # so ``pass_guard`` emits no guard.
        self.pass_warps_branch = False
        # The loop body's thread count: the epilogue warps alone when the
        # pass warps run their own loop.
        self.loop_threads = (
            32 * TCGEN05_EPILOGUE_WARPS if tc.pass_warps else plan.threads
        )
        self.loop_var = "md_i"
        self.bounded_ordinal: str | None = None
        self.tensor_names: dict[Node, str] = {}
        # Name prefix of the fragment row vectors (``md_v{slot}_{chunk}``).
        self.vec = "md_v"
        # Side loads (decay scalars / rows) loaded one iteration ahead into
        # loop-carried registers: (load node, coords) -> register, and the
        # per-thread row names of the passes with their expressions / guards.
        self.prefetched: dict[tuple[Node, Coords], str] = {}
        self.recording: list[tuple[Node, Coords]] | None = None
        self.row_exprs: dict[str, tuple[str, str | None]] = {}
        # Iteration-ahead tables: pointwise values over the iteration's
        # vectors alone (a decay factor), computed one iteration ahead into
        # registers at the coordinates this thread evaluates them at --
        # (table node, site value, slot, swap) and (node, coords) -> register.
        self.table_nodes: dict[Node, int] = {}
        self.table_regs: dict[tuple[Node, Coords], str] = {}
        self.table_recording: list[tuple[Node, Coords]] | None = None
        self.computing_tables = False
        # The vector elements the tables read, (load node, coords) ->
        # register: loaded two iterations ahead (the compute runs under the
        # MMAs of the iteration before, a global load's latency exceeds it).
        self.table_loads: dict[tuple[Node, Coords], str] = {}
        self.table_load_recording: list[tuple[Node, Coords]] | None = None
        # Entry -> the window (a batch issue, or the iteration end = the
        # batch count) its next-iteration value is computed in: after the
        # last consumer of its table in the iteration; the loads reload in
        # the last window used.  Lookups serve the loop body only.
        self.table_entry_window: dict[tuple[Node, Coords], int] = {}
        self.table_reload_window = 0
        self.table_lookup = False
        # The epilogue's side loads with per-thread coordinates, loaded into
        # ``md_ex{i}`` under the last iteration's MMAs (or after the loop).
        self.epilogue_sites: list[tuple[Node, Coords]] = []
        self.epilogue_sites_in_loop = False
        # Epilogue commits issued so far (eacc phases).
        self.epilogue_commits = 0
        self.smem_bytes = tc.smem_bytes
        self.dot_index = {dot.node: i for i, dot in enumerate(self.program.dots)}
        # Register arrays holding a slot's row in the current block: the
        # tcgen05.ld vectors, or the arrays a derived value / rescale built.
        self.slot_regs: dict[int, str] = {}
        # Prefetched pair words of the derived values' tile inputs in the
        # current iteration: (load node, column) -> (word,) or (lo, hi).
        self.derived_words: dict[tuple[Node, int], tuple[str, ...]] = {}

    # -- fragment element model -------------------------------------------------

    def slot(self, index: int) -> SlotGeometry:
        return self.tc.slots[index]

    def row_var(self, slot: int) -> str:
        return f"md_row{self.slot(slot).rows}"

    def half_rows(self, slot: int) -> bool:
        return self.slot(slot).rows == 64

    def warp_cols(self, slot: int) -> int:
        """Columns of the fragment this thread's warp holds: the row, or
        half of it under the split epilogue (warps w and w + 4 share it)."""
        cols = self.slot(slot).cols
        return cols // 2 if self.split else cols

    def half_cols(self, slot: int) -> bool:
        """A 64-row fragment is read with ``tcgen05.ld.16x32bx2``: lanes 0-15
        of a warp hold the first half of their row's columns, lanes 16-31
        the second (``md_cb{slot}`` is the lane's first column), so every
        lane carries data (the ``32x32b`` shape leaves lanes 16-31 idle).
        The half must be a power of two of at least one 16-byte packet
        (``tcgen05_half_cols``; of the warp's half under the split)."""
        return tcgen05_half_cols(self.slot(slot).rows, self.warp_cols(slot))

    def local_cols(self, slot: int) -> int:
        """Columns of the fragment this thread holds."""
        geometry = self.slot(slot)
        return tcgen05_thread_cols(geometry.rows, geometry.cols, self.split)

    def has_cb(self, slot: int) -> bool:
        """Whether ``md_cb{slot}`` (this thread's first fragment column) is
        defined: the lane halves of a 64-row tile, every slot of the split
        epilogue (the warp pair's halves)."""
        return self.split or self.half_cols(slot)

    def col_expr(self, slot: int, j: int) -> str:
        """The fragment column of this thread's local column ``j``."""
        return f"(md_cb{slot} + {j})" if self.has_cb(slot) else str(j)

    def chunk_expr(self, slot: int, chunk: int, per_packet: int) -> str:
        """The 16-byte chunk of the row holding this thread's local packet
        ``chunk`` (``per_packet`` elements per chunk)."""
        if self.has_cb(slot):
            return f"(md_cb{slot} // {per_packet} + {chunk})"
        return str(chunk)

    def ld_chunks(self, slot: int) -> int:
        return -(-self.local_cols(slot) // TCGEN05_LD_COLS)

    def chunk_cols(self, slot: int, chunk: int) -> int:
        return min(TCGEN05_LD_COLS, self.local_cols(slot) - chunk * TCGEN05_LD_COLS)

    def ld_shape(self, slot: int) -> str:
        return '"16x32bx2"' if self.half_cols(slot) else '"32x32b"'

    def ld_offset(self, slot: int) -> str:
        """The half split-off keyword of the 16x32bx2 shape (empty otherwise):
        the second lane half's columns start one local row width in."""
        if self.half_cols(slot):
            return f", offset={self.local_cols(slot)}"
        return ""

    @contextlib.contextmanager
    def block(self, header: str | None) -> Iterator[None]:
        """A dynamic block (``header``, or none) with its own evaluator
        scope: values rendered inside a staged ``if`` are not visible after
        it, so nothing evaluated there may be reused outside."""
        self.evaluator.push()
        if header is None:
            yield
        else:
            with self.nest(header):
                yield
        self.evaluator.pop()

    def packets_aligned(self, access: Access) -> bool:
        """Whether 16-byte packets along the one tile dim of side vector
        ``access`` start at 16-byte addresses: a proven base, a unit stride
        along the dim, every other stride a multiple of 16 bytes, and every
        tile base along the dim (a root tile's begin, the cluster rank's
        slice) a multiple of the packet's elements."""
        from .memory_ops import cute_tensor_base_is_aligned

        es = access.dtype.itemsize
        per_packet = 16 // es
        if access.tile_dim_strides != (1,):
            return False
        if not cute_tensor_base_is_aligned(self.env, access.fake, 16):
            return False
        if any((stride * es) % 16 for stride in access.strides if stride != 1):
            return False
        for subscript in access.subscripts:
            if subscript.kind != "axis":
                continue
            if subscript.offset is not None:
                # A uniform offset along the dim: not proven a packet multiple.
                return False
            axis = subscript.axis
            assert axis is not None
            if axis.kind == AXIS_LEAD:
                continue
            if self.plan.size(axis) % per_packet:
                return False
        return True

    @contextlib.contextmanager
    def row_guard(self, slot: int) -> Iterator[None]:
        """The epilogue-warp lanes that own a row of ``slot`` (lanes 16-31
        duplicate rows of a 64-row fragment and never store).  The block is
        lane-divergent: ``row_guards`` counts the open ones so a vector
        relayout (two epilogue barriers) declines inside."""
        guard = self.half_rows(slot) and not self.half_cols(slot)
        if not guard:
            with self.block(None):
                yield
            return
        self.row_guards += 1
        try:
            with self.block("if md_rowok:"):
                yield
        finally:
            self.row_guards -= 1

    def reg(self, slot: int, *key: object) -> str:
        chunk, j = key
        prefix = self.slot_regs.get(slot, f"{self.vec}{slot}_")
        return f"{prefix}{chunk}[{j}]"

    def element_coords(
        self, node: Node, slot: int, col: int, swap: bool = False
    ) -> Coords:
        """Positional coordinates of ``node`` for the element of fragment
        ``slot`` at this thread's row and column ``col``."""
        shape = _shape(node)
        positions = [
            i
            for i, size in enumerate(shape)
            if not (isinstance(size, int) and size == 1)
            and not self._is_lead_dim(node, i)
        ]
        if len(positions) != 2:
            raise _decline(f"{node.name} is not a two-dim fragment value")
        coords = ["0"] * len(shape)
        row = self.row_var(slot)
        column = self.col_expr(slot, col)
        first, second = (column, row) if swap else (row, column)
        coords[positions[0]] = first
        coords[positions[1]] = second
        return tuple(coords)

    def rescales(self, dot: Dot) -> bool:
        """The dot accumulates onto a pointwise DAG over a fragment (not the
        fragment itself)."""
        acc = dot.acc
        return acc is not None and strip_new_vars(acc) is not dot.acc_frag

    def lead(self) -> str:
        """The header of a block only the issuing warp runs."""
        return f"if md_warp == {self.lead_warp}:"

    def prepares(self, dot: Dot) -> bool:
        """The dot's accumulator slot must be written before the issue: a
        rescale, or a fragment accumulated into another slot."""
        return dot.acc_frag is not None and (
            self.rescales(dot) or dot.slot != dot.acc_slot
        )

    # -- shared tile addressing -----------------------------------------------

    def ring_base(self, stage: str) -> str:
        return f"md_s0 + ({stage}) * {self.tc.stage_bytes}"

    def tile_base(self, tile: Tcgen05Tile, stage: str) -> str:
        """Byte base of the tile: ring slot ``stage`` for loop tiles, the
        fixed region otherwise."""
        if tile.region == REGION_LOOP:
            return f"{self.ring_base(stage)} + {tile.offset}"
        return f"md_s0 + {self.tc.fixed_offset + tile.offset}"

    def tile_address(self, tile: Tcgen05Tile, stage: str, prow: str, pch: str) -> str:
        """Byte address of 16-byte chunk ``pch`` of row ``prow`` of the tile
        (UMMA layout: whole swizzle atoms side by side as slabs, the atom's
        XOR swizzle inside)."""
        cpa = tile.chunks_per_atom
        if tile.slabs == 1:
            slab = "0"
            local = pch
        else:
            slab = f"({pch} // {cpa})"
            local = f"({pch} % {cpa})"
        if tile.swizzle == ATOM_32B_SWIZZLE:
            # 32-byte units XOR the row mod 4: the 16-byte chunk index
            # XORs with twice it.
            swz = f"(({local}) ^ ((({prow}) % 4) * 2))"
        else:
            swz = _swizzled_chunk(prow, local, cpa)
        terms = [
            self.tile_base(tile, stage),
            f"{prow} * {tile.atom_bytes}",
            f"{swz} * 16",
        ]
        if slab != "0":
            terms.append(f"{slab} * {tile.slab_bytes}")
        return " + ".join(terms)

    def raw_address(self, tile: Tcgen05Tile, stage: str, prow: str, pch: str) -> str:
        if tile.region == REGION_LOOP:
            base = f"{self.ring_base(stage)} + {tile.raw_offset}"
        else:
            base = f"md_s0 + {self.tc.fixed_offset + tile.raw_offset}"
        return f"{base} + {prow} * {tile.raw_row_bytes} + {pch} * 16"

    def desc(self, name: str, tile: Tcgen05Tile, stage: str, k_major: bool) -> None:
        self.emit(
            f"{name} = {_PRIMS}.Tcgen05SmemDesc.build({self.tile_base(tile, stage)}, "
            f"leading_byte_offset={tile.leading_byte_offset(k_major)}, "
            f"stride_byte_offset={tile.stride_byte_offset}, "
            f"layout={_PRIMS}.Tcgen05SmemSwizzle.{_DESC_SWIZZLE[tile.swizzle]})"
        )

    def packets(
        self,
        count: int,
        threads: int,
        idx_base: str,
        cpr: int,
        body: object,
        tag: str | None = None,
    ) -> None:
        """``body(prow, pch)`` for every 16-byte packet this thread owns of a
        ``count``-packet tile, round-robin over ``threads`` threads.  With a
        ``tag`` the row / chunk names are fixed per repetition (the passes:
        their side loads are then addressable one iteration ahead)."""
        for rep in range(-(-count // threads)):
            idx = f"({rep * threads} + {idx_base})" if rep else idx_base
            guard = f"{idx} < {count}" if count < (rep + 1) * threads else None
            nest = self.nest(f"if {guard}:") if guard else None
            if nest is not None:
                nest.__enter__()
            self.evaluator.push()
            if tag is None:
                prow = self.bind("md_prow", f"{idx} // {cpr}")
                pch = self.bind("md_pch", f"{idx} % {cpr}")
            else:
                prow, pch = f"md_pr_{tag}_{rep}", f"md_pc_{tag}_{rep}"
                self.emit(f"{prow} = {idx} // {cpr}")
                self.emit(f"{pch} = {idx} % {cpr}")
                self.row_exprs[prow] = (f"({idx} // {cpr})", guard)
            body(prow, pch)  # type: ignore[operator]
            self.evaluator.pop()
            if nest is not None:
                nest.__exit__(None, None, None)

    def packet_rounds(
        self, count: int, threads: int, idx_base: str, cpr: int, tag: str
    ) -> list[tuple[str, str, str | None]]:
        """``(prow, pch, guard)`` of every packet round of a ``count``-packet
        tile over ``threads`` threads, the row / chunk names fixed per round
        (``packets`` with a tag) and defined up front; only the last round
        can be partial (its guard)."""
        rounds: list[tuple[str, str, str | None]] = []
        for rep in range(-(-count // threads)):
            idx = f"({rep * threads} + {idx_base})" if rep else idx_base
            guard = f"{idx} < {count}" if count < (rep + 1) * threads else None
            prow, pch = f"md_pr_{tag}_{rep}", f"md_pc_{tag}_{rep}"
            self.emit(f"{prow} = {idx} // {cpr}")
            self.emit(f"{pch} = {idx} % {cpr}")
            self.row_exprs[prow] = (f"({idx} // {cpr})", guard)
            rounds.append((prow, pch, guard))
        return rounds

    def emit_pipelined_pass(
        self,
        rounds: Sequence[tuple[str, str, str | None]],
        load: object,
        rewrite: object,
    ) -> None:
        """The packet rounds of an in-place / convert pass as every full
        round's ``load(prow, pch) -> state`` first, then every round's
        ``rewrite(state, prow, pch)``: the compiler cannot tell the packets
        of one shared tile apart, so a store ahead of the next round's load
        serializes the rounds on the shared-memory latency (the gated
        fwd_h_delta pass cost 156 of 434 us at s2 that way), in groups of
        ``TCGEN05_PASS_ROUNDS`` rounds (the live words).  A partial last
        round runs under its guard, load and rewrite together."""
        full = [r for r in rounds if r[2] is None]
        for start in range(0, len(full), TCGEN05_PASS_ROUNDS):
            group = full[start : start + TCGEN05_PASS_ROUNDS]
            states = [load(prow, pch) for prow, pch, _guard in group]  # type: ignore[operator]
            for state, (prow, pch, _guard) in zip(states, group, strict=True):
                self.evaluator.push()
                rewrite(state, prow, pch)  # type: ignore[operator]
                self.evaluator.pop()
        for prow, pch, guard in rounds[len(full) :]:
            with self.nest(f"if {guard}:"):
                self.evaluator.push()
                rewrite(load(prow, pch), prow, pch)  # type: ignore[operator]
                self.evaluator.pop()

    # -- TMA ------------------------------------------------------------------------

    def tma_coords(self, spec: TmaSpec, loop_value: str, slab: int) -> list[str]:
        """TMA coordinates (innermost first) of slab ``slab`` of the tile
        of iteration ``loop_value``."""
        access = spec.access
        loop_axis = self.program.loop_axis
        coords = []
        for position, dim in enumerate(spec.dims):
            subscript = access.subscripts[dim]
            if subscript.kind == "scalar":
                value = self.scalar(subscript, loop_value)
            else:
                axis = subscript.axis
                assert axis is not None
                if subscript.window is not None:
                    # The window's rows: the box lands at the runtime row
                    # offset (rows past the tensor's end zero-fill; rows at
                    # and past the limit are masked where the tile is read).
                    value = self.scalar_vars[subscript.window.offset.node]
                elif axis.kind == AXIS_RDIM:
                    value = "0"
                elif axis is loop_axis:
                    value = f"({loop_value}) * {self.plan.size(axis)}"
                else:
                    value = self.axis_base(axis)
                if subscript.offset is not None:
                    value = f"{value} + {self.uniform(subscript.offset, {})}"
            if position == spec.slab_dim and slab:
                value = f"{value} + {slab * spec.slab_elems}"
            coords.append(f"cutlass.Int32({value})")
        return coords

    def emit_tma_issue(self, loop_value: str, stage: str) -> None:
        """One elected thread: expect the ring slot's bytes and issue every
        box of iteration ``loop_value`` into ring slot ``stage``."""
        tc = self.tc
        specs = [t.tma or t.raw_tma for t in tc.loop_tiles]
        self.emit(
            f"{_PRIMS}.mbarrier_arrive_expect_tx(md_full + ({stage}), {tc.tx_bytes})"
        )
        for spec in specs:
            if spec is None:
                continue
            for slab in range(spec.slabs):
                dst = (
                    f"md_smem + (({stage}) * {tc.stage_bytes} + "
                    f"{spec.offset + slab * spec.slab_bytes})"
                )
                coords = ", ".join(self.tma_coords(spec, loop_value, slab))
                self.emit(
                    f"{_PRIMS}.cp_async_bulk_tensor_shared_cta_global({dst}, "
                    f"{spec.param}.get_ptr(), [{coords}], md_full + ({stage}))"
                )

    def emit_epilogue_tma_issue(self, *, next_tile: bool = False) -> None:
        """One elected thread: the epilogue operand tiles, on ``efull``
        (``next_tile``: the next tile's, at its coordinates)."""
        tc = self.tc
        self.emit(
            f"{_PRIMS}.mbarrier_arrive_expect_tx(md_efull, {tc.epilogue_tx_bytes})"
        )
        for tile in tc.epilogue_tiles:
            spec = tile.tma or tile.raw_tma
            if spec is None:
                continue
            for slab in range(spec.slabs):
                dst = f"md_smem + {tc.fixed_offset + spec.offset + slab * spec.slab_bytes}"
                coords = ", ".join(
                    self.next_tile(c) if next_tile else c
                    for c in self.tma_coords(spec, self.loop_var, slab)
                )
                self.emit(
                    f"{_PRIMS}.cp_async_bulk_tensor_shared_cta_global({dst}, "
                    f"{spec.param}.get_ptr(), [{coords}], md_efull)"
                )

    def emit_next_tile_epilogue_issue(self) -> None:
        """A cross-tile persistent launch, behind the tile's end barrier
        (every reader of this tile's epilogue tiles is done -- the epilogue
        dot was waited -- and ``md_efull`` was re-armed and published): one
        elected thread issues the next tile's epilogue operand tiles, so
        they land under the next tile's loop."""
        from ..program_id import PersistentProgramIDs

        pid = self.df.pid
        assert isinstance(pid, PersistentProgramIDs)
        with (
            self.nest(self.lead()),
            self.nest(f"if {_PRIMS}.elect_sync():"),
            self.nest(f"if md_npid < {pid.total_pids_var}:"),
        ):
            self.emit_epilogue_tma_issue(next_tile=True)

    # -- operand passes -----------------------------------------------------------

    def fold_root(self, value: Node) -> None:
        """Fold the rounding of ``value``'s pointwise root (below its views)
        into the pack that consumes the evaluated elements.

        The passes and the exchange / store packing keep 16-bit elements as
        the fp32 values they exactly are and let the final ``pack`` round
        once: the chain's trailing cast to the 16-bit dtype is the same
        round-to-nearest-even, so it is dropped, and every op in between
        computes in fp32 on fp32 inputs (the DSL promotes a 16-bit operand of
        a mixed op the same way).  This spares the scalar ``cvt`` round
        trips the re-typed leaves cost (the XU pipe serialized the chain).
        """
        # The root is the node the evaluator lowers: a loop placeholder
        # aliasing a value of the enclosing region (``program.aliases``; a
        # 16-bit operand converted at the root and read by a loop's dots)
        # resolves to that value first, as ``_Evaluator.evaluate`` resolves
        # it, so the fold finds the same node (``_mask_to`` stays: a masked
        # root is not folded).
        aliases = self.program.aliases
        root = strip_new_vars(value)
        while True:
            if root in aliases:
                root = strip_new_vars(aliases[root])
            elif _is_swap_permute(root) or added_dims(root) is not None:
                root = strip_new_vars(cast("Node", root.args[0]))
            else:
                break
        assert isinstance(self.evaluator, _PassEvaluator)
        self.evaluator.round_root = root

    def pass_value(self, operand: Operand) -> Node:
        self.fold_root(operand.value)
        return operand.value

    def emit_sync_pass(
        self, tile: Tcgen05Tile, stage: str, idx_base: str, threads: int
    ) -> None:
        """Cooperative pass for a source TMA cannot fetch: element pairs
        straight from global memory through the pointwise DAG into the
        swizzled operand tile."""
        operand = tile.operand
        load = operand.load
        assert load is not None
        es = tile.elem_bytes
        pairs = tile.rows * tile.cols // 2
        cpp = tile.cols // 2
        paired = self.pairs_aligned(load, operand.cols_pos)
        load_es = load.dtype.itemsize
        row_stride = load.tile_dim_strides[operand.rows_pos] * load_es
        value = self.pass_value(operand)
        self.hoist_scalars(value)
        tag = tile.tag
        for rep in range(-(-pairs // threads)):
            idx = f"({rep * threads} + {idx_base})" if rep else idx_base
            guard = f"{idx} < {pairs}" if pairs < (rep + 1) * threads else None
            nest = self.nest(f"if {guard}:") if guard else None
            if nest is not None:
                nest.__enter__()
            self.evaluator.push()
            prow, pcol = f"md_spr_{tag}_{rep}", f"md_spc_{tag}_{rep}"
            self.emit(f"{prow} = {idx} // {cpp}")
            self.emit(f"{pcol} = {idx} % {cpp}")
            self.row_exprs[prow] = (f"({idx} // {cpp})", guard)
            address = (
                f"{self.iter_vars[load.node]} + cutlass.Int64({prow}) * {row_stride} "
                f"+ cutlass.Int64({pcol}) * {2 * load_es}"
            )
            lo, hi = self.pair_load(
                address, load.dtype, paired, readonly=self.readonly(load)
            )
            if load.dtype in (torch.int8, torch.uint8):
                self.set_tile_leaf(load, 0, lo)
                self.set_tile_leaf(load, 1, hi)
            else:
                self.evaluator.tile_leaves[(load.node, 0)] = lo
                self.evaluator.tile_leaves[(load.node, 1)] = hi
            values = []
            for half in range(2):
                self.evaluator.element = half
                col = f"(2 * {pcol} + {half})" if half else f"(2 * {pcol})"
                values.append(
                    self.evaluator.unrounded(
                        value, self.tile_coords(operand, prow, col)
                    )
                )
            self.evaluator.element = None
            per_chunk = 16 // es
            chunk = f"({pcol} // {per_chunk // 2})"
            within = f"({pcol} % {per_chunk // 2}) * {2 * es}"
            self.emit(
                f"{_RUNTIME}.sts_b32({self.tile_address(tile, stage, prow, chunk)} + {within}, "
                f"{self.pack(values[0], values[1], operand.dtype)})"
            )
            self.evaluator.pop()
            if nest is not None:
                nest.__exit__(None, None, None)

    def emit_packet_pass(
        self, tile: Tcgen05Tile, stage: str, idx_base: str, threads: int
    ) -> None:
        """The rows of a tile at computed indices (``RowGather``), which no
        tensor-map box fetches: every thread copies its round-robin share of
        their 16-byte packets into the operand tile, zeros where a row's mask
        says so.  They are asynchronous copies, waited for behind the last
        one, so the rows arrive together."""
        load = tile.operand.load
        assert load is not None and load.gather is not None
        rows_pos = tile.operand.rows_pos
        row_stride = load.tile_dim_strides[rows_pos] * load.dtype.itemsize
        cpr = tile.cols * tile.elem_bytes // 16

        def body(prow: str, pch: str) -> None:
            row, mask = self.gathered(load, prow)
            target = self.tile_address(tile, stage, prow, pch)
            source = (
                f"{self.iter_vars[load.node]} + {row} * {row_stride} "
                f"+ cutlass.Int64({pch} * 16)"
            )
            if mask is None:
                self.emit(f"{_RUNTIME}.cp_async_16({target}, {source})")
                return
            size = self.bind(
                "md_zf", f"cutlass.Int32(16) if {mask} else cutlass.Int32(0)"
            )
            self.emit(f"{_RUNTIME}.cp_async_16_zfill({target}, {source}, {size})")

        self.packets(tile.rows * cpr, threads, idx_base, cpr, body)
        self.emit("cute.arch.cp_async_commit_group()")
        self.emit("cute.arch.cp_async_wait_group(0)")

    def emit_inplace_pass(
        self, tile: Tcgen05Tile, stage: str, idx_base: str, threads: int
    ) -> None:
        """Rewrite the landed tile's packets through the pointwise DAG in
        place (every thread its round-robin share)."""
        operand = tile.operand
        load = operand.load
        assert load is not None
        # The tile's own dtype: a region program mixes dots (wy: a bf16 kk
        # dot ahead of the tf32 chain), so the program-wide kind is not it.
        unpack = "unpack_f16x2" if load.dtype == torch.float16 else "unpack_bf16x2"
        value = self.pass_value(operand)
        self.hoist_scalars(value)

        def packet_load(prow: str, pch: str) -> tuple[str, list[str]]:
            address = self.bind("md_pa", self.tile_address(tile, stage, prow, pch))
            words = [self.df.new_var("md_w") for _ in range(4)]
            self.emit(f"{', '.join(words)} = {_RUNTIME}.lds_v4_b32({address})")
            return address, words

        def rewrite(state: tuple[str, list[str]], prow: str, pch: str) -> None:
            address, words = state
            for q, word in enumerate(words):
                lo, hi = self.df.new_var("md_lo"), self.df.new_var("md_hi")
                self.emit(f"{lo}, {hi} = {_RUNTIME}.{unpack}({word})")
                self.evaluator.tile_leaves[(load.node, 2 * q)] = lo
                self.evaluator.tile_leaves[(load.node, 2 * q + 1)] = hi
            packed = []
            for q in range(4):
                values = []
                for e in (2 * q, 2 * q + 1):
                    self.evaluator.element = e
                    coords = self.tile_coords(operand, prow, f"({pch} * 8 + {e})")
                    # The pack rounds: a 16-bit root cast, or a where over
                    # one, hands it the fp32 value (``unrounded``).
                    values.append(self.evaluator.unrounded(value, coords))
                self.evaluator.element = None
                packed.append(self.pack(values[0], values[1], operand.dtype))
            self.emit(f"{_RUNTIME}.sts_v4_b32({address}, {', '.join(packed)})")

        cpr = tile.chunks_per_row
        rounds = self.packet_rounds(tile.rows * cpr, threads, idx_base, cpr, tile.tag)
        self.emit_row_lanes(tile, value, rounds, idx_base, threads)
        self.emit_pipelined_pass(rounds, packet_load, rewrite)
        self.row_lanes, self.round_of = {}, {}

    def row_only_roots(
        self, tile: Tcgen05Tile, value: Node
    ) -> list[tuple[Node, int, int]]:
        """The maximal sub-values of the pass value ``value`` that vary only
        with the shared tile's row (a decay of the K position: loads of side
        vectors along that axis and uniform scalars, never the tile itself):
        ``(node, row dim, rank)``."""
        from ...language import memory_ops

        operand = tile.operand
        source = operand.load.node if operand.load is not None else None
        probe = self.tile_coords(operand, "md_probe_row", "md_probe_col")
        if source is None or "md_probe_row" not in probe:
            return []
        row_block = self.env.resolve_block_id(
            _shape(operand.value)[probe.index("md_probe_row")]
        )
        if row_block is None:
            return []
        row_block = self.env.canonical_block_id(row_block)
        free: dict[Node, tuple[bool, bool]] = {}

        def facts(node: Node) -> tuple[bool, bool]:
            """(free of the tile, reads a side load)."""
            if node not in free:
                if node is source:
                    free[node] = (False, True)
                else:
                    inputs = [facts(n) for n in node.all_input_nodes]
                    free[node] = (
                        all(f for f, _ in inputs),
                        _is_call(node, memory_ops.load) or any(r for _, r in inputs),
                    )
            return free[node]

        roots: list[tuple[Node, int, int]] = []
        seen: set[Node] = set()

        def visit(node: Node) -> None:
            if node in seen or node.op != "call_function":
                return
            seen.add(node)
            val = node.meta.get("val")
            if isinstance(val, torch.Tensor):
                shape = _shape(node)
                dims = [
                    i
                    for i, size in enumerate(shape)
                    if not (isinstance(size, int) and size == 1)
                ]
                if len(dims) == 1 and all(facts(node)):
                    block = self.env.resolve_block_id(shape[dims[0]])
                    if (
                        block is not None
                        and self.env.canonical_block_id(block) == row_block
                    ):
                        roots.append((node, dims[0], len(shape)))
                        return
            for inp in node.all_input_nodes:
                visit(inp)

        visit(value)
        return roots

    def emit_row_lanes(
        self,
        tile: Tcgen05Tile,
        value: Node,
        rounds: Sequence[tuple[str, str, str | None]],
        idx_base: str,
        threads: int,
    ) -> None:
        """Evaluate the pass value's row-only sub-values once per row: a
        warp's packet round ``j`` covers ``32 / cpr`` consecutive rows, so
        with at most 32 rows over all its rounds lane ``l`` computes the row
        of round ``l // (32 / cpr)``, slot ``l % (32 / cpr)`` (its side
        loads prefetched like the packets'), and every packet reads it with
        one shuffle.  Same values (the same expression at the same row),
        ``cpr`` times fewer side loads and transcendentals."""
        cpr = tile.chunks_per_row
        count = len(rounds)
        if (
            threads % 32
            or 32 % cpr
            or any(guard is not None for _prow, _pch, guard in rounds)
        ):
            return
        per = 32 // cpr
        if count * per > 32:
            return
        roots = self.row_only_roots(tile, value)
        if not roots:
            return
        name = f"md_lr_{tile.tag}"
        expr = (
            f"(md_lane // {per}) % {count} * {threads // cpr} "
            f"+ ({idx_base}) // 32 * {32 // cpr} + md_lane % {per}"
        )
        self.emit(f"{name} = {expr}")
        self.row_exprs[name] = (f"({expr})", None)
        for node, dim, rank in roots:
            coords = tuple(name if d == dim else "0" for d in range(rank))
            self.row_lanes[node] = self.evaluator.evaluate(node, coords)
        for rep, (prow, _pch, _guard) in enumerate(rounds):
            self.round_of[prow] = (rep * per, cpr)

    def emit_byte_convert_pass(
        self, tile: Tcgen05Tile, stage: str, idx_base: str, threads: int
    ) -> None:
        """Convert sixteen raw bytes into two swizzled 16-bit packets."""
        operand = tile.operand
        load = operand.load
        assert load is not None and load.dtype in (torch.int8, torch.uint8)
        assert tile.elem_bytes == 2 and tile.route == ROUTE_CONVERT
        value = self.pass_value(operand)
        self.hoist_scalars(value)
        raw_cpr = tile.raw_row_bytes // 16

        def packet_load(prow: str, pch: str) -> list[str]:
            words = [self.df.new_var("md_w") for _ in range(4)]
            self.emit(
                f"{', '.join(words)} = {_RUNTIME}.lds_v4_b32({self.raw_address(tile, stage, prow, pch)})"
            )
            return words

        def rewrite(words: list[str], prow: str, pch: str) -> None:
            self.set_byte_packet(load, words)
            packed = []
            for q in range(8):
                pair = []
                for e in (2 * q, 2 * q + 1):
                    self.evaluator.element = e
                    coords = self.tile_coords(operand, prow, f"({pch} * 16 + {e})")
                    pair.append(self.evaluator.unrounded(value, coords))
                self.evaluator.element = None
                packed.append(self.pack(pair[0], pair[1], operand.dtype))
            for half in range(2):
                chunk = f"({pch} * 2 + {half})"
                self.emit(
                    f"{_RUNTIME}.sts_v4_b32({self.tile_address(tile, stage, prow, chunk)}, "
                    f"{', '.join(packed[4 * half : 4 * half + 4])})"
                )

        self.emit_pipelined_pass(
            self.packet_rounds(
                tile.rows * raw_cpr, threads, idx_base, raw_cpr, tile.tag
            ),
            packet_load,
            rewrite,
        )

    def emit_convert_pass(
        self, tile: Tcgen05Tile, stage: str, idx_base: str, threads: int
    ) -> None:
        """Rewrite the raw fp32 tile (linear rows) through the pointwise DAG
        into the 16-bit swizzled operand tile."""
        operand = tile.operand
        load = operand.load
        assert load is not None
        if load.dtype in (torch.int8, torch.uint8):
            self.emit_byte_convert_pass(tile, stage, idx_base, threads)
            return
        value = self.pass_value(operand)
        self.hoist_scalars(value)
        raw_cpr = tile.raw_row_bytes // 16
        es = tile.elem_bytes

        def packet_load(prow: str, pch: str) -> list[str]:
            raws = [self.df.new_var("md_f") for _ in range(4)]
            self.emit(
                f"{', '.join(raws)} = {_RT}.lds_v4_f32({self.raw_address(tile, stage, prow, pch)})"
            )
            return raws

        def rewrite(raws: list[str], prow: str, pch: str) -> None:
            for e, raw in enumerate(raws):
                self.evaluator.tile_leaves[(load.node, e)] = raw
            packed = []
            for q in range(2):
                pair = []
                for e in (2 * q, 2 * q + 1):
                    self.evaluator.element = e
                    coords = self.tile_coords(operand, prow, f"({pch} * 4 + {e})")
                    pair.append(self.evaluator.unrounded(value, coords))
                self.evaluator.element = None
                packed.append(self.pack(pair[0], pair[1], operand.dtype))
            # Raw packet p holds columns 4p..4p+3: 16-bit chunk p // 2, byte
            # offset 8 * (p % 2) within it.
            chunk = f"({pch} // 2)"
            self.emit(
                f"{_RUNTIME}.sts_v2_b32({self.tile_address(tile, stage, prow, chunk)} "
                f"+ ({pch} % 2) * {4 * es}, {', '.join(packed)})"
            )

        self.emit_pipelined_pass(
            self.packet_rounds(
                tile.rows * raw_cpr, threads, idx_base, raw_cpr, tile.tag
            ),
            packet_load,
            rewrite,
        )

    def pass_guard(self, threads: int) -> str | None:
        """The ``if`` header confining a packet partition over the config's
        ``threads`` threads (``md_tidx`` round-robin) to those threads where
        the launch has one more warp (``MmaDagPlan.mma_warp``): the MMA warp
        owns no packet -- a full round would hand its threads the packets
        past the tile's count -- so every pass and drain it reaches runs
        under this guard, the CTA barriers around them outside it.  None
        where the partition spans the launch, and inside the pass warps'
        branch of a warp-specialized loop (``pass_warps_branch``)."""
        plan = self.plan
        if plan.mma_warp and threads == plan.threads and not self.pass_warps_branch:
            return f"if md_tidx < {threads}:"
        return None

    def emit_passes(
        self,
        tiles: Sequence[Tcgen05Tile],
        stage: str,
        wait: str | None,
        idx_base: str,
        threads: int,
        fence: bool = True,
    ) -> bool:
        """Every pass of ``tiles`` by the ``threads`` threads with local
        index ``idx_base``: ``wait`` (the TMA of in-place rewrites), the
        passes, then publish the generic writes to the async proxy (unless
        a later fence of the same threads precedes the reading batch).
        Under ``pass_guard`` the passes (and their internal barrier, a
        named barrier over the pass threads) run on the pass threads alone;
        the wait stays with every thread.

        Returns whether ``wait`` was emitted. It is only where a pass
        rewrites what the TMA delivered; a tile the TMA delivers and no
        pass touches is still in flight behind passes that only write
        other tiles, and its readers are the caller's to hold back."""
        waited = wait is not None and any(self.rewrites(tile) for tile in tiles)
        if waited:
            assert wait is not None
            self.emit(wait)
        guard = self.pass_guard(threads)
        sync = self.sync
        if guard is not None:
            self.sync = (
                f"cute.arch.barrier(barrier_id={PASS_BARRIER_ID}, "
                f"number_of_threads={threads})"
            )
        try:
            with self.block(guard) if guard else contextlib.nullcontext():
                for tile in tiles:
                    if tile.route == ROUTE_SYNC:
                        load = tile.operand.load
                        assert load is not None
                        if load.gather is not None:
                            self.emit_packet_pass(tile, stage, idx_base, threads)
                        else:
                            self.emit_sync_pass(tile, stage, idx_base, threads)
                    elif tile.route == ROUTE_INPLACE:
                        self.emit_inplace_pass(tile, stage, idx_base, threads)
                    elif tile.route == ROUTE_CONVERT:
                        self.emit_convert_pass(tile, stage, idx_base, threads)
                    elif tile.route == ROUTE_DERIVED:
                        self.emit_derived_pass(tile, stage, idx_base, threads)
                    elif self.row_limited(tile):
                        self.emit_limit_pass(tile, stage, idx_base, threads)
                if fence:
                    self.emit('cute.arch.fence_proxy(kind="async.shared", space="cta")')
        finally:
            self.sync = sync
        return waited

    def emit_derived_pass(
        self, tile: Tcgen05Tile, stage: str, idx_base: str, threads: int
    ) -> None:
        """A pass chain's operand tile from its staged sources: the region
        renderer's (the single-loop emitter plans none)."""
        raise _decline(f"operand {tile.operand.value.name}: no derived operand pass")

    def has_passes(self, tiles: Sequence[Tcgen05Tile]) -> bool:
        return any(
            tile.route in (ROUTE_SYNC, ROUTE_INPLACE, ROUTE_CONVERT, ROUTE_DERIVED)
            or self.row_limited(tile)
            for tile in tiles
        )

    def row_limited(self, tile: Tcgen05Tile) -> bool:
        """Whether the tile's TMA lands rows that do not exist: a
        row-mapped load under row limits (``RowLimit``: the keys of a page
        tile at or past the sequence's length) on the direct route, whose
        boxes fetch whole pages.  The limit pass zeroes those rows."""
        load = tile.operand.load
        return (
            tile.route == ROUTE_DIRECT
            and load is not None
            and load.row_map is not None
            and bool(self.pass_limits(load))
        )

    def value_bounds(self, node: Node, coords: Coords) -> str | None:
        """``MmaDagEmitterBase.value_bounds`` without the padded rows that
        fragments run along (``padded_fragment_rows``: the query rows of a
        head group that is not a power of two past its ``G * q_block``).
        Such a row meets no other row -- no dot contracts over it, no
        reduction runs along it, no fragment has it as its columns -- and
        nothing stores it, so the fill of its elements ahead of a reduction
        or a dot (a select per score of every iteration) changes no live
        value.  A row vector that a reduction sums into a scalar keeps its
        fill (``dead_rows``).  (The warp mode keeps the fill.)"""
        terms = []
        for position in range(len(_shape(node))):
            axis = self.axis_of_dim(node, position)
            if (
                axis is not None
                and self.plan.ragged(axis)
                and axis.index not in self.dead_rows
            ):
                terms.append(self.in_bounds(axis, coords[position]))
        return " and ".join(terms) if terms else None

    def row_extent(self, access: Access) -> int | None:
        """The rows of row-mapped ``access`` that exist at most, where its
        tile holds more (``padded_folded_rows``: 96 rows of a head group of
        three at 32 tokens, on a 128-row tile); None: any row may exist."""
        rows = access.dims[0]
        if self.plan.size(rows) == rows.extent:
            return None
        return rows.extent

    def row_limits_guard(
        self, access: Access, row: str, values: dict[int, str] | None = None
    ) -> str | None:
        """``MmaDagEmitterBase.row_limits_guard``, with the rows of a padded
        folded tile past its parts' rows (``row_extent``) dead as well: no
        box fills them, nothing reads them into an output and no store
        writes them."""
        guard = super().row_limits_guard(access, row, values)
        extent = self.row_extent(access)
        if extent is None:
            return guard
        if row.isdigit():
            if int(row) < extent:
                return guard
            return "False"
        bound = f"({row} < {extent})"
        return bound if guard is None else f"{bound} and {guard}"

    def pass_limits(self, load: Access) -> tuple[RowLimit, ...]:
        """The row limits of a row-mapped load that a pass over its landed
        tile has to apply (the region renderer's boxes apply some
        themselves: ``Tcgen05RegionMmaDagEmitter.pass_limits``)."""
        assert load.row_map is not None
        return load.row_map.limits

    def rewrites(self, tile: Tcgen05Tile) -> bool:
        """Whether a pass rewrites what the tile's TMA delivered (the pass
        waits for the transaction first)."""
        return tile.route in (
            ROUTE_INPLACE,
            ROUTE_CONVERT,
            ROUTE_DERIVED,
        ) or self.row_limited(tile)

    def emit_limit_pass(
        self, tile: Tcgen05Tile, stage: str, idx_base: str, threads: int
    ) -> None:
        """Zero the landed rows at or past the row limits of the tile's
        load (``row_limited``): the source reads them as zero.  The rows a
        limit drops are the tile's last ones, so the pass runs only where
        the last row does not exist -- one uniform test per tile -- and
        each thread clears the 16-byte packets of its round-robin share
        that sit in such a row (a whole row is zero under any swizzle)."""
        load = tile.operand.load
        assert load is not None
        whole = self.row_limits_guard(
            load, str((self.row_extent(load) or tile.rows) - 1)
        )
        assert whole is not None
        cpr = tile.chunks_per_row
        zero = "cutlass.Uint32(0)"

        def body(prow: str, pch: str) -> None:
            exists = self.row_limits_guard(load, prow)
            with self.nest(f"if not ({exists}):"):
                self.emit(
                    f"{_RUNTIME}.sts_v4_b32({self.tile_address(tile, stage, prow, pch)}, "
                    f"{zero}, {zero}, {zero}, {zero})"
                )

        with self.nest(f"if not ({whole}):"):
            self.packets(tile.rows * cpr, threads, idx_base, cpr, body)

    def late_pass_windows(
        self, blocks: Sequence[tuple[list[Derived | Store], list[Dot]]]
    ) -> dict[tuple[object, ...], int]:
        """Loop pass tiles no dot of the first batch reads: tile key -> the
        window (batch index) after whose issue the pass runs, the one
        before the tile's first reading batch."""
        first: dict[tuple[object, ...], int] = {}
        batch = 0
        for _steps, dots in blocks:
            if not dots:
                continue
            for dot in dots:
                for operand in (dot.a, dot.b):
                    if operand.kind != "load":
                        continue
                    tile = self.tc.tile(dot, operand)
                    if tile.route in (ROUTE_SYNC, ROUTE_INPLACE, ROUTE_CONVERT):
                        first.setdefault(tile.key, batch)
            batch += 1
        return {key: b - 1 for key, b in first.items() if b > 0}

    # -- iteration-ahead tables ---------------------------------------------------

    def iteration_only(self, node: Node) -> bool:
        """Whether ``node``'s value depends on the iteration's vectors and
        scalars alone (no fragment, no 2-D tile), so it is the same for
        every thread evaluating it at a coordinate and can be computed
        ahead."""
        from ...language import _tracing_ops
        from ...language import memory_ops

        program = self.program
        memo: dict[Node, bool] = {}
        stored = {
            _storage(store.access) for store in (*program.stores, *program.vec_stores)
        }

        def visit(current: Node) -> bool:
            if current in memo:
                return memo[current]
            if current in program.aliases:
                result = visit(program.aliases[current])
            elif (
                current in program.frag_slots
                or current in program.vec_leaves
                or current.op != "call_function"
            ):
                result = False
            elif current.target is memory_ops.load:
                # A vector of a storage the program never writes (it is
                # read two iterations ahead; the matcher declines programs
                # loading a stored storage -- defense in depth).
                access = self.accesses.get(current)
                result = (
                    access is not None
                    and len(access.tile_dims) <= 1
                    and _storage(access) not in stored
                )
            elif current.target in (
                _tracing_ops._get_symnode,
                torch.ops.prims.iota.default,
                torch.ops.aten.scalar_tensor.default,
            ):
                result = True
            else:
                result = all(visit(arg) for arg in current.all_input_nodes)
            memo[current] = result
            return result

        return visit(node)

    def table_roots(self, value: Node) -> list[Node]:
        """The maximal iteration-only sub-values of ``value`` holding an
        exponential over a loop-dependent vector."""
        from ...language import memory_ops

        program = self.program
        roots: list[Node] = []
        seen: set[Node] = set()

        def worth(current: Node) -> tuple[bool, bool]:
            """(has an exp, reads a loop-dependent vector)."""
            exp = current.op == "call_function" and current.target in (
                torch.ops.aten.exp2.default,
                torch.ops.aten.exp.default,
            )
            loop = (
                current.op == "call_function"
                and current.target is memory_ops.load
                and current in self.accesses
                and self.loop_dependent(self.accesses[current])
            )
            for arg in current.all_input_nodes:
                e, lo = worth(arg)
                exp, loop = exp or e, loop or lo
            return exp, loop

        def walk(current: Node, root: bool = False) -> None:
            if current in seen:
                return
            seen.add(current)
            if current in program.aliases:
                walk(program.aliases[current], root)
                return
            if self.iteration_only(current):
                if all(worth(current)):
                    roots.append(current)
                return
            if not root and (
                current in program.frag_slots or current in program.vec_leaves
            ):
                return  # a register: nothing under it is evaluated
            for arg in current.all_input_nodes:
                walk(arg)

        # The value itself may be a derived fragment: its definition.
        walk(value, root=True)
        return roots

    def table_sites(self) -> list[tuple[Node, int, bool, bool]]:
        """The loop's per-element value sites: (value, slot, swap, derived)
        of the exchanged fragment operands and the derived steps."""
        program = self.program
        sites: list[tuple[Node, int, bool, bool]] = []
        for dot in program.dots_in("loop"):
            for operand in (dot.a, dot.b):
                if operand.kind == "frag" and operand.pointwise:
                    assert operand.frag is not None
                    sites.append(
                        (
                            self.pass_value(operand),
                            program.frag_slots[operand.frag],
                            operand.swap,
                            False,
                        )
                    )
        for step in program.derived:
            if step.loop >= 0:
                sites.append((step.node, step.slot, False, True))
        return sites

    def discover_tables(self) -> None:
        """Render the loop's value sites once into scratch, recording the
        coordinates each table is evaluated at by this thread: one register
        per (table, coordinates)."""
        sites = self.table_sites()
        for value, _slot, _swap, _derived in sites:
            for table in self.table_roots(value):
                self.table_nodes.setdefault(table, len(self.table_nodes))
        if not self.table_nodes:
            return
        saved = (
            self.lines,
            self.indent,
            self.iter_vars,
            self.values,
            self.evaluator,
            self.deferred,
        )
        self.lines, self.indent, self.deferred = [], "", []
        self.define_iteration_bases(in_loop=True)
        self.evaluator = _PassEvaluator(self)
        self.table_recording = []
        for value, slot, swap, derived in sites:
            self.hoist_scalars(value)
            for c in range(self.local_cols(slot)):
                self.evaluator.reg = (c // TCGEN05_LD_COLS, c % TCGEN05_LD_COLS)  # type: ignore[assignment]
                self.evaluator.element = c % 2
                coords = self.element_coords(value, slot, c, swap)
                if derived:
                    self.evaluator.define(value, coords)
                else:
                    self.evaluator.evaluate(value, coords)
        for table, coords in self.table_recording:
            key = (table, coords)
            if key not in self.table_regs:
                index = self.table_nodes[table]
                self.table_regs[key] = f"md_tb{index}_{len(self.table_regs)}"
        self.table_recording = None
        # The compute's vector loads, from a scratch render of it.
        self.table_load_recording = []
        self.emit_table_compute("md_i")
        for key in self.table_load_recording:
            if key not in self.table_loads:
                self.table_loads[key] = f"md_tl{len(self.table_loads)}"
        self.table_load_recording = None
        (
            self.lines,
            self.indent,
            self.iter_vars,
            self.values,
            self.evaluator,
            self.deferred,
        ) = saved
        if len(self.table_regs) + len(self.table_loads) > TCGEN05_MAX_TABLE_REGS:
            self.table_nodes, self.table_regs, self.table_loads = {}, {}, {}
            return
        self.assign_table_windows()

    def consumer_windows(self) -> tuple[list[tuple[Node, int]], int]:
        """The loop body's evaluated values with the first window after
        them, and the batch count (window index of the iteration end)."""
        program = self.program
        consumers: list[tuple[Node, int]] = []

        def dot_values(dot: Dot) -> list[Node]:
            values = [
                self.pass_value(operand)
                for operand in (dot.a, dot.b)
                if operand.kind == "frag"
            ]
            if dot.acc is not None and self.prepares(dot):
                values.append(dot.acc)
            return values

        if self.general_loop:
            batches = 0
            blocks = self.loop_blocks()
            for index, (steps, dots) in enumerate(blocks):
                window = batches if dots else sum(1 for _s, d in blocks if d)
                if index == 0:
                    for store in program.stores:
                        if store.source == "carry_in":
                            consumers.append((store.value, window))
                for step in steps:
                    value = step.node if isinstance(step, Derived) else step.value
                    consumers.append((value, window))
                for dot in dots:
                    consumers.extend((value, window) for value in dot_values(dot))
                if dots:
                    batches += 1
            return consumers, batches
        for store in program.stores:
            consumers.append((store.value, 1 if store.source == "body" else 0))
        for dot in program.dots_in("loop"):
            consumers.extend((value, 0) for value in dot_values(dot))
        for step in program.derived:
            if step.loop >= 0:
                consumers.append((step.node, 0))
        return consumers, 1

    def assign_table_windows(self) -> None:
        """Spread each table's entries over the windows after its last
        consumer (the iteration end when none follows)."""
        program = self.program
        consumers, batches = self.consumer_windows()
        memo: dict[Node, set[Node]] = {}

        def tables_under(node: Node) -> set[Node]:
            """The tables an evaluation of ``node`` reaches (a fragment leaf
            below it is a register: nothing under it is evaluated)."""
            if node in memo:
                return memo[node]
            memo[node] = set()
            found: set[Node] = set()
            if node in self.table_nodes:
                found.add(node)
            if node in program.aliases:
                found |= tables_under(program.aliases[node])
            elif node not in program.frag_slots and node not in program.vec_leaves:
                for arg in node.all_input_nodes:
                    found |= tables_under(arg)
            memo[node] = found
            return found

        ready: dict[Node, int] = dict.fromkeys(self.table_nodes, 0)
        for value, window in consumers:
            under = set(tables_under(program.aliases.get(value, value)))
            if value in program.frag_slots:
                # A derived step: its own definition is evaluated.
                for arg in value.all_input_nodes:
                    under |= tables_under(arg)
            for table in under:
                ready[table] = max(ready[table], window)
        counts: dict[Node, int] = dict.fromkeys(self.table_nodes, 0)
        for table, coords in self.table_regs:
            first = ready[table]
            avail = list(range(first, batches)) or [batches]
            self.table_entry_window[(table, coords)] = avail[counts[table] % len(avail)]
            counts[table] += 1
        self.table_reload_window = max(self.table_entry_window.values())

    def emit_table_loads(self, loop_value: str) -> None:
        """Load the tables' vector elements of iteration ``loop_value`` into
        their registers."""
        saved = self.iter_vars
        self.iter_vars = {}
        for (node, coords), register in self.table_loads.items():
            access = self.accesses[node]
            if node not in self.iter_vars:
                self.iter_vars[node] = self.iteration_base(access, loop_value)
            load = self.scalar_load(
                self.address(access, coords),
                access.dtype,
                readonly=self.readonly(access),
            )
            self.emit(f"{register} = {load}")
        self.iter_vars = saved

    def emit_table_compute(self, loop_value: str, window: int | None = None) -> None:
        """This thread's table entries (those of ``window``, or all) for
        iteration ``loop_value``, from the vectors read at that iteration's
        bases."""
        saved = (self.iter_vars, self.evaluator, self.values)
        self.iter_vars = dict(saved[0])
        # Pointwise index expressions must use the same iteration as the loads.
        self.values = {**self.values, 0: loop_value}
        for access in self.program.accesses:
            if self.loop_dependent(access):
                self.iter_vars[access.node] = self.iteration_base(access, loop_value)
        self.evaluator = _PassEvaluator(self)
        self.computing_tables = True
        entries = [
            (key, register)
            for key, register in self.table_regs.items()
            if window is None or self.table_entry_window[key] == window
        ]
        for table in dict.fromkeys(table for (table, _coords), _r in entries):
            self.hoist_scalars(table)
        for key, register in entries:
            result = self.evaluator.evaluate(*key)
            self.emit(f"{register} = cutlass.Float32({result})")
        self.computing_tables = False
        self.iter_vars, self.evaluator, self.values = saved

    def emit_tables_ahead(self, loop: str, end: str, window: int) -> None:
        """The next iteration's table entries of ``window`` (after a batch
        issue, before its wait: under its MMAs); the last window used then
        reloads the vectors for the iteration after."""
        if window not in self.table_entry_window.values():
            return
        with self.nest(f"if {loop} + 1 < {end}:"):
            self.emit_table_compute(f"({loop} + 1)", window)
        if window == self.table_reload_window and self.table_loads:
            with self.nest(f"if {loop} + 2 < {end}:"):
                self.emit_table_loads(f"({loop} + 2)")

    # -- side loads one iteration ahead ------------------------------------------

    def loop_side_work(self) -> None:
        """The per-iteration work whose side loads are prefetched: the loop
        operand passes and the carry rescales."""
        tc = self.tc
        if self.has_passes(tc.loop_tiles) and not tc.pass_warps:
            self.emit_passes(
                tc.loop_tiles,
                "md_stage",
                f"{_RT}.mbar_wait(md_full + (md_stage), md_round)",
                "md_tidx",
                self.plan.threads,
            )
        loaded: set[int] = set()
        for dot in self.program.dots_in("loop"):
            if self.prepares(dot):
                self.emit_rescale(dot, loaded)

    def discover_prefetch_sites(self) -> list[tuple[Node, Coords]]:
        """Render the loop side work once into scratch, recording every side
        load whose coordinates are fixed per thread (the thread's fragment
        row, a pass packet row, or none): those are loaded one iteration
        ahead."""
        saved = (self.lines, self.indent, self.iter_vars, self.evaluator, self.deferred)
        self.lines, self.indent, self.deferred = [], "", []
        self.define_iteration_bases(in_loop=True)
        self.evaluator = _PassEvaluator(self)
        self.recording = []
        self.loop_side_work()
        rows = {f"md_row{m}" for m in TCGEN05_M_CHOICES}
        sites: list[tuple[Node, Coords]] = []
        for key in self.recording:
            node, coords = key
            if key in sites or not self.loop_dependent(self.accesses[node]):
                continue
            if all(
                c.isdigit()
                or c in rows
                or c in self.row_exprs
                or c.startswith("(md_cb")
                for c in coords
            ):
                sites.append(key)
        self.recording = None
        self.lines, self.indent, self.iter_vars, self.evaluator, self.deferred = saved
        return sites[:TCGEN05_MAX_PREFETCH]

    def emit_line_prefetch(self, loop_value: str) -> None:
        """``prefetch.global.L2`` of every line the prefetched side loads of
        iteration ``loop_value`` touch (thread ``t`` takes line ``t``): the
        rows are first touched from DRAM, whose latency exceeds the one
        iteration the register prefetch runs ahead."""
        lines: list[str] = []
        seen: set[Node] = set()
        for node, _coords in self.prefetched:
            if node in seen:
                continue
            seen.add(node)
            access = self.accesses[node]
            base = self.iteration_base(access, loop_value)
            span = access.dtype.itemsize
            for position in access.tile_positions:
                span = max(
                    span,
                    self.plan.size(access.dims[position])
                    * access.stride_at(position)
                    * access.dtype.itemsize,
                )
            for offset in range(0, span, 128):
                lines.append(f"{base} + {offset}" if offset else base)
        for index, line in enumerate(lines):
            with self.nest(f"if md_tidx == {index}:"):
                self.emit(
                    f"{_PRIMS}.prefetch_l2(cutlass.inttoptr({line}, 1, cutlass.Uint8))"
                )

    def emit_prefetch_loads(self, loop_value: str) -> None:
        """Load every prefetch site of iteration ``loop_value`` into its
        register (guarded like the packet it belongs to)."""
        saved = self.iter_vars
        self.iter_vars = {}
        for node, _coords in self.prefetched:
            if node not in self.iter_vars:
                self.iter_vars[node] = self.iteration_base(
                    self.accesses[node], loop_value
                )
        for (node, coords), register in self.prefetched.items():
            access = self.accesses[node]
            guards = []
            resolved = []
            for c in coords:
                if c in self.row_exprs:
                    expr, guard = self.row_exprs[c]
                    resolved.append(expr)
                    if guard is not None and guard not in guards:
                        guards.append(guard)
                else:
                    resolved.append(c)
            load = self.scalar_load(
                self.address(access, tuple(resolved)),
                access.dtype,
                readonly=self.readonly(access),
            )
            with self.nest(f"if {' and '.join(guards)}:") if guards else _NoNest():
                self.emit(f"{register} = {load}")
        self.iter_vars = saved

    def discover_epilogue_prefetch_sites(self) -> list[tuple[Node, Coords]]:
        """Render the epilogue once into scratch, recording its loop-invariant
        side loads whose coordinates are fixed per thread (the thread's
        fragment row, a static column of its half-row).  Programs without
        a loop-invariant vector access skip the dry run (their renders are
        untouched).  Loads of a storage the program stores stay in the
        epilogue (hoisted, they would run ahead of the store they follow;
        the matcher declines such programs -- the check is defense in
        depth);
        the row and static sites come first, the half-row's column sites
        all together or not at all (see ``TCGEN05_EPILOGUE_PREFETCH_COLS``)."""
        program = self.program
        if not (program.dots_in("epilogue") or program.stores_in("epilogue")):
            return []
        if not any(
            len(access.tile_dims) == 1 and not self.loop_dependent(access)
            for access in program.accesses
        ):
            return []
        written = {
            _storage(store.access) for store in (*program.stores, *program.vec_stores)
        }
        saved = (
            self.lines,
            self.indent,
            self.iter_vars,
            self.evaluator,
            self.deferred,
            self.vec,
            dict(self.slot_regs),
            dict(self.row_exprs),
            self.epilogue_commits,
        )
        self.lines, self.indent, self.deferred = [], "", []
        self.recording = []
        self.emit_epilogue()
        rows = {f"md_row{m}" for m in TCGEN05_M_CHOICES}
        sites: list[tuple[Node, Coords]] = []
        columns: list[tuple[Node, Coords]] = []
        for key in self.recording:
            node, coords = key
            access = self.accesses[node]
            if (
                key in sites
                or key in columns
                or self.loop_dependent(access)
                or _storage(access) in written
            ):
                continue
            if not all(
                c.isdigit() or c in rows or c.startswith("(md_cb") for c in coords
            ):
                continue
            # A column site reads a tile dim at a static column (``md_cb``
            # plus a local column, or the column itself without half-rows).
            if all(coords[p] in rows for p in access.tile_positions):
                sites.append(key)
            else:
                columns.append(key)
        self.recording = None
        if len(columns) <= TCGEN05_EPILOGUE_PREFETCH_COLS:
            sites.extend(columns)
        (
            self.lines,
            self.indent,
            self.iter_vars,
            self.evaluator,
            self.deferred,
            self.vec,
            self.slot_regs,
            self.row_exprs,
            self.epilogue_commits,
        ) = saved
        return sites

    def emit_epilogue_prefetch_loads(self) -> None:
        """Load the epilogue's side loads (``epilogue_sites``) into their
        ``md_ex{i}`` registers: every thread, the rows and half-row columns
        being valid addresses for every lane; the epilogue's evaluator then
        reads them through ``prefetched``."""
        for index, (node, coords) in enumerate(self.epilogue_sites):
            access = self.accesses[node]
            self.emit(
                f"md_ex{index} = "
                f"{self.scalar_load(self.address(access, coords), access.dtype, readonly=self.readonly(access))}"
            )

    # -- fragments in TMEM ---------------------------------------------------------

    def tmem_ptr(self, slot: int, col: int) -> str:
        """The tensor-memory address of this thread's warp's lanes at local
        column ``col`` of ``slot`` (warp w + 4 reaches the lanes of warp w;
        under the split epilogue it starts half a row in)."""
        column = self.slot(slot).column + col
        offset = f"md_tmem + {column}"
        if self.split:
            offset = f"{offset} + (md_warp // 4) * {self.warp_cols(slot)}"
        if self.tc.lookahead and slot == self.tc.lookahead_slot:
            # The lookahead dot's result of this iteration: the slot's twin
            # columns at odd iterations (``emit_lookahead_mma`` wrote them).
            offset = (
                f"{offset} + md_pt{self.tc.lookahead_loop} * {self.tc.lookahead_width}"
            )
        return (
            f"cutlass.inttoptr(((md_warp % 4) * 32 << 16) | ({offset}), "
            f"{_RT}.TMEM_SPACE, cutlass.Float32)"
        )

    def emit_ld(self, slot: int) -> None:
        """Load this thread's row of fragment ``slot`` into
        ``md_v{slot}_{c}`` (64 columns each)."""
        shape = self.ld_shape(slot)
        for chunk in range(self.ld_chunks(slot)):
            self.emit(
                f"{self.vec}{slot}_{chunk} = {_PRIMS}.tcgen05_ld({shape}, "
                f"{self.tmem_ptr(slot, chunk * TCGEN05_LD_COLS)}, "
                f"num={self.chunk_cols(slot, chunk)}{self.ld_offset(slot)})"
            )
        self.emit(f"{_PRIMS}.tcgen05_wait(kind={_PRIMS}.Tcgen05Wait.LOAD)")
        self.slot_regs[slot] = f"{self.vec}{slot}_"

    def emit_ld_chunk(self, slot: int, chunk: int) -> None:
        """Load one 64-column chunk of this thread's row of fragment ``slot``
        (``md_v{slot}_{chunk}``): the streamed epilogue reads a wide row a
        chunk at a time instead of holding it whole in registers."""
        self.emit(
            f"{self.vec}{slot}_{chunk} = {_PRIMS}.tcgen05_ld({self.ld_shape(slot)}, "
            f"{self.tmem_ptr(slot, chunk * TCGEN05_LD_COLS)}, "
            f"num={self.chunk_cols(slot, chunk)}{self.ld_offset(slot)})"
        )
        self.emit(f"{_PRIMS}.tcgen05_wait(kind={_PRIMS}.Tcgen05Wait.LOAD)")
        self.slot_regs[slot] = f"{self.vec}{slot}_"

    def emit_st_array(self, name: str, slot: int, chunk: int) -> None:
        self.emit(
            f"{_PRIMS}.tcgen05_st({self.ld_shape(slot)}, "
            f"{self.tmem_ptr(slot, chunk * TCGEN05_LD_COLS)}, "
            f"{name}[0:{self.chunk_cols(slot, chunk)}]{self.ld_offset(slot)})"
        )

    def zero_init_skip_dots(
        self, trip_static: int | None
    ) -> tuple[set[int], set[Node]]:
        """Carries of a single-iteration loop whose TMEM zero-seeding can be
        skipped in favor of compile-time ``accumulate=False`` on step 0."""
        if self.general_loop or trip_static != 1:
            return set(), set()
        program = self.program
        loop_dots = program.dots_in("loop")
        if not loop_dots:
            return set(), set()
        carry_in_slots = {
            program.frag_slots[s.frag] for s in program.stores if s.source == "carry_in"
        }
        prepared_slots = {d.slot for d in loop_dots if self.prepares(d)}
        skipped_slots: set[int] = set()
        first_dots: set[Node] = set()
        for carry in program.carries:
            if (
                carry.init is not None
                or carry.init_frag is not None
                or carry.init_value is not None
            ):
                continue
            slot = carry.slot
            if slot in carry_in_slots or slot in prepared_slots:
                continue
            first_dot: Dot | None = None
            read_before_write = False
            for dot in loop_dots:
                if any(
                    op.kind == "frag" and self.tc.tile(dot, op).source_slot == slot
                    for op in (dot.a, dot.b)
                ):
                    read_before_write = True
                    break
                if dot.acc_slot == slot and dot.slot != slot:
                    read_before_write = True
                    break
                if dot.slot == slot:
                    if dot.acc is not None:
                        first_dot = dot
                    break
            if not read_before_write and first_dot is not None:
                skipped_slots.add(slot)
                first_dots.add(first_dot.node)
        return skipped_slots, first_dots

    def emit_carry_init(self, skipped_slots: set[int]) -> None:
        """Seed the TMEM carries: zeros, or this thread's row of the init tile."""
        carries = [c for c in self.program.carries if c.slot not in skipped_slots]
        if not carries:
            return
        with self.block("if md_epi:"):
            for carry in carries:
                slot = carry.slot
                self.slot(slot)
                init = carry.init
                positions: list[int] = []
                paired = False
                if init is not None:
                    self.iter_vars[init.node] = self.base_vars[init.node]
                    positions = list(init.tile_positions)
                    paired = self.pairs_aligned(init, 1)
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
                                self.emit(f"{name}[{j}] = cutlass.Float32({lo})")
                                self.emit(f"{name}[{j + 1}] = cutlass.Float32({hi})")
                    self.emit_st_array(name, slot, chunk)
            self.emit(f"{_PRIMS}.tcgen05_wait(kind={_PRIMS}.Tcgen05Wait.STORE)")
        self.emit(f"{_PRIMS}.tcgen05_fence({_PRIMS}.Tcgen05Fence.BEFORE_THREAD_SYNC)")

    def emit_rescale(
        self, dot: Dot, loaded: set[int], prefix: str | None = None
    ) -> None:
        """``dot.acc`` is a pointwise DAG over fragment ``acc_slot`` (or that
        fragment headed for another slot): evaluate it per element of the
        loaded row (``loaded`` names the slots already in registers) and
        store the result into the dot's slot.  With ``prefix`` the arrays
        are named ``{prefix}{chunk}`` and become the slot's register source
        for the rest of the block."""
        acc = dot.acc
        assert acc is not None and dot.acc_slot is not None
        source, target = dot.acc_slot, dot.slot
        self.hoist_scalars(acc)
        # A rescale in place by a factor of the row (an online softmax's
        # ``acc * alpha[:, None]``) leaves the slot as it is where every
        # row of the warp has a factor of exactly 1.0 (``x * 1.0`` is
        # ``x``): no load, multiply or store.  The registers are then not
        # the slot's source for the rest of the block.
        scaled = None
        if source == target and source not in loaded:
            scaled = self.rescale_scaled(dot)
        if scaled is not None:
            self.evaluator.push()
        with self.nest(f"if {scaled}:") if scaled is not None else _NoNest():
            if source not in loaded:
                self.emit_ld(source)
                loaded.add(source)
            self.evaluator.enter_frag(source)
            for chunk in range(self.ld_chunks(target)):
                cols = self.chunk_cols(target, chunk)
                if prefix is None:
                    name = self.bind(
                        "md_rs", f"cutlass.Array(cutlass.Float32, {cols}, alignment=16)"
                    )
                else:
                    name = f"{prefix}{chunk}"
                    self.emit(
                        f"{name} = cutlass.Array(cutlass.Float32, {cols}, alignment=16)"
                    )
                for j in range(cols):
                    self.evaluator.reg = (chunk, j)  # type: ignore[assignment]
                    coords = self.element_coords(
                        acc, source, chunk * TCGEN05_LD_COLS + j
                    )
                    value = self.evaluator.evaluate(acc, coords)
                    self.emit(f"{name}[{j}] = cutlass.Float32({value})")
                self.evaluator.reg = None
                self.emit_st_array(name, target, chunk)
            self.evaluator.leave_frag()
            self.emit(f"{_PRIMS}.tcgen05_wait(kind={_PRIMS}.Tcgen05Wait.STORE)")
        if scaled is not None:
            self.evaluator.pop()
            loaded.discard(source)
        elif prefix is not None:
            self.slot_regs[target] = prefix
            loaded.add(target)

    def rescale_scaled(self, dot: Dot) -> str | None:
        """The warp-uniform predicate under which the in-place rescale of
        ``dot``'s accumulator changes some row (None: the rescale always
        runs)."""
        return None

    def derived_pair_coords(
        self, step: Derived, access: Access, col: int
    ) -> tuple[str, ...]:
        """Coordinates of the pair ``(col, col + 1)`` of the derived value's
        2-D tile input in this thread's row."""
        coords = ["0"] * len(access.dims)
        positions = access.tile_positions
        coords[positions[0]] = self.row_var(step.slot)
        coords[positions[1]] = self.col_expr(step.slot, col)
        return tuple(coords)

    def derived_pair_address(self, step: Derived, access: Access, col: int) -> str:
        """Address of the pair ``(col, col + 1)`` of the derived value's
        2-D tile input in this thread's row."""
        return self.address(access, self.derived_pair_coords(step, access, col))

    def emit_derived_prefetch(self, step: Derived) -> None:
        """Issue this iteration's pair loads of the derived value's 2-D tile
        inputs into registers at the iteration top (they land while the
        carry is read and the first batch runs)."""
        for access in step.loads:
            self.emit_derived_access_prefetch(step, access)

    def emit_derived_access_prefetch(self, step: Derived, access: Access) -> None:
        """The pair loads of one 2-D tile input of ``step`` (this thread's
        row at the fragment coordinates, straight from global memory)."""
        paired = self.pairs_aligned(access, 1)
        for col in range(0, self.local_cols(step.slot), 2):
            address = self.derived_pair_address(step, access, col)
            if paired and access.dtype != torch.float32:
                word = self.bind("md_u", f"{_RUNTIME}.ldg_b32({address})")
                self.derived_words[(access.node, col)] = (word,)
            else:
                lo, hi = self.pair_load(
                    address,
                    access.dtype,
                    paired,
                    readonly=self.readonly(access),
                    hi_address=self.pair_hi_address(
                        access, self.derived_pair_coords(step, access, col)
                    ),
                )
                self.derived_words[(access.node, col)] = (lo, hi)

    def emit_derived_line_prefetch(self, loop_value: str) -> None:
        """``prefetch.global.L2`` of the rows the derived values' tile inputs
        read in iteration ``loop_value`` (thread ``t`` takes row ``t``): the
        register prefetch at the iteration top runs one iteration ahead,
        less than the DRAM latency of a first touch."""
        for step in self.program.derived:
            if step.loop < 0:
                continue
            geometry = self.slot(step.slot)
            for access in step.loads:
                base = self.iteration_base(access, loop_value)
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

    def derived_needs_tmem(self, step: Derived) -> bool:
        """Whether the derived value must be written to its slot: the loop
        output (the next iteration reads it), an accumulator a later dot
        continues in tensor memory, or a reader in a later block (the
        registers do not cross the block)."""
        program = self.program
        if any(carry.output is step.node for carry in program.carries):
            return True
        blocks = self.loop_blocks()
        home = next(i for i, (steps, _dots) in enumerate(blocks) if step in steps)
        for index, (steps, dots) in enumerate(blocks):
            for dot in dots:
                if dot.acc_frag is step.node and (
                    dot.slot == dot.acc_slot or index != home
                ):
                    return True
                if index != home and any(
                    operand.frag is step.node for operand in (dot.a, dot.b)
                ):
                    return True
            if index != home:
                for other in steps:
                    if isinstance(other, Derived) and step.node in other.frags:
                        return True
                    if isinstance(other, Store) and other.frag is step.node:
                        return True
        return False

    def emit_derived(self, step: Derived, loaded: set[int]) -> None:
        """Materialize a derived fragment: its pointwise DAG per element of
        this thread's row over the input fragments' rows (loaded on demand)
        and the 2-D tile inputs read as pairs at the element's coordinates
        (prefetched at the iteration top when possible); the result stays
        the slot's register source for the rest of the block and goes to the
        slot (tcgen05.st) when a later block or iteration reads it."""
        slot = step.slot
        for frag in step.frags:
            source = self.program.frag_slots[frag]
            if source not in loaded:
                self.emit_ld(source)
                loaded.add(source)
        self.hoist_scalars(step.node)
        self.evaluator.enter_frag(slot)
        prefix = self.df.new_var("md_dr") + "_"
        to_tmem = self.derived_needs_tmem(step)
        for chunk in range(self.ld_chunks(slot)):
            cols = self.chunk_cols(slot, chunk)
            name = f"{prefix}{chunk}"
            self.emit(f"{name} = cutlass.Array(cutlass.Float32, {cols}, alignment=16)")
            for col in range(0, cols, 2):
                c = chunk * TCGEN05_LD_COLS + col
                for access in step.loads:
                    words = self.derived_words.get((access.node, c))
                    if words is None:
                        lo, hi = self.pair_load(
                            self.derived_pair_address(step, access, c),
                            access.dtype,
                            self.pairs_aligned(access, 1),
                            hi_address=self.pair_hi_address(
                                access, self.derived_pair_coords(step, access, c)
                            ),
                        )
                    elif len(words) == 1:
                        unpack = (
                            "unpack_f16x2"
                            if access.dtype == torch.float16
                            else "unpack_bf16x2"
                        )
                        lo, hi = self.df.new_var("md_lo"), self.df.new_var("md_hi")
                        self.emit(f"{lo}, {hi} = {_RUNTIME}.{unpack}({words[0]})")
                    else:
                        lo, hi = words
                    self.set_tile_leaf(access, 0, lo)
                    self.set_tile_leaf(access, 1, hi)
                for bit in range(2):
                    self.evaluator.reg = (chunk, col + bit)  # type: ignore[assignment]
                    self.evaluator.element = bit
                    coords = self.element_coords(
                        step.node, slot, c + bit, step.transposed
                    )
                    value = self.evaluator.define(step.node, coords)
                    self.emit(f"{name}[{col + bit}] = cutlass.Float32({value})")
                self.evaluator.reg = None
                self.evaluator.element = None
            if to_tmem:
                self.emit_st_array(name, slot, chunk)
        self.evaluator.leave_frag()
        if to_tmem:
            self.emit(f"{_PRIMS}.tcgen05_wait(kind={_PRIMS}.Tcgen05Wait.STORE)")
        self.slot_regs[slot] = prefix
        loaded.add(slot)

    # -- stores ---------------------------------------------------------------------

    def staging_base(self, store: Store, parity: str) -> str:
        slot = self.slot(self.program.frag_slots[store.frag])
        if store.region == "loop":
            tile = slot.rows * slot.cols * store.access.dtype.itemsize
            return (
                f"md_s0 + {self.tc.staging_offsets[store.access.node]} "
                f"+ ({parity}) * {tile}"
            )
        return f"md_s0 + {self.tc.epilogue_staging_offset}"

    def staging_address(
        self, base: str, rows: int, row_bytes: int, row: str, chunk: str
    ) -> str:
        """Byte address of 16-byte chunk ``chunk`` of row ``row`` of a
        staging tile: rows of one swizzle atom (<= 128 B) with the atom's
        XOR, wider rows as 128-byte slabs side by side (the TMA box layout,
        so the tile can go out by TMA)."""
        cpr = row_bytes // 16
        if cpr <= 8:
            return f"{base} + {row} * {row_bytes} + {_swizzled_chunk(row, chunk, cpr)} * 16"
        slab = f"({chunk}) // 8"
        local = f"({chunk}) % 8"
        return (
            f"{base} + {slab} * {rows * ATOM_MAX_BYTES} + {row} * {ATOM_MAX_BYTES} "
            f"+ {_swizzled_chunk(row, local, 8)} * 16"
        )

    def emit_stage_in(
        self,
        store: Store,
        parity: str,
        evaluate: bool,
        window: tuple[int, int] | None = None,
    ) -> None:
        """This thread's fragment row as 16-byte packets of the store dtype
        into the staging buffer (``staging_address``).  ``evaluate`` renders
        the store's pointwise chain per element (its trailing cast folded
        into the pack); otherwise the value is the fragment itself or its
        cast and the registers are packed directly.  ``window`` restricts
        the packets to the local columns ``[lo, hi)`` (a streamed chunk)."""
        slot = self.program.frag_slots[store.frag]
        geometry = self.slot(slot)
        dtype = store.access.dtype
        es = dtype.itemsize
        row_bytes = geometry.cols * es
        per_packet = 16 // es
        base = self.staging_base(store, parity)
        row = self.row_var(slot)
        if row_bytes <= ATOM_MAX_BYTES:
            row_base = self.bind("md_srow", f"{base} + {row} * {row_bytes}")
        else:
            row_base = self.bind("md_srow", f"{base} + {row} * {ATOM_MAX_BYTES}")
        if evaluate:
            self.fold_root(store.value)
            self.hoist_scalars(store.value)
            self.evaluator.enter_frag(slot)
        lo, hi = window if window is not None else (0, self.local_cols(slot))
        for col in range(lo, hi, per_packet):
            chunk = self.chunk_expr(slot, col // per_packet, per_packet)
            if row_bytes <= ATOM_MAX_BYTES:
                swz = _swizzled_chunk(row, chunk, row_bytes // 16)
                address = f"{row_base} + {swz} * 16"
            else:
                address = (
                    f"{row_base} + ({chunk}) // 8 * {geometry.rows * ATOM_MAX_BYTES} "
                    f"+ {_swizzled_chunk(row, f'({chunk}) % 8', 8)} * 16"
                )
            values = []
            for c in range(col, col + per_packet):
                chunk_index, j = c // TCGEN05_LD_COLS, c % TCGEN05_LD_COLS
                if evaluate:
                    self.evaluator.reg = (chunk_index, j)  # type: ignore[assignment]
                    coords = self.element_coords(store.value, slot, c)
                    values.append(self.evaluator.evaluate(store.value, coords))
                else:
                    values.append(self.reg(slot, chunk_index, j))
            self.evaluator.reg = None
            if dtype == torch.float32:
                self.emit(f"{_RT}.sts_v4_f32({address}, {', '.join(values)})")
            else:
                step = per_packet // 4
                pack = PAIR_PACKS[dtype] if step == 2 else "pack_e4m3x4"
                words = [
                    f"{_RUNTIME}.{pack}({', '.join(values[step * q : step * (q + 1)])})"
                    for q in range(4)
                ]
                self.emit(f"{_RUNTIME}.sts_v4_b32({address}, {', '.join(words)})")
            if evaluate:
                self.staged_columns(store, parity, slot, col + per_packet)
        if evaluate:
            self.evaluator.leave_frag()

    def staged_columns(self, store: Store, parity: str, slot: int, done: int) -> None:
        """Every thread has staged its first ``done`` local columns of
        ``store`` (the region renderer sends the first half of a wide tile
        out from here)."""

    def emit_stage_out(
        self, store: Store, parity: str, loop_value: str, idx: str, threads: int
    ) -> None:
        """Staging buffer -> global memory as 16-byte packets, round-robin
        over the ``threads`` threads whose local index is ``idx``."""
        slot = self.program.frag_slots[store.frag]
        geometry = self.slot(slot)
        access = store.access
        es = access.dtype.itemsize
        row_bytes = geometry.cols * es
        cpr = row_bytes // 16
        gbase = self.iteration_base(access, loop_value)
        base = self.staging_base(store, parity)
        mapped = access.row_map is not None
        row_stride = 0 if mapped else access.tile_dim_strides[0] * es

        def body(prow: str, pch: str) -> None:
            # A row-mapped store's row sits where its folded dims put it,
            # and a row at or past its limits is dropped (``RowMap``).
            exists = self.row_limits_guard(access, prow) if mapped else None
            with self.nest(f"if {exists}:") if exists else contextlib.nullcontext():
                words = [self.df.new_var("md_w") for _ in range(4)]
                self.emit(
                    f"{', '.join(words)} = {_RUNTIME}.lds_v4_b32("
                    f"{self.staging_address(base, geometry.rows, row_bytes, prow, pch)})"
                )
                row = (
                    self.row_offset(access, prow)
                    if mapped
                    else f"cutlass.Int64({prow}) * {row_stride}"
                )
                self.emit(
                    f"{_RUNTIME}.stg_v4_b32({gbase} + {row} "
                    f"+ cutlass.Int64({pch} * 16), {', '.join(words)})"
                )

        guard = self.pass_guard(threads)
        with self.block(guard) if guard else contextlib.nullcontext():
            self.packets(geometry.rows * cpr, threads, idx, cpr, body)

    def tma_stores(self, stores: Sequence[Store]) -> list[Store]:
        """The staged stores of ``stores`` that go out by TMA."""
        return [
            store
            for store in stores
            if store in self.tc.staged_stores and store.access.node in self.tc.store_tma
        ]

    def emit_tma_stores(
        self, stores: Sequence[Store], parity: str, loop_value: str
    ) -> None:
        """The store thread: the staging tiles of ``stores`` to global memory
        as one bulk group.  The caller then waits until at most one
        iteration's groups are still reading their staging buffers, ahead
        of a barrier every thread passes before the stage-ins reusing those
        buffers (two iterations after the write): the batch's commit in
        the program-order loop, the next iteration's barrier in the simple
        loop (whose drain follows its own barrier, after the MMA issue)."""
        for store in stores:
            spec = self.tc.store_tma[store.access.node]
            slot = self.slot(self.program.frag_slots[store.frag])
            tile = slot.rows * slot.cols * store.access.dtype.itemsize
            for slab in range(spec.slabs):
                coords = ", ".join(self.tma_coords(spec, loop_value, slab))
                src = f"{spec.offset + slab * spec.slab_bytes} + ({parity}) * {tile}"
                self.emit(
                    f"{_PRIMS}.cp_async_bulk_tensor_global_shared_cta({spec.param}.get_ptr(), "
                    f"md_smem + ({src}), [{coords}])"
                )
        self.emit(f"{_PRIMS}.cp_async_bulk_commit_group()")

    def emit_direct_store(self, store: Store) -> None:
        """Pair stores of the store value straight from the fragment row."""
        slot = self.program.frag_slots[store.frag]
        self.slot(slot)
        access = store.access
        positions = access.tile_positions
        paired = self.pairs_aligned(access, 1) and not store.swap
        if access.dtype.itemsize == 1:
            # (The stores round fp32 values: no byte is widened back.)
            self.fold_root(store.value)
        self.hoist_scalars(store.value)
        self.evaluator.enter_frag(slot)
        row = self.row_var(slot)

        def pairs() -> Iterator[tuple[int, list[str]]]:
            """The values of two columns at a time."""
            for col in range(0, self.local_cols(slot), 2):
                values = []
                for c in (col, col + 1):
                    self.evaluator.reg = (c // TCGEN05_LD_COLS, c % TCGEN05_LD_COLS)  # type: ignore[assignment]
                    coords = self.element_coords(store.value, slot, c, store.swap)
                    values.append(self.evaluator.evaluate(store.value, coords))
                self.evaluator.reg = None
                yield col, values

        stored: Iterable[tuple[int, list[str]]] = pairs()
        guard = None
        if access.gather is not None:
            # A computed row may lie past the tensor, or under a mask: one test for
            # all of its columns (``tcgen05_facts`` takes no such store transposed),
            # behind their values, since one of these may wait for every thread.
            stored = [*stored]
            place = ["0"] * len(access.dims)
            place[positions[0]] = row
            guard = self.bounds(access, tuple(place))
        with self.nest(f"if {guard}:") if guard else contextlib.nullcontext():
            for col, values in stored:
                coords = ["0"] * len(access.dims)
                column = self.col_expr(slot, col)
                first, second = (column, row) if store.swap else (row, column)
                coords[positions[0]] = first
                coords[positions[1]] = second
                if paired:
                    self.pair_store(
                        self.address(access, tuple(coords)),
                        values[0],
                        values[1],
                        access.dtype,
                        True,
                    )
                    continue
                for bit in range(2):
                    element = list(coords)
                    element[positions[1 if not store.swap else 0]] = self.col_expr(
                        slot, col + bit
                    )
                    scalar = SCALAR_STORES[access.dtype]
                    self.emit(
                        f"{_RUNTIME}.{scalar}({self.address(access, tuple(element))}, {values[bit]})"
                    )
        self.evaluator.leave_frag()

    # -- MMA issue ------------------------------------------------------------------

    def emit_dot_mmas(self, dot: Dot, stage: str, accumulate: bool) -> None:
        """Warp 0: the K / 16 ``tcgen05.mma`` of ``dot`` over its tiles."""
        plan = self.plan
        a_tile, b_tile = self.tc.tile(dot, dot.a), self.tc.tile(dot, dot.b)
        a_major, b_major = operand_k_major(dot.a), operand_k_major(dot.b)
        index = self.dot_index[dot.node]
        self.desc(f"md_da{index}", a_tile, stage, a_major)
        self.desc(f"md_db{index}", b_tile, stage, b_major)
        k = plan.size(dot.k)
        for step in range(k // MMA_DAG_K_STEP):
            with self.nest(f"if {_PRIMS}.elect_sync():"):
                enable = "True" if accumulate or step else "False"
                self.emit(
                    f"{_PRIMS}.tcgen05_mma({_PRIMS}.Tcgen05MMAKind.F16, {_PRIMS}.CTAGroup.CTA_1, "
                    f"md_acc{dot.slot}, "
                    f"md_da{index}.advance_start_address({a_tile.k_step_offset(step, a_major)}), "
                    f"md_db{index}.advance_start_address({b_tile.k_step_offset(step, b_major)}), "
                    f"md_idesc{index}, {enable})"
                )

    # -- the body -----------------------------------------------------------------

    def render(self) -> str:
        tc, plan, program = self.tc, self.plan, self.program
        self.dot_index = {dot.node: i for i, dot in enumerate(program.dots)}
        self.emit("md_tidx, _, _ = cute.arch.thread_idx()")
        self.emit("md_warp = cute.arch.make_warp_uniform(cute.arch.warp_idx())")
        self.emit("md_lane = md_tidx % 32")
        self.emit(f"md_epi = md_warp < {TCGEN05_EPILOGUE_WARPS}")
        heights = {slot.rows for slot in tc.slots}
        if 64 in heights:
            # A 64-row fragment fills TMEM lanes 0-15 of each quadrant: with
            # the 16x32bx2 shape lanes 16-31 hold the second half of the
            # columns of the same rows; a fragment too narrow for that
            # leaves them computing on a duplicate row, never storing.
            self.emit("md_row64 = (md_warp % 4) * 16 + md_lane % 16")
            if any(
                self.half_rows(index) and not self.half_cols(index)
                for index in range(len(tc.slots))
            ):
                self.emit("md_rowok = md_lane < 16")
            for index, slot in enumerate(tc.slots):
                if self.half_cols(index):
                    self.emit(f"md_cb{index} = (md_lane // 16) * {slot.cols // 2}")
        if 128 in heights:
            self.emit("md_row128 = (md_warp % 4) * 32 + md_lane")
        persistent = plan.persistent > 0
        if not persistent:
            self.define_axis_bases()
        self.emit(
            f"md_smem = cute.arch.alloc_smem(cutlass.Uint8, {self.smem_bytes}, alignment={SLAB_ALIGNMENT})"
        )
        self.emit("md_s0 = cutlass.Int32(md_smem.toint())")
        self.emit(
            f"md_full = cute.arch.alloc_smem(cutlass.Int64, {tc.stages}, alignment=8)"
        )
        self.emit("md_accb = cute.arch.alloc_smem(cutlass.Int64, 1, alignment=8)")
        self.emit("md_efull = cute.arch.alloc_smem(cutlass.Int64, 1, alignment=8)")
        self.emit("md_eacc = cute.arch.alloc_smem(cutlass.Int64, 1, alignment=8)")
        general = self.general_loop
        if general:
            # Commits of the loop body's intermediate dot batches.
            self.emit("md_stepb = cute.arch.alloc_smem(cutlass.Int64, 1, alignment=8)")
        self.emit("md_tslot = cute.arch.alloc_smem(cutlass.Int32, 1, alignment=4)")
        if tc.pass_warps:
            # Per ring slot: the pass warps' threads arrive on ``md_pass``
            # once the slot's tile is rewritten (and fenced to the async
            # proxy); the MMAs reading the slot commit to ``md_free`` when
            # they complete, which paces the pass warps' rewrite of the
            # slot's next tile whatever route fills it (a tile they copy
            # from global memory themselves never arms the full barrier).
            self.emit(
                f"md_pass = cute.arch.alloc_smem(cutlass.Int64, {tc.stages}, alignment=8)"
            )
            self.emit(
                f"md_free = cute.arch.alloc_smem(cutlass.Int64, {tc.stages}, alignment=8)"
            )
        self.emit_barrier_init()
        with self.nest(self.lead()):
            self.emit(
                f"{_PRIMS}.tcgen05_alloc(md_tslot, {tc.tmem_cols}, group={_PRIMS}.CTAGroup.CTA_1)"
            )
            self.emit(
                f"{_PRIMS}.tcgen05_relinquish_alloc_permit(group={_PRIMS}.CTAGroup.CTA_1)"
            )
        self.emit(self.sync)
        self.emit("md_tmem = cute.make_tensor(md_tslot, cute.make_layout((1,)))[0]")
        for index, slot in enumerate(tc.slots):
            self.emit(
                f"md_acc{index} = cutlass.inttoptr(md_tmem + {slot.column}, "
                f"{_RT}.TMEM_SPACE, cutlass.Float32)"
            )
        if persistent:
            # Everything above runs once per CTA, ahead of the tile loop;
            # the tile's coordinates and bases start its body.
            self.emit_instr_descs()
            if self.plan_cross_tile():
                self.emit(f"{self.phase_base} = cutlass.Int32(0)")
            self.setup_end = len(self.lines)
            self.define_axis_bases()
        self.define_bases()
        for access in program.accesses:
            self.tensor_names[access.node] = self.df.tensor_arg(
                access.fake, prefer_name=access.name
            ).name
        if not persistent:
            self.emit_instr_descs()
        self.define_iteration_bases(in_loop=False)
        begin, end, trip_static = self.loop_bounds()
        skipped_carries, self.zero_init_first_dots = self.zero_init_skip_dots(
            trip_static
        )
        self.emit_carry_init(skipped_carries)
        # Side loads of the first iteration; the loop refills them one
        # iteration ahead (dependent global loads would otherwise sit on
        # the serial chain).
        if not general:
            for index, site in enumerate(self.discover_prefetch_sites()):
                self.prefetched[site] = f"md_ax{index}"
        # The epilogue's per-thread side loads (a decay row / column of its
        # pointwise chains): one register each, defined ahead of the loop
        # and loaded under the last iteration's MMAs (the program-order loop
        # and a dynamic trip count load them after the loop, ahead of the
        # drain).  Issued after the drain, the chains' first instructions
        # stall on them (gated fwd_o at s1: 11 % of the kernel's stall
        # samples on the ``gc_i - gc_j`` subtraction).
        self.epilogue_sites = self.discover_epilogue_prefetch_sites()
        self.epilogue_sites_in_loop = (
            bool(self.epilogue_sites) and not general and bool(trip_static)
        )
        for index, (node, _coords) in enumerate(self.epilogue_sites):
            self.emit(f"md_ex{index} = {self.zero(self.accesses[node].dtype)}")
        if self.prefetched:
            for (node, _coords), register in self.prefetched.items():
                self.emit(f"{register} = {self.zero(self.accesses[node].dtype)}")
            with (
                self.nest(f"if {end} > {begin}:") if trip_static is None else _NoNest()
            ):
                if trip_static != 0:
                    self.emit_prefetch_loads(begin)
            for ahead in range(1, max(tc.stages - 1, 2)):
                value = f"({begin} + {ahead})"
                if trip_static is not None and ahead < trip_static:
                    self.emit_line_prefetch(value)
                elif trip_static is None:
                    with self.nest(f"if {value} < {end}:"):
                        self.emit_line_prefetch(value)
        self.discover_tables()
        if self.table_regs:
            for register in self.table_regs.values():
                self.emit(f"{register} = cutlass.Float32(0.0)")
            for (node, _coords), register in self.table_loads.items():
                self.emit(f"{register} = {self.zero(self.accesses[node].dtype)}")
            with (
                self.nest(f"if {end} > {begin}:") if trip_static is None else _NoNest()
            ):
                if trip_static != 0:
                    self.emit_table_loads(begin)
                    self.emit_table_compute(begin)
            if self.table_loads:
                value = f"({begin} + 1)"
                if trip_static is None:
                    with self.nest(f"if {value} < {end}:"):
                        self.emit_table_loads(value)
                elif trip_static > 1:
                    self.emit_table_loads(value)
        if general and any(step.loads for step in program.derived if step.loop >= 0):
            for ahead in range(1, max(tc.stages - 1, 2)):
                value = f"({begin} + {ahead})"
                if trip_static is not None and ahead < trip_static:
                    self.emit_derived_line_prefetch(value)
                elif trip_static is None:
                    with self.nest(f"if {value} < {end}:"):
                        self.emit_derived_line_prefetch(value)
        if tc.tma:
            # The first ``S - 1`` iterations' tiles (the first iteration's
            # with a single slot) and the epilogue tiles land during the
            # carry seed.  Under a cross-tile prefetch only the CTA's first
            # tile issues them here: its predecessor issued every later
            # tile's.
            with (
                self.nest(self.lead()),
                self.nest(f"if {_PRIMS}.elect_sync():"),
                self.nest(f"if {self.phase_base} == 0:")
                if self.phase_base is not None
                else _NoNest(),
            ):
                for spec in tc.tma:
                    self.emit(f"{_PRIMS}.prefetch_tensormap({spec.param}.get_ptr())")
                if tc.tx_bytes:
                    for ahead in range(max(tc.stages - 1, 1)):
                        value = f"({begin} + {ahead})" if ahead else begin
                        if trip_static is not None and ahead < trip_static:
                            self.emit_tma_issue(value, str(ahead))
                        elif trip_static is None:
                            with self.nest(f"if {value} < {end}:"):
                                self.emit_tma_issue(value, str(ahead))
                if tc.epilogue_tx_bytes:
                    self.emit_epilogue_tma_issue()
        self.emit(self.sync)
        self.table_lookup = True
        self.bounded_ordinal = (
            "md_ring" if self.phase_base is None and self.wide_loop_bounds() else None
        )
        if self.bounded_ordinal is not None:
            self.emit(f"{self.bounded_ordinal} = cutlass.Int32(0)")
        if tc.pass_warps:
            # Warps 4-7 rewrite the operand tiles as their TMA lands, up to
            # S - 1 tiles ahead; the epilogue warps run the chain on their
            # own barrier and warp 0 waits each tile's pass before the batch
            # that reads it.
            with self.nest(f"if md_warp >= {TCGEN05_EPILOGUE_WARPS}:"):
                self.emit_pass_warp_loop(begin, end)
            self.sync = EPILOGUE_WARPS_BARRIER
            with (
                self.nest("else:"),
                self.nest(f"for {self.loop_var} in cutlass.range({begin}, {end}):"),
            ):
                if general:
                    self.emit_general_iteration(begin, end)
                else:
                    self.emit_iteration(begin, end)
                if self.bounded_ordinal is not None:
                    self.advance_ring_counter(self.bounded_ordinal, 2 * tc.stages)
            self.sync = "cute.arch.barrier()"
        else:
            # Loop-invariant per-thread side loads (a scalar read by a pass)
            # go out once ahead of the loop instead of behind every
            # iteration's TMA wait.
            loop_axis = program.loop_axis
            self.hoists.append(
                _Hoist(
                    len(self.lines),
                    self.indent,
                    len(self.values),
                    loop_axis.loop if loop_axis is not None else 0,
                )
            )
            with self.nest(f"for {self.loop_var} in cutlass.range({begin}, {end}):"):
                if general:
                    self.emit_general_iteration(begin, end)
                else:
                    self.emit_iteration(begin, end)
                if self.bounded_ordinal is not None:
                    self.advance_ring_counter(self.bounded_ordinal, 2 * tc.stages)
            self.hoists.pop()
        self.table_lookup = False
        if self.epilogue_sites and not self.epilogue_sites_in_loop:
            self.define_iteration_bases(in_loop=False)
            self.emit_epilogue_prefetch_loads()
        for index, site in enumerate(self.epilogue_sites):
            self.prefetched[site] = f"md_ex{index}"
        # Drain: the last MMA must complete before the epilogue reads TMEM.
        if trip_static != 0:
            guard = (
                self.nest(f"if {end} > {begin}:") if trip_static is None else _NoNest()
            )
            with guard:
                self.emit(f"{_RT}.mbar_wait(md_accb, ({end} - {begin} - 1) & 1)")
        self.emit(f"{_PRIMS}.tcgen05_fence({_PRIMS}.Tcgen05Fence.AFTER_THREAD_SYNC)")
        if self.phase_base is not None:
            # Every MMA of this tile completed, so every ring slot is free:
            # the next tile's leading slots go out now, under the epilogue
            # (the boxes overlapping its staging tile after its reads).
            self.emit(f"md_npid = {self.next_pid}")
            self.emit_next_tile_issue(begin, end, early=True)
        # The epilogue's derived values load their tile inputs themselves.
        self.derived_words = {}
        self.emit_epilogue()
        if persistent and tc.store_tma:
            # The next tile reuses the staging tiles the TMA stores read.
            with self.nest(f"if md_tidx == {TMA_STORE_THREAD}:"):
                self.emit(f"{_PRIMS}.cp_async_bulk_wait_group(0)")
        self.emit(f"{_PRIMS}.tcgen05_fence({_PRIMS}.Tcgen05Fence.BEFORE_THREAD_SYNC)")
        self.emit(self.sync)
        if persistent:
            # Every barrier is drained here (each TMA landed and was waited,
            # each commit waited): re-arm them at phase zero so the next tile
            # runs the same phases as a fresh CTA, then publish the inits.
            # A cross-tile prefetch leaves the ring's full barriers armed
            # for the next tile (their phases run on from the iteration
            # count) and issues its boxes the staging tile held.
            self.emit_barrier_init(ring=self.phase_base is None)
            if self.phase_base is not None:
                self.emit_next_tile_issue(begin, end, early=False)
                self.emit(f"{self.phase_base} = {self.phase_base} + ({end} - {begin})")
            self.emit(self.sync)
            if self.phase_base is not None and tc.epilogue_tx_bytes:
                # The next tile's epilogue tiles, on the re-armed (and now
                # published) ``md_efull``: they land under its loop.
                self.emit_next_tile_epilogue_issue()
            self.teardown_start = len(self.lines)
        with self.nest(self.lead()):
            self.emit(
                f"{_PRIMS}.tcgen05_fence({_PRIMS}.Tcgen05Fence.AFTER_THREAD_SYNC)"
            )
            self.emit(
                f"{_PRIMS}.tcgen05_dealloc(md_acc0, {tc.tmem_cols}, group={_PRIMS}.CTAGroup.CTA_1)"
            )
        if tc.store_tma and not persistent:
            # The TMA stores complete before the kernel ends.
            with self.nest(f"if md_tidx == {TMA_STORE_THREAD}:"):
                self.emit(f"{_PRIMS}.cp_async_bulk_wait_group(0)")
        assert plan.threads == 32 * tc.warps
        return "\n".join(self.lines) + "\n"

    def plan_cross_tile(self) -> bool:
        """Whether this persistent launch issues the next tile's leading ring
        slots under the epilogue (and set up the phase base and the next
        tile's coordinates): a single static-trip TMA ring without pass
        warps, epilogue tiles or TMA stores, over the generic
        persistent_interleaved program ids (their mixed-radix decomposition
        of ``virtual_pid + grid`` gives the next tile). Table-loaded indices
        are excluded: their current-tile bases cannot be reused for the
        next tile's lookups."""
        tc = self.tc
        _begin, _end, trip = self.loop_bounds()
        if (
            not tc.tma
            or not tc.tx_bytes
            or tc.pass_warps
            or self.general_loop
            or self.program.index_loads
            or tc.store_tma
            or not trip
        ):
            return False
        if any(
            tc.tile(dot, operand).region == REGION_LOOP
            for dot in self.program.dots_in("epilogue")
            for operand in (dot.a, dot.b)
        ):
            # An epilogue dot over a ring tile (an operand chain it shares
            # with a loop dot, ``plan_tcgen05``): the slots are not free at
            # the drain, so no box goes out ahead.
            return False
        planned = self.next_tile_coords()
        if planned is None:
            return False
        self.phase_base = "md_ib"
        self.next_pid, self.next_coords = planned
        return True

    def next_tile_coords(self) -> tuple[str, dict[str, str]] | None:
        """The next tile of this CTA's persistent walk: its virtual program
        id (``virtual_pid + grid``) and each tile coordinate name (the tile
        begins and the root / leading axis bases) -> its value there, from
        the generic persistent_interleaved program ids' mixed-radix
        decomposition (None: another program-id strategy, an XCD remap, an
        axis the decomposition does not cover, or a root loop with a begin or
        a step, which it does not add)."""
        from ..program_id import PersistentInterleavedProgramIDs

        pid = self.df.pid
        if not isinstance(pid, PersistentInterleavedProgramIDs) or self.df.config.get(
            "xcd_remap", False
        ):
            return None
        infos = pid.pid_info
        shifted = self.cg.host_function.device_ir.noncanonical_task_origin_block_ids
        if any(info.block_id in shifted for info in infos):
            return None
        counts = [f"({info.num_pids_expr(is_device=True)})" for info in infos[:-1]]
        nxt = f"({pid.virtual_pid_var} + {pid.grid_size_expr})"
        coords: dict[str, str] = {}
        for i, info in enumerate(infos):
            value = nxt
            if i:
                value = f"({value}) // ({pid.device_product(counts[:i], infos[:i])})"
            if i + 1 < len(infos):
                value = f"({value}) % ({counts[i]})"
            if info.block_size_var != "1":
                value = f"({value}) * {info.block_size_var}"
            coords[self.cg.tile_begin_var(info.block_id)] = value
        for axis in self.program.axes:
            if axis.kind in (AXIS_ROOT, AXIS_LEAD):
                begin = self.cg.tile_begin_var(axis.block_id)
                if begin not in coords:
                    return None
                coords[self.axis_base(axis)] = coords[begin]
        return nxt, coords

    def next_tile(self, text: str) -> str:
        """``text`` (a TMA coordinate) at the next tile's coordinates."""
        names = sorted(self.next_coords, key=len, reverse=True)
        pattern = r"\b(" + "|".join(re.escape(name) for name in names) + r")\b"
        return re.sub(pattern, lambda m: f"({self.next_coords[m.group(0)]})", text)

    def emit_next_tile_issue(self, begin: str, end: str, *, early: bool) -> None:
        """One elected thread: the next tile's first ``max(S - 1, 1)`` ring
        slots -- ``early`` (right after this tile's drain) arms each slot's
        full barrier and issues the boxes clear of the epilogue staging tile
        in every slot; otherwise (behind the epilogue's staging reads) the
        rest."""
        from ..program_id import PersistentProgramIDs

        tc = self.tc
        pid = self.df.pid
        assert isinstance(pid, PersistentProgramIDs)
        _begin, _end, trip = self.loop_bounds()
        assert trip
        staging = (
            tc.epilogue_staging_offset,
            tc.epilogue_staging_offset + tc.epilogue_staging_bytes,
        )
        ring = tc.stages * tc.stage_bytes

        def clear(offset: int, size: int) -> bool:
            if not tc.epilogue_staging_bytes or staging[0] >= ring:
                return True
            return all(
                slot * tc.stage_bytes + offset + size <= staging[0]
                or slot * tc.stage_bytes + offset >= staging[1]
                for slot in range(tc.stages)
            )

        specs = [t.tma or t.raw_tma for t in tc.loop_tiles]
        if not early and not any(
            clear(spec.offset + slab * spec.slab_bytes, spec.slab_bytes) is False
            for spec in specs
            if spec is not None
            for slab in range(spec.slabs)
        ):
            # Every box went out early (the staging tile lives beside the
            # ring): nothing is left for the late issue.
            return
        with (
            self.nest(self.lead()),
            self.nest(f"if {_PRIMS}.elect_sync():"),
            self.nest(f"if md_npid < {pid.total_pids_var}:"),
        ):
            for ahead in range(min(max(tc.stages - 1, 1), trip)):
                stage = (
                    f"({self.phase_base} + ({end} - {begin}) + {ahead}) % {tc.stages}"
                )
                if early:
                    self.emit(
                        f"{_PRIMS}.mbarrier_arrive_expect_tx(md_full + ({stage}), {tc.tx_bytes})"
                    )
                value = f"({begin} + {ahead})" if ahead else begin
                for spec in specs:
                    if spec is None:
                        continue
                    for slab in range(spec.slabs):
                        offset = spec.offset + slab * spec.slab_bytes
                        if clear(offset, spec.slab_bytes) != early:
                            continue
                        dst = f"md_smem + (({stage}) * {tc.stage_bytes} + {offset})"
                        coords = ", ".join(
                            self.next_tile(c)
                            for c in self.tma_coords(spec, value, slab)
                        )
                        self.emit(
                            f"{_PRIMS}.cp_async_bulk_tensor_shared_cta_global({dst}, "
                            f"{spec.param}.get_ptr(), [{coords}], md_full + ({stage}))"
                        )

    def emit_barrier_init(self, ring: bool = True) -> None:
        """Thread 0 initializes every mbarrier of the program (and frees the
        pass warps' ring slots; ``ring=False`` leaves the ring's full
        barriers alone), fenced for the async proxy."""
        tc = self.tc
        with self.nest("if md_tidx == 0:"):
            for stage in range(tc.stages):
                if ring:
                    self.emit(f"{_PRIMS}.mbarrier_init(md_full + {stage}, 1)")
                if tc.pass_warps:
                    self.emit(
                        f"{_PRIMS}.mbarrier_init(md_pass + {stage}, {32 * TCGEN05_EPILOGUE_WARPS})"
                    )
                    self.emit(f"{_PRIMS}.mbarrier_init(md_free + {stage}, 1)")
            for name in ("md_accb", "md_efull", "md_eacc"):
                self.emit(f"{_PRIMS}.mbarrier_init({name}, 1)")
            if self.general_loop:
                self.emit(f"{_PRIMS}.mbarrier_init(md_stepb, 1)")
            self.emit(f"{_PRIMS}.fence_mbarrier_init()")
            if tc.pass_warps:
                # Every slot starts free: its first tile has no earlier reader.
                for stage in range(tc.stages):
                    self.emit(f"{_PRIMS}.mbarrier_arrive(md_free + {stage})")
            self.emit('cute.arch.fence_proxy(kind="async.shared", space="cta")')

    def emit_instr_descs(self) -> None:
        """The tcgen05 instruction descriptor of every dot."""
        plan, program = self.plan, self.program
        dtype = "cutlass.BFloat16" if self.kind == "bf16" else "cutlass.Float16"
        for dot in program.dots:
            index = self.dot_index[dot.node]
            self.emit(
                f"md_idesc{index} = {_PRIMS}.Tcgen05InstrDesc.build(c_dtype=cutlass.Float32, "
                f"a_dtype={dtype}, b_dtype={dtype}, n_dim={plan.size(dot.cols)}, "
                f"m_dim={plan.size(dot.rows)}, a_major={int(not operand_k_major(dot.a))}, "
                f"b_major={int(not operand_k_major(dot.b))})"
            )

    def pass_tiles(self) -> list[Tcgen05Tile]:
        """The loop operand tiles rewritten by a pass."""
        return [
            tile
            for tile in self.tc.loop_tiles
            if tile.route in (ROUTE_SYNC, ROUTE_INPLACE, ROUTE_CONVERT)
        ]

    def pass_batch(
        self, blocks: Sequence[tuple[list[Derived | Store], list[Dot]]]
    ) -> int:
        """The first batch reading a passed tile (warp 0 waits the pass
        warps' arrival ahead of it)."""
        passed = {tile.key for tile in self.pass_tiles()}
        batch = 0
        for _steps, dots in blocks:
            if not dots:
                continue
            for dot in dots:
                for operand in (dot.a, dot.b):
                    if (
                        operand.kind == "load"
                        and self.tc.tile(dot, operand).key in passed
                    ):
                        return batch
            batch += 1
        return 0

    def emit_pass_warp_loop(self, begin: str, end: str) -> None:
        """The pass warps' loop: tile ``md_j`` is rewritten in its ring slot
        as soon as its TMA landed (the slot's previous reader, MMA(j - S),
        completed before that TMA was issued), published to the async
        proxy and signalled on the slot's pass barrier; the side loads run
        at that tile's bases (no prefetch registers: the warps have the
        whole iteration of slack)."""
        saved = (
            self.loop_var,
            self.iter_vars,
            self.evaluator,
            self.prefetched,
            self.recording,
        )
        self.loop_var = "md_j"
        self.prefetched = {}
        self.recording = None
        with self.nest(f"for md_j in cutlass.range({begin}, {end}):"):
            self.emit_iteration_header(begin)
            self.iter_vars = dict(saved[1])
            for access in self.program.accesses:
                if self.loop_dependent(access):
                    self.iter_vars[access.node] = self.iteration_base(access, "md_j")
            self.evaluator = _PassEvaluator(self)
            # The slot's previous tile's MMAs completed (the prologue arrived
            # once per slot for the first tiles); then its TMA landed, when
            # a tile comes by TMA.
            self.emit(f"{_RT}.mbar_wait_sleep(md_free + md_stage, md_round)")
            self.emit_passes(
                self.pass_tiles(),
                "md_stage",
                f"{_RT}.mbar_wait_sleep(md_full + (md_stage), md_round)",
                f"(md_tidx - {32 * TCGEN05_EPILOGUE_WARPS})",
                32 * TCGEN05_EPILOGUE_WARPS,
            )
            self.emit(f"{_PRIMS}.mbarrier_arrive(md_pass + md_stage)")
            if self.bounded_ordinal is not None:
                self.advance_ring_counter(self.bounded_ordinal, 2 * self.tc.stages)
        (
            self.loop_var,
            self.iter_vars,
            self.evaluator,
            self.prefetched,
            self.recording,
        ) = saved

    def emit_iteration_header(self, begin: str) -> str:
        """The loop axis base, the ring slot and its phase of iteration
        ``md_i``; returns the iteration offset expression."""
        tc, program = self.tc, self.program
        loop = self.loop_var
        offset = self.bounded_ordinal or (
            loop if begin == "0" else f"({loop} - {begin})"
        )
        if program.loop_axis is not None:
            self.emit(
                f"{self.axis_base(program.loop_axis)} = "
                f"{self.axis_product(program.loop_axis, loop)}"
            )
        # The ring's full barriers count the CTA's iterations across its
        # tiles under a cross-tile prefetch (``phase_base``).
        ring = offset if self.phase_base is None else f"({self.phase_base} + {offset})"
        self.emit(f"md_stage = {ring} % {tc.stages}")
        self.emit(f"md_round = ({ring} // {tc.stages}) & 1")
        return offset

    def emit_iteration(self, begin: str, end: str) -> None:
        tc, program = self.tc, self.program
        loop = self.loop_var
        offset = self.emit_iteration_header(begin)
        self.emit(f"md_parity = {offset} % 2")
        self.define_iteration_bases(in_loop=True)
        self.evaluator = _PassEvaluator(self)
        with self.nest(f"if {loop} > {begin}:"):
            self.emit(f"{_RT}.mbar_wait(md_accb, md_parity ^ 1)")
            self.emit(
                f"{_PRIMS}.tcgen05_fence({_PRIMS}.Tcgen05Fence.AFTER_THREAD_SYNC)"
            )
        # Every thread runs this iteration's operand passes into slot i % S
        # (its previous reader, MMA(i - S), completed with the acc_ready
        # just waited) before the barrier.
        waited_full = not tc.pass_warps and any(
            tile.route in (ROUTE_INPLACE, ROUTE_CONVERT) for tile in tc.loop_tiles
        )
        if self.has_passes(tc.loop_tiles) and not tc.pass_warps:
            self.emit_passes(
                tc.loop_tiles,
                "md_stage",
                f"{_RT}.mbar_wait(md_full + (md_stage), md_round)",
                "md_tidx",
                self.loop_threads,
            )
        loop_dots = program.dots_in("loop")
        carry_in = [s for s in program.stores if s.source == "carry_in"]
        carry_out = [s for s in program.stores if s.source == "body"]
        prepared = [dot for dot in loop_dots if self.prepares(dot)]
        tma_stores = self.tma_stores(carry_in)
        loop_staged = [
            s
            for s in tc.staged_stores
            if s.region == "loop"
            and s.source == "carry_in"
            and s.access.node not in tc.store_tma
        ]
        # The snapshot stores of the carry go out after the MMA issue: the
        # tensor-memory read alone gates the MMA (the WAR hazard), while
        # the pack, the staging writes and their proxy fence run under the
        # MMA; a second barrier then hands the staging tile to its drain
        # (the store warps, the TMA store thread or every thread).  On the
        # s2 vanilla forward the pack and staging writes ahead of the
        # barrier were 6 of 122 us.  With store warps the epilogue warps'
        # iteration is one branch of ``md_epi`` (the registers of a staged
        # ``if`` do not outlive it) and the store warps' the other; both
        # branches run the same barriers.  Under pass warps the snapshot
        # keeps its place ahead of the barrier: the operand passes are
        # already off the chain there and the second (named) barrier cost
        # the pinned s2 bwd_dh 175 -> 179 us.
        late = bool(carry_in) and not tc.pass_warps
        split = late and tc.store_warps > 0
        # The ring refill (iteration i + S - 1 into slot (i - 1) % S, whose
        # reader MMA(i - 1) completed with the acc wait at the top): with
        # store warps the first of them issues it right after the barrier
        # (they idle until the hand-off); otherwise the MMA warp issues it
        # after its commit, under the MMA.  On an epilogue warp ahead of its
        # pack it delayed the hand-off (gated s2 forward 177 -> 182 us).
        refill = bool(tc.tx_bytes) and tc.stages > 1
        refill_warp = TCGEN05_EPILOGUE_WARPS if split else None
        ahead = tc.stages - 1

        def emit_loads() -> None:
            loaded: set[int] = set()
            for store in carry_in:
                slot = program.frag_slots[store.frag]
                if slot not in loaded:
                    self.emit_ld(slot)
                    loaded.add(slot)
            for dot in prepared:
                self.emit_rescale(dot, loaded)

        def emit_snapshots() -> None:
            for store in carry_in:
                slot = program.frag_slots[store.frag]
                with self.row_guard(slot):
                    if store in tc.staged_stores:
                        self.emit_stage_in(store, "md_parity", evaluate=False)
                    else:
                        self.emit_direct_store(store)
            if tma_stores:
                # The staging writes, to the async proxy (the writers
                # only: the fence costs every thread that runs it).
                self.emit('cute.arch.fence_proxy(kind="async.shared", space="cta")')

        def emit_mmas() -> None:
            with self.nest(self.lead()):
                self.emit(
                    f"{_PRIMS}.tcgen05_fence({_PRIMS}.Tcgen05Fence.AFTER_THREAD_SYNC)"
                )
                if tc.tx_bytes and not waited_full:
                    self.emit(f"{_RT}.mbar_wait(md_full + md_stage, md_round)")
                if tc.pass_warps:
                    self.emit(f"{_RT}.mbar_wait(md_pass + md_stage, md_round)")
                for dot in loop_dots:
                    self.emit_dot_mmas(
                        dot,
                        "md_stage",
                        accumulate=dot.acc is not None
                        and dot.node not in self.zero_init_first_dots,
                    )
                with self.nest(f"if {_PRIMS}.elect_sync():"):
                    self.emit(
                        f"{_PRIMS}.tcgen05_commit(md_accb, group={_PRIMS}.CTAGroup.CTA_1)"
                    )
                    if tc.pass_warps:
                        self.emit(
                            f"{_PRIMS}.tcgen05_commit(md_free + md_stage, group={_PRIMS}.CTAGroup.CTA_1)"
                        )
                    if refill and refill_warp is None:
                        with self.nest(f"if {loop} + {ahead} < {end}:"):
                            self.emit_tma_issue(
                                f"({loop} + {ahead})",
                                f"(md_stage + {ahead}) % {tc.stages}",
                            )

        def emit_refill() -> None:
            if not refill or refill_warp is None:
                return
            with (
                self.nest(f"if md_warp == {refill_warp}:"),
                self.nest(f"if {_PRIMS}.elect_sync():"),
                self.nest(f"if {loop} + {ahead} < {end}:"),
            ):
                self.emit_tma_issue(
                    f"({loop} + {ahead})", f"(md_stage + {ahead}) % {tc.stages}"
                )

        def emit_side_loads() -> None:
            # The next iteration's side loads land in their registers while
            # the MMA runs (issued after the drain they stalled the gated
            # forward's pass: 177 -> 186 us at s2); the lines of the
            # iteration a ring depth ahead go to L2.
            if not self.prefetched:
                return
            with self.nest(f"if {loop} + 1 < {end}:"):
                self.emit_prefetch_loads(f"({loop} + 1)")
            ahead_lines = max(tc.stages - 1, 2)
            with self.nest(f"if {loop} + {ahead_lines} < {end}:"):
                self.emit_line_prefetch(f"({loop} + {ahead_lines})")

        def emit_drain(idx: str, threads: int) -> None:
            if tma_stores:
                with self.nest(f"if md_tidx == {TMA_STORE_THREAD}:"):
                    self.emit_tma_stores(tma_stores, "md_parity", loop)
                    self.emit(f"{_PRIMS}.cp_async_bulk_wait_group(1, read=True)")
            for store in loop_staged:
                self.emit_stage_out(store, "md_parity", loop, idx, threads)

        if not late:
            # Fail closed: the snapshot ahead of the barrier, the refill by
            # the MMA warp after its commit, the drain after the MMA block.
            if carry_in or prepared:
                with self.block("if md_epi:"):
                    loaded: set[int] = set()
                    for store in carry_in:
                        slot = program.frag_slots[store.frag]
                        if slot not in loaded:
                            self.emit_ld(slot)
                            loaded.add(slot)
                        with self.row_guard(slot):
                            if store in tc.staged_stores:
                                self.emit_stage_in(store, "md_parity", evaluate=False)
                            else:
                                self.emit_direct_store(store)
                    for dot in prepared:
                        self.emit_rescale(dot, loaded)
                    if tma_stores:
                        # The staging writes, to the async proxy (the writers
                        # only: the fence costs every thread that runs it).
                        self.emit(
                            'cute.arch.fence_proxy(kind="async.shared", space="cta")'
                        )
                self.emit(
                    f"{_PRIMS}.tcgen05_fence({_PRIMS}.Tcgen05Fence.BEFORE_THREAD_SYNC)"
                )
            self.emit(self.sync)
            with self.nest(self.lead()):
                self.emit(
                    f"{_PRIMS}.tcgen05_fence({_PRIMS}.Tcgen05Fence.AFTER_THREAD_SYNC)"
                )
                if tc.tx_bytes and not waited_full:
                    self.emit(f"{_RT}.mbar_wait(md_full + md_stage, md_round)")
                if tc.pass_warps:
                    self.emit(f"{_RT}.mbar_wait(md_pass + md_stage, md_round)")
                for dot in loop_dots:
                    self.emit_dot_mmas(
                        dot,
                        "md_stage",
                        accumulate=dot.acc is not None
                        and dot.node not in self.zero_init_first_dots,
                    )
                if tma_stores:
                    with self.nest(f"if md_tidx == {TMA_STORE_THREAD}:"):
                        self.emit_tma_stores(tma_stores, "md_parity", loop)
                        self.emit(f"{_PRIMS}.cp_async_bulk_wait_group(1, read=True)")
                with self.nest(f"if {_PRIMS}.elect_sync():"):
                    self.emit(
                        f"{_PRIMS}.tcgen05_commit(md_accb, group={_PRIMS}.CTAGroup.CTA_1)"
                    )
                    if tc.pass_warps:
                        self.emit(
                            f"{_PRIMS}.tcgen05_commit(md_free + md_stage, group={_PRIMS}.CTAGroup.CTA_1)"
                        )
                    if tc.tx_bytes and tc.stages > 1:
                        ahead = tc.stages - 1
                        with self.nest(f"if {loop} + {ahead} < {end}:"):
                            self.emit_tma_issue(
                                f"({loop} + {ahead})",
                                f"(md_stage + {ahead}) % {tc.stages}",
                            )
            # The epilogue's side loads go out under the last iteration's MMAs.
            if self.epilogue_sites_in_loop:
                with self.nest(f"if {loop} + 1 == {end}:"):
                    self.emit_epilogue_prefetch_loads()
            if tc.tx_bytes and tc.stages == 1:
                # Refill after the MMA completed: every thread waits the commit
                # (the next iteration's wait is then immediate).
                self.emit(f"{_RT}.mbar_wait(md_accb, md_parity)")
                with (
                    self.nest(self.lead()),
                    self.nest(f"if {_PRIMS}.elect_sync():"),
                    self.nest(f"if {loop} + 1 < {end}:"),
                ):
                    self.emit_tma_issue(f"({loop} + 1)", "0")
            # The next iteration's side loads land in their registers while the
            # MMA runs; the lines of the iteration a ring depth ahead go to L2.
            if self.prefetched:
                with self.nest(f"if {loop} + 1 < {end}:"):
                    self.emit_prefetch_loads(f"({loop} + 1)")
                ahead = max(tc.stages - 1, 2)
                with self.nest(f"if {loop} + {ahead} < {end}:"):
                    self.emit_line_prefetch(f"({loop} + {ahead})")
            self.emit_tables_ahead(loop, end, 0)
            # The snapshots stream out while the MMA runs: the store warps, or
            # the epilogue warps when there are none (packing the rows after the
            # issue instead, with the previous iteration's drain, measured 122
            # vs 104 us on the s2 forward).
            if loop_staged:
                if tc.store_warps:
                    nest = self.nest(f"if md_warp >= {TCGEN05_EPILOGUE_WARPS}:")
                    idx, threads = (
                        f"(md_tidx - {32 * TCGEN05_EPILOGUE_WARPS})",
                        32 * tc.store_warps,
                    )
                else:
                    nest = _NoNest()
                    idx, threads = "md_tidx", self.loop_threads
                with nest:
                    for store in loop_staged:
                        self.emit_stage_out(store, "md_parity", loop, idx, threads)
            if carry_out:
                # A snapshot after the dot: wait for this iteration's MMA.
                self.emit(f"{_RT}.mbar_wait(md_accb, md_parity)")
                self.emit(
                    f"{_PRIMS}.tcgen05_fence({_PRIMS}.Tcgen05Fence.AFTER_THREAD_SYNC)"
                )
                self.vec = "md_vo"
                with self.block("if md_epi:"):
                    loaded = set()
                    for store in carry_out:
                        slot = program.frag_slots[store.frag]
                        if slot not in loaded:
                            self.emit_ld(slot)
                            loaded.add(slot)
                        with self.row_guard(slot):
                            self.emit_direct_store(store)
                self.vec = "md_v"
                self.emit(
                    f"{_PRIMS}.tcgen05_fence({_PRIMS}.Tcgen05Fence.BEFORE_THREAD_SYNC)"
                )
            self.emit_tables_ahead(loop, end, 1)
            return
        if not split:
            # Every warp of the loop is an epilogue warp (``md_epi`` holds).
            emit_loads()
            self.emit(
                f"{_PRIMS}.tcgen05_fence({_PRIMS}.Tcgen05Fence.BEFORE_THREAD_SYNC)"
            )
            self.emit(self.sync)
            emit_refill()
            emit_mmas()
            emit_side_loads()
            emit_snapshots()
            if tma_stores or loop_staged:
                self.emit(self.sync)
                emit_drain("md_tidx", self.loop_threads)
        else:
            # The store warps alone drain the staging tile: the epilogue
            # warps taking half of the packets after their pack lengthened
            # their path (130 vs 122 us on the s2 forward).
            with self.block("if md_epi:"):
                emit_loads()
                self.emit(
                    f"{_PRIMS}.tcgen05_fence({_PRIMS}.Tcgen05Fence.BEFORE_THREAD_SYNC)"
                )
                self.emit(self.sync)
                emit_mmas()
                emit_side_loads()
                emit_snapshots()
                if loop_staged:
                    self.emit(self.sync)
            with self.nest("else:"):
                self.emit(self.sync)
                emit_refill()
                emit_side_loads()
                if loop_staged:
                    self.emit(self.sync)
                    emit_drain(
                        f"(md_tidx - {32 * TCGEN05_EPILOGUE_WARPS})",
                        32 * tc.store_warps,
                    )
        # The epilogue's side loads go out under the last iteration's MMAs.
        if self.epilogue_sites_in_loop:
            with self.nest(f"if {loop} + 1 == {end}:"):
                self.emit_epilogue_prefetch_loads()
        if tc.tx_bytes and tc.stages == 1:
            # Refill after the MMA completed: every thread waits the commit
            # (the next iteration's wait is then immediate).
            self.emit(f"{_RT}.mbar_wait(md_accb, md_parity)")
            with (
                self.nest(self.lead()),
                self.nest(f"if {_PRIMS}.elect_sync():"),
                self.nest(f"if {loop} + 1 < {end}:"),
            ):
                self.emit_tma_issue(f"({loop} + 1)", "0")
        self.emit_tables_ahead(loop, end, 0)
        if carry_out:
            # A snapshot after the dot: wait for this iteration's MMA.
            self.emit(f"{_RT}.mbar_wait(md_accb, md_parity)")
            self.emit(
                f"{_PRIMS}.tcgen05_fence({_PRIMS}.Tcgen05Fence.AFTER_THREAD_SYNC)"
            )
            self.vec = "md_vo"
            with self.block("if md_epi:"):
                loaded = set()
                for store in carry_out:
                    slot = program.frag_slots[store.frag]
                    if slot not in loaded:
                        self.emit_ld(slot)
                        loaded.add(slot)
                    with self.row_guard(slot):
                        self.emit_direct_store(store)
            self.vec = "md_v"
            self.emit(
                f"{_PRIMS}.tcgen05_fence({_PRIMS}.Tcgen05Fence.BEFORE_THREAD_SYNC)"
            )
        self.emit_tables_ahead(loop, end, 1)

    # -- the program-order loop body ---------------------------------------------

    @property
    def general_loop(self) -> bool:
        return program_order_loop(self.program)

    def loop_blocks(self) -> list[tuple[list[Derived | Store], list[Dot]]]:
        """The loop body (``program.steps`` without the hoisted snapshots) as
        blocks of epilogue-warp work followed by a batch of dots issued
        together: a step reading a slot a dot of the pending batch writes --
        or writing a slot the batch reads -- opens a new block (the batch
        is committed and waited first); a dot accumulating in place onto a
        batch dot joins the batch (the tensor core orders them)."""
        program = self.program
        blocks: list[tuple[list[Derived | Store], list[Dot]]] = []
        steps: list[Derived | Store] = []
        dots: list[Dot] = []
        produced: set[int] = set()
        batch_reads: set[int] = set()

        def flush() -> None:
            nonlocal steps, dots, produced, batch_reads
            if steps or dots:
                blocks.append((steps, dots))
            steps, dots, produced, batch_reads = [], [], set(), set()

        for step in program.steps:
            if isinstance(step, Store) and step.source == "carry_in":
                continue
            if isinstance(step, Dot):
                reads = {
                    program.frag_slots[op.frag]
                    for op in (step.a, step.b)
                    if op.kind == "frag" and op.frag is not None
                }
                if step.acc_slot is not None and (
                    self.prepares(step) or step.acc_frag not in produced_nodes(dots)
                ):
                    reads.add(step.acc_slot)
                if reads & produced:
                    flush()
                dots.append(step)
                produced.add(step.slot)
                batch_reads |= reads
                continue
            if isinstance(step, Derived):
                reads = {program.frag_slots[frag] for frag in step.frags}
                writes = step.slot
            else:
                reads = {program.frag_slots[step.frag]}
                writes = -1
            if (reads & produced) or writes in batch_reads or writes in produced:
                flush()
            steps.append(step)
        flush()
        return blocks

    def emit_general_iteration(self, begin: str, end: str) -> None:
        """One iteration of the program-order loop body (see ``loop_blocks``):
        the acc wait, the operand passes, then per block the epilogue-warp
        work (snapshots in the first, derived values, body stores, exchange
        tiles and accumulator preparation of the block's dots), a barrier
        and warp 0's batch issue with its commit; intermediate batches commit
        to the step barrier, the last one to acc_ready."""
        tc, program = self.tc, self.program
        loop = self.loop_var
        offset = self.emit_iteration_header(begin)
        self.emit(f"md_parity = {offset} % 2")
        self.define_iteration_bases(in_loop=True)
        self.evaluator = _PassEvaluator(self)
        blocks = self.loop_blocks()
        batches = [index for index, (_steps, dots) in enumerate(blocks) if dots]
        assert batches, "a loop body without a dot"
        step_commits = len(batches) - 1
        carry_in = [s for s in program.stores if s.source == "carry_in"]
        # The loop's derived values' tile inputs (an epilogue derived value
        # loads its own in the epilogue: hoisted here they would read a
        # stored tensor ahead of the last iteration's store).
        self.derived_words = {}
        loop_derived = [step for step in program.derived if step.loop >= 0]
        for step in loop_derived:
            self.emit_derived_prefetch(step)
        if any(step.loads for step in loop_derived):
            ahead = max(tc.stages - 1, 2)
            with self.nest(f"if {loop} + {ahead} < {end}:"):
                self.emit_derived_line_prefetch(f"({loop} + {ahead})")
        # Bulk groups per iteration issued with a batch (a trailing block's
        # group has no commit behind it and is drained by the next
        # iteration's first batch).
        groups = 0
        pending_stores: list[Store] = self.tma_stores(carry_in)
        for steps, dots in blocks:
            pending_stores.extend(
                self.tma_stores([step for step in steps if isinstance(step, Store)])
            )
            if dots and pending_stores:
                groups += 1
                pending_stores = []
        with self.nest(f"if {loop} > {begin}:"):
            self.emit(f"{_RT}.mbar_wait(md_accb, md_parity ^ 1)")
            self.emit(
                f"{_PRIMS}.tcgen05_fence({_PRIMS}.Tcgen05Fence.AFTER_THREAD_SYNC)"
            )
        # The passes no dot of the first batch reads run together after the
        # issue of the batch before their earliest reader (under those MMAs)
        # instead of ahead of the first barrier, published by the next
        # block's proxy fence; the window is shorter than a pass, so only its
        # slack is won (s2: gated fwd_h_delta 372 -> 352 us, dstate 557 ->
        # 550; a second window and its own fence cost dstate 14 us).
        late_passes = {} if tc.pass_warps else self.late_pass_windows(blocks)
        late_window = min(late_passes.values(), default=-1)
        late_tiles = [t for t in tc.loop_tiles if t.key in late_passes]
        pass_pending = False
        passed = {t.key for t in self.pass_tiles()} if tc.pass_warps else set()
        top_tiles = [
            t for t in tc.loop_tiles if t.key not in late_passes and t.key not in passed
        ]
        pass_batch = self.pass_batch(blocks) if tc.pass_warps else -1
        waited_full = any(
            tile.route in (ROUTE_INPLACE, ROUTE_CONVERT) for tile in top_tiles
        )
        if self.has_passes(top_tiles):
            self.emit_passes(
                top_tiles,
                "md_stage",
                f"{_RT}.mbar_wait(md_full + (md_stage), md_round)",
                "md_tidx",
                self.loop_threads,
            )
        if tc.tx_bytes and tc.stages > 1:
            # The slot refilled here was read by the previous iteration's
            # batches, all complete with the acc wait above.
            ahead = tc.stages - 1
            with (
                self.nest(self.lead()),
                self.nest(f"if {_PRIMS}.elect_sync():"),
                self.nest(f"if {loop} + {ahead} < {end}:"),
            ):
                self.emit_tma_issue(
                    f"({loop} + {ahead})", f"(md_stage + {ahead}) % {tc.stages}"
                )
        written: set[tuple[object, ...]] = set()
        # Exchange tiles of the carry at loop entry are written in the first
        # block when nothing before their dot rewrites the carry.
        hoisted: list[Tcgen05Tile] = []
        touched: set[int] = set()
        for step in program.steps:
            if isinstance(step, Dot):
                for operand in (step.a, step.b):
                    frag = operand.frag
                    if frag is not None and frag in program.carry_placeholders:
                        slot = program.frag_slots[frag]
                        tile = tc.tile(step, operand)
                        if slot not in touched and tile.key not in written:
                            hoisted.append(tile)
                            written.add(tile.key)
                touched.add(step.slot)
            elif isinstance(step, Derived):
                touched.add(step.slot)
        batch_index = 0
        # Staged body stores waiting for the barrier of the next batch.
        drains: list[Store] = []
        tma_snapshots = self.tma_stores(carry_in)
        for index, (steps, dots) in enumerate(blocks):
            if index > 0:
                previous = batch_index - 1
                if previous == step_commits:
                    self.emit(f"{_RT}.mbar_wait(md_accb, md_parity)")
                else:
                    self.emit(
                        f"{_RT}.mbar_wait(md_stepb, ({offset} * {step_commits} + {previous}) & 1)"
                    )
                self.emit(
                    f"{_PRIMS}.tcgen05_fence({_PRIMS}.Tcgen05Fence.AFTER_THREAD_SYNC)"
                )
            exchanges = list(hoisted) if index == 0 else []
            for dot in dots:
                for operand in (dot.a, dot.b):
                    if operand.kind != "frag":
                        continue
                    tile = tc.tile(dot, operand)
                    if tile.key not in written:
                        written.add(tile.key)
                        exchanges.append(tile)
            preps = [dot for dot in dots if self.prepares(dot)]
            snapshots = carry_in if index == 0 else []
            if snapshots or steps or exchanges or preps:
                with self.block("if md_epi:"):
                    self.slot_regs = {}
                    loaded: set[int] = set()
                    for store in snapshots:
                        slot = program.frag_slots[store.frag]
                        if slot not in loaded:
                            self.emit_ld(slot)
                            loaded.add(slot)
                        with self.row_guard(slot):
                            if store in tc.staged_stores:
                                self.emit_stage_in(store, "md_parity", evaluate=False)
                            else:
                                self.emit_direct_store(store)
                    for step in steps:
                        if isinstance(step, Derived):
                            self.emit_derived(step, loaded)
                        else:
                            slot = program.frag_slots[step.frag]
                            if slot not in loaded:
                                self.emit_ld(slot)
                                loaded.add(slot)
                            with self.row_guard(slot):
                                if step in tc.staged_stores:
                                    self.emit_stage_in(step, "md_parity", evaluate=True)
                                    drains.append(step)
                                else:
                                    self.emit_direct_store(step)
                    for tile in exchanges:
                        source = cast("int", tile.source_slot)
                        if source not in loaded:
                            self.emit_ld(source)
                            loaded.add(source)
                        self.emit_exchange(tile)
                    for dot in preps:
                        self.emit_rescale(
                            dot, loaded, prefix=self.df.new_var("md_rs") + "_"
                        )
                    self.slot_regs = {}
                    staged_tma = self.tma_stores(
                        [step for step in steps if isinstance(step, Store)]
                    )
                    if staged_tma or (index == 0 and tma_snapshots):
                        self.emit(
                            'cute.arch.fence_proxy(kind="async.shared", space="cta")'
                        )
                if exchanges or pass_pending:
                    self.emit('cute.arch.fence_proxy(kind="async.shared", space="cta")')
                    pass_pending = False
                self.emit(
                    f"{_PRIMS}.tcgen05_fence({_PRIMS}.Tcgen05Fence.BEFORE_THREAD_SYNC)"
                )
            elif pass_pending and dots:
                self.emit('cute.arch.fence_proxy(kind="async.shared", space="cta")')
                pass_pending = False
            if not dots:
                continue
            self.emit(self.sync)
            tma_now = [
                *(tma_snapshots if batch_index == 0 else []),
                *self.tma_stores(drains),
            ]
            with self.nest(self.lead()):
                self.emit(
                    f"{_PRIMS}.tcgen05_fence({_PRIMS}.Tcgen05Fence.AFTER_THREAD_SYNC)"
                )
                if batch_index == 0 and tc.tx_bytes and not waited_full:
                    self.emit(f"{_RT}.mbar_wait(md_full + md_stage, md_round)")
                if batch_index == pass_batch:
                    self.emit(f"{_RT}.mbar_wait(md_pass + md_stage, md_round)")
                for dot in dots:
                    self.emit_dot_mmas(dot, "md_stage", accumulate=dot.acc is not None)
                if tma_now:
                    with self.nest(f"if md_tidx == {TMA_STORE_THREAD}:"):
                        self.emit_tma_stores(tma_now, "md_parity", loop)
                        self.emit(
                            f"{_PRIMS}.cp_async_bulk_wait_group({groups}, read=True)"
                        )
                barrier = "md_accb" if batch_index == step_commits else "md_stepb"
                with self.nest(f"if {_PRIMS}.elect_sync():"):
                    self.emit(
                        f"{_PRIMS}.tcgen05_commit({barrier}, group={_PRIMS}.CTAGroup.CTA_1)"
                    )
                    if tc.pass_warps and batch_index == step_commits:
                        self.emit(
                            f"{_PRIMS}.tcgen05_commit(md_free + md_stage, group={_PRIMS}.CTAGroup.CTA_1)"
                        )
            for store in drains:
                if store.access.node not in tc.store_tma:
                    self.emit_stage_out(
                        store, "md_parity", loop, "md_tidx", self.loop_threads
                    )
            drains = []
            if batch_index == 0:
                # The snapshots stream out while the first batch runs.
                loop_staged = [
                    s
                    for s in tc.staged_stores
                    if s.region == "loop"
                    and s.source == "carry_in"
                    and s.access.node not in tc.store_tma
                ]
                if loop_staged:
                    if tc.store_warps:
                        nest = self.nest(f"if md_warp >= {TCGEN05_EPILOGUE_WARPS}:")
                        idx, threads = (
                            f"(md_tidx - {32 * TCGEN05_EPILOGUE_WARPS})",
                            32 * tc.store_warps,
                        )
                    else:
                        nest = _NoNest()
                        idx, threads = "md_tidx", self.loop_threads
                    with nest:
                        for store in loop_staged:
                            self.emit_stage_out(store, "md_parity", loop, idx, threads)
            if batch_index == late_window:
                self.emit_passes(
                    late_tiles,
                    "md_stage",
                    f"{_RT}.mbar_wait(md_full + (md_stage), md_round)",
                    "md_tidx",
                    self.loop_threads,
                    fence=False,
                )
                pass_pending = True
            self.emit_tables_ahead(loop, end, batch_index)
            batch_index += 1
        if drains:
            # Body stores of the trailing block drain behind their own barrier.
            self.emit(self.sync)
            trailing = self.tma_stores(drains)
            if trailing:
                with self.nest(f"if md_tidx == {TMA_STORE_THREAD}:"):
                    self.emit_tma_stores(trailing, "md_parity", loop)
                    if not groups:
                        # No batch waits in this loop: the previous
                        # iteration's group is read out here, before the
                        # commit of the next iteration's batch that the
                        # stage-in reusing its buffer waits on.
                        self.emit(f"{_PRIMS}.cp_async_bulk_wait_group(1, read=True)")
            for store in drains:
                if store.access.node not in tc.store_tma:
                    self.emit_stage_out(
                        store, "md_parity", loop, "md_tidx", self.loop_threads
                    )
        if tc.tx_bytes and tc.stages == 1:
            # Refill after every batch read the slot (the next iteration's
            # acc wait is then immediate).
            self.emit(f"{_RT}.mbar_wait(md_accb, md_parity)")
            with (
                self.nest(self.lead()),
                self.nest(f"if {_PRIMS}.elect_sync():"),
                self.nest(f"if {loop} + 1 < {end}:"),
            ):
                self.emit_tma_issue(f"({loop} + 1)", "0")
        self.emit_tables_ahead(loop, end, step_commits + 1)

    # -- epilogue -----------------------------------------------------------------

    def emit_epilogue_commit_wait(self) -> None:
        """Warp 0 commits the epilogue MMAs issued so far; every thread
        waits (phase = the number of epilogue commits)."""
        with self.nest(self.lead()), self.nest(f"if {_PRIMS}.elect_sync():"):
            self.emit(
                f"{_PRIMS}.tcgen05_commit(md_eacc, group={_PRIMS}.CTAGroup.CTA_1)"
            )
        self.emit(f"{_RT}.mbar_wait(md_eacc, {self.epilogue_commits & 1})")
        self.emit(f"{_PRIMS}.tcgen05_fence({_PRIMS}.Tcgen05Fence.AFTER_THREAD_SYNC)")
        self.epilogue_commits += 1

    def emit_exchange(self, tile: Tcgen05Tile) -> None:
        """Epilogue warps: the fragment operand's value (its pointwise chain
        over the finished accumulator) per element of this thread's row,
        packed into the UMMA exchange tile."""
        operand = tile.operand
        slot = tile.source_slot
        assert slot is not None
        self.slot(slot)
        es = tile.elem_bytes
        per_packet = 16 // es
        value = self.pass_value(operand)
        self.hoist_scalars(value)
        row = self.row_var(slot)
        with self.row_guard(slot):
            for col in range(0, self.local_cols(slot), per_packet):
                values = []
                for c in range(col, col + per_packet):
                    self.evaluator.reg = (c // TCGEN05_LD_COLS, c % TCGEN05_LD_COLS)  # type: ignore[assignment]
                    coords = self.element_coords(value, slot, c, operand.swap)
                    values.append(self.evaluator.evaluate(value, coords))
                self.evaluator.reg = None
                words = [
                    self.pack(values[2 * q], values[2 * q + 1], operand.dtype)
                    for q in range(4)
                ]
                chunk = self.chunk_expr(slot, col // per_packet, per_packet)
                address = self.tile_address(tile, "0", row, chunk)
                self.emit(f"{_RUNTIME}.sts_v4_b32({address}, {', '.join(words)})")

    def emit_epilogue(self) -> None:
        tc, program = self.tc, self.program
        dots = program.dots_in("epilogue")
        stores = program.stores_in("epilogue")
        if not dots and not stores:
            return
        self.evaluator = _PassEvaluator(self)
        self.define_iteration_bases(in_loop=False)
        # Slots written by epilogue dots whose commit has not been waited.
        pending: set[int] = set()
        # Exchange tiles already written.
        built: set[tuple[object, ...]] = set()

        def settle(slots: Sequence[int]) -> None:
            if any(slot in pending for slot in slots):
                self.emit_epilogue_commit_wait()
                pending.clear()

        if tc.epilogue_tx_bytes:
            self.emit(f"{_RT}.mbar_wait(md_efull, 0)")
        if self.has_passes(tc.epilogue_tiles):
            self.emit_passes(tc.epilogue_tiles, "0", None, "md_tidx", self.plan.threads)
        issued: list[Dot] = []

        def issue(dot: Dot) -> None:
            # Exchange tiles and accumulator preparation of this dot, after
            # the commits they depend on.
            exchanges = [
                self.tc.tile(dot, operand)
                for operand in (dot.a, dot.b)
                if operand.kind == "frag"
                and self.tc.tile(dot, operand).key not in built
            ]
            sources = [cast("int", tile.source_slot) for tile in exchanges]
            if dot.acc_frag is not None:
                assert dot.acc_slot is not None
                sources.append(dot.acc_slot)
            settle(sources)
            prepares = self.prepares(dot)
            if exchanges or prepares:
                with self.block("if md_epi:"):
                    loaded: set[int] = set()
                    for tile in exchanges:
                        source = cast("int", tile.source_slot)
                        if source not in loaded:
                            self.emit_ld(source)
                            loaded.add(source)
                        self.emit_exchange(tile)
                        built.add(tile.key)
                    if prepares:
                        self.emit_rescale(dot, loaded)
                if exchanges:
                    self.emit('cute.arch.fence_proxy(kind="async.shared", space="cta")')
                self.emit(
                    f"{_PRIMS}.tcgen05_fence({_PRIMS}.Tcgen05Fence.BEFORE_THREAD_SYNC)"
                )
                self.emit(self.sync)
            elif not issued:
                # The first dot after the epilogue passes still needs them
                # published.
                self.emit(self.sync)
            with self.nest(self.lead()):
                self.emit(
                    f"{_PRIMS}.tcgen05_fence({_PRIMS}.Tcgen05Fence.AFTER_THREAD_SYNC)"
                )
                self.emit_dot_mmas(dot, "0", accumulate=dot.acc is not None)
            pending.add(dot.slot)
            issued.append(dot)

        staged_count = 0

        def emit_store(store: Store, index: int) -> None:
            nonlocal staged_count
            slot = program.frag_slots[store.frag]
            settle([slot])
            self.vec = f"md_ve{index}_"
            if store in tc.staged_stores:
                if staged_count:
                    # The previous drain must have read the staging tile.
                    self.emit(self.sync)
                staged_count += 1
                with self.block("if md_epi:"):
                    self.emit_ld(slot)
                    with self.row_guard(slot):
                        self.emit_stage_in(store, "0", evaluate=True)
                self.vec = "md_v"
                self.emit(self.sync)
                self.emit_stage_out(
                    store, "0", self.loop_var, "md_tidx", self.plan.threads
                )
            else:
                with self.block("if md_epi:"):
                    self.emit_ld(slot)
                    with self.row_guard(slot):
                        self.emit_direct_store(store)
                self.vec = "md_v"

        # Program order: a store reads its slot after the commits pending
        # on it; the results stream out through the staging tile (or pair
        # stores).
        by_node: dict[Node, Dot | Store] = {dot.node: dot for dot in dots}
        by_node.update({store.access.node: store for store in stores})
        order = program.epilogue_order or (
            *(dot.node for dot in dots),
            *(store.access.node for store in stores),
        )
        for index, node in enumerate(order):
            item = by_node[node]
            if isinstance(item, Dot):
                issue(item)
            else:
                emit_store(item, index)
        if pending:
            self.emit_epilogue_commit_wait()
            pending.clear()


class _NoNest:
    def __enter__(self) -> None:
        return None

    def __exit__(self, *exc_info: object) -> None:
        return None


__all__ = [
    "MMA_DAG_TCGEN05",
    "TCGEN05_DEFAULT_STAGES",
    "TCGEN05_DEFAULT_WARPS",
    "TCGEN05_EPILOGUE_WARPS",
    "TCGEN05_SPLIT_WARPS",
    "TCGEN05_WARP_CHOICES",
    "TMA_KIND",
    "SlotGeometry",
    "Tcgen05Facts",
    "Tcgen05Plan",
    "Tcgen05SmemItem",
    "Tcgen05Tile",
    "TmaSpec",
    "codegen_mma_dag_tcgen05",
    "derived_frag_axes",
    "operand_k_major",
    "plan_tcgen05",
    "resident_slots",
    "tcgen05_atom_bytes",
    "tcgen05_config_reason",
    "tcgen05_facts",
    "tcgen05_half_cols",
    "tcgen05_live_cols",
    "tcgen05_repair",
    "tcgen05_seed_configs",
    "tcgen05_slot_columns",
    "tcgen05_smem_bytes",
    "tcgen05_split_seed",
    "tcgen05_stage_bytes",
    "tcgen05_thread_cols",
    "tcgen05_tmem_cols",
    "tcgen05_warps_reason",
]
