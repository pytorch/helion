from __future__ import annotations

import contextlib
import dataclasses
import enum
import functools
import hashlib
import itertools
import json
import logging
import math
import operator
from typing import TYPE_CHECKING
from typing import Any
from typing import Callable
from typing import Generic
from typing import Iterator
from typing import NamedTuple
from typing import TypeVar
from typing import cast
from typing import overload
import warnings

import torch
from torch._inductor.runtime.runtime_utils import next_power_of_2
import torch.distributed as dist

from .._compat import GCN5_APUS
from .._compat import _regs_per_block
from .._compat import amd_base_arch
from .._compat import amd_tunable_arch
from .._compat import amd_tunable_scope
from .._compat import config_device_capability
from .._compat import device_num_sm
from .._compat import get_triton_version
from .._compat import is_amd_cdna_device
from .._compat import num_compute_units
from .._compat import supports_amd_cdna_tunables
from .._compat import supports_maxnreg
from .._compat import supports_tensor_descriptor
from .._compat import warps_to_threads
from .._compiler.backend_registry import all_search_surfaces
from .._compiler.backend_registry import registry_generation
from .._compiler.cute.autotune.config_keys import CUTE_TOPK_CHOICES
from .._compiler.cute.flash_facts import FlashEnv
from .._compiler.cute.flash_facts import FlashSurfaceFacts
from .._compiler.tile_dependency import inband_rules
from .._utils import indexing_uses_tensor_descriptor
from .._utils import prev_power_of_2
from .._utils import widest_halvable
from ..exc import BackendUnsupported
from ..exc import InvalidConfig
from ..runtime.config import _copy_config_structure
from ..runtime.structural_policy import SelectedConfig
from ..runtime.structural_policy import StructuralConfig
from ..runtime.triton.launcher import MAX_CLUSTER_SIZE
from ..runtime.triton.launcher import get_num_xcd
from .block_id_sequence import BlockIdSequence
from .block_id_sequence import _BlockIdItem
from .block_id_sequence import _PowerOfTwoBlockIdItem
from .compiler_coverage import CompilerCoverageGroup
from .compiler_coverage import coverage_policy
from .config_fragment import BaseIntegerFragment
from .config_fragment import BlockSizeFragment
from .config_fragment import BooleanFragment
from .config_fragment import ConfigSpecFragment
from .config_fragment import EnumFragment
from .config_fragment import IntegerFragment
from .config_fragment import ListOf
from .config_fragment import ListOfChoices
from .config_fragment import NumThreadsFragment
from .config_fragment import NumWarpsFragment
from .config_fragment import PermutationFragment
from .config_fragment import PowerOfTwoFragment
from .config_fragment import _fragment_domain_fields
from .config_fragment import assert_integer_power_of_two
from .search_surface import EMPTY_SEARCH_SURFACE
import helion

if TYPE_CHECKING:
    from collections.abc import Callable
    from collections.abc import Collection
    from collections.abc import Iterable
    from collections.abc import Mapping
    from collections.abc import Sequence
    from typing import SupportsIndex

    import sympy

    from .._compiler.backend import Backend
    from .._compiler.cute.autotune.heuristics.cute_fragment_common import (
        FragmentRootRequirement,
    )
    from .._compiler.cute.cute_flash import FlashAttentionConfig
    from .._compiler.cute.cute_flash_bwd_row_mma import FlashBwdRowFacts
    from .._compiler.cute.cute_mma_dag import CuteMmaDagFacts
    from .._compiler.cute.cute_register_subblocks import RegisterSubblockFacts
    from .._compiler.cute.selection.radix_selection import RadixSelectionGraph
    from .._compiler.cute.split_k_cluster import ClusterKFacts
    from .._compiler.cute.tcgen05_config import CuteTcgen05Config
    from .._compiler.loop_nesting import TileLoopPath
    from ..runtime.config import IndexingLiteral
    from ..runtime.config import PidTypeLiteral
    from .config_generation import ConfigGeneration
    from .search_surface import BackendSearchSurface

log = logging.getLogger(__name__)


def _override_entries(
    overrides: Mapping[str, object] | StructuralConfig | None,
) -> Mapping[str, object] | None:
    """``autotune_config_overrides`` as the options they name. A late policy
    envelope, which a search rejects, still names them."""
    if isinstance(overrides, StructuralConfig):
        return overrides.config.config
    return overrides


def _live_log_restriction(feature: str, reason: str, verbose: bool) -> None:
    """Log a search-space restriction live (at INFO), best-effort.

    ``verbose`` is the owning :class:`ConfigSpec`'s
    ``log_restrictions_verbose`` flag (sourced from
    ``Settings.autotune_log_search_space_verbose``); when False this is a no-op
    so restrictions applied outside verbose autotuning stay quiet.

    Purely diagnostic: any failure here must never disrupt compilation or the
    autotuner loop.
    """
    try:
        if verbose and log.isEnabledFor(logging.INFO):
            log.info(
                "Autotuner feature restriction: %s (%s)",
                feature,
                reason,
            )
    except Exception:
        log.debug("Failed to log search-space restriction", exc_info=True)


def _record_restriction(
    store: list[tuple[str, str]],
    feature: str,
    reason: str | None,
    verbose: bool,
) -> None:
    """Record a search-space restriction and, when verbose, log it live.

    ``verbose`` is the owning :class:`ConfigSpec`'s
    ``log_restrictions_verbose`` flag.

    Purely diagnostic: any failure here must never disrupt compilation or the
    autotuner loop, so the whole body is best-effort.
    """
    if reason is None:
        return
    try:
        pair = (feature, reason)
        # De-duplicate: a shared ConfigSpec can see the same restriction applied
        # once per matmul op (enforce_dot_requirements runs per dot node), which
        # would otherwise emit duplicate summary lines. Preserve first-occurrence
        # order (the field's documented contract).
        if pair not in store:
            store.append(pair)
    except Exception:
        log.debug("Failed to record search-space restriction", exc_info=True)
    _live_log_restriction(feature, reason, verbose)


_TARGET_DEVICE_CAPABILITY_UNSET = object()


class TensorNumelConstraint(NamedTuple):
    """Tensor element count must stay within Triton's max numel limit."""

    check_fn: Callable[..., bool]
    block_indices: tuple[int, ...]
    expr_str: str


class MatmulFact(NamedTuple):
    """Shape facts recorded when matmul requirements are applied.

    ``static_m``, ``static_n``, and ``static_k`` initially contain proven
    compile-time extents. DeviceIR analysis may later fill missing values with
    representative runtime hints for whole-kernel matmul sizing.
    """

    lhs_ndim: int
    rhs_ndim: int
    m_block_id: int | None
    n_block_id: int | None
    k_block_id: int | None
    static_m: int | None
    static_n: int | None
    static_k: int | None
    lhs_dtype: torch.dtype
    rhs_dtype: torch.dtype


class DotAxisKind(enum.Enum):
    """How one M/N/K axis of a contraction maps onto the config surface.

    A GEMM has three ``TUNABLE_TILED`` axes, which is what the historical matmul gate
    assumed. A contraction written inside a chunked kernel very often has one axis the
    kernel fixes at its full extent: the author ``hl.specialize``\\d it, so the axis has
    either no block id at all or a block id that is not in ``valid_block_ids()``. That
    is not a smaller problem, only a smaller set of knobs — the seed must adjust a
    different axis or a scalar knob instead of declining.

    - ``TUNABLE_TILED`` — a real, tunable ``block_size`` entry the seed may set.
    - ``FIXED_FULL_EXTENT`` — statically known, not tunable: the tile extent along
      this axis is the extent itself and cannot be moved.
    - ``UNKNOWN`` — no static extent (dynamic / jagged); nothing can be sized.
    """

    TUNABLE_TILED = "tunable_tiled"
    FIXED_FULL_EXTENT = "fixed_full_extent"
    UNKNOWN = "unknown"


class DotAxes(NamedTuple):
    """The :class:`DotAxisKind` and the REAL per-program tile extent of one dot's
    M/N/K axes.

    ``*_extent`` is the extent the hardware sees along that axis for one program:
    the (not-yet-chosen) block size for a ``TUNABLE_TILED`` axis — recorded here as
    the axis's full static extent, an upper bound — and the fixed extent for a
    ``FIXED_FULL_EXTENT`` one. ``*_iters`` is how many times the axis is traversed
    per program (1 unless the axis is tiled and looped).
    """

    m_kind: DotAxisKind
    n_kind: DotAxisKind
    k_kind: DotAxisKind
    m_extent: int | None
    n_extent: int | None
    k_extent: int | None

    def kind(self, axis: str) -> DotAxisKind:
        return {"m": self.m_kind, "n": self.n_kind, "k": self.k_kind}[axis]

    def extent(self, axis: str) -> int | None:
        return {"m": self.m_extent, "n": self.n_extent, "k": self.k_extent}[axis]

    @property
    def tunable_axes(self) -> tuple[str, ...]:
        return tuple(
            a for a in ("m", "n", "k") if self.kind(a) is DotAxisKind.TUNABLE_TILED
        )

    @property
    def fixed_axes(self) -> tuple[str, ...]:
        return tuple(
            a for a in ("m", "n", "k") if self.kind(a) is DotAxisKind.FIXED_FULL_EXTENT
        )


class LiveTile(NamedTuple):
    """One simultaneously-live tensor tile at one graph step.

    Extends the bare ``dim_block_ids`` liveness view with the two things a resource
    estimate cannot be written without: how WIDE an element is, and WHO produced
    the tile. A dot's fp32 output is charged to tensor memory on tcgen05 and to the
    register file otherwise; a plain load is charged to the operand staging ring;
    neither substitutes for the other.

    - ``dim_block_ids`` — block id spanned per shape dim (``None`` for a static dim),
      the same representation as :class:`AccumulatorFact`.
    - ``static_dims`` — the extent at each ``None`` position, so a footprint can be
      computed without re-resolving shapes (``None`` where unresolvable).
    - ``itemsize`` — element width in bytes.
    - ``kind`` — ``"dot_out"`` | ``"load"`` | ``"carry"`` | ``"other"`` |
      ``"global"``. A global tensor handle is retained in the structural
      timeline but is not register-resident.
    - ``stageable`` — for a loop-body load, whether its index is proven to
      vary with the enclosing loop. ``None`` means uncertain and is charged
      conservatively as stageable.
    - ``promoted_lhs`` — this live value is the non-load LHS operand of a dot
      and may require Triton's power-of-two TMEM promotion scratch. This is
      independent of ``kind`` because a prior ``dot_out`` can also be an LHS.
    """

    dim_block_ids: tuple[int | None, ...]
    static_dims: tuple[int | None, ...]
    itemsize: int
    kind: str
    stageable: bool | None = None
    promoted_lhs: bool = False


class SymbolicLoopBound(NamedTuple):
    """A preserved SymPy loop extent and its candidate-dependent symbols.

    The expression remains the one produced by symbolic tracing. Symbol maps
    identify only leaves a concrete autotuner candidate can resolve; any other
    free symbol keeps evaluation explicitly unknown.
    """

    expression: sympy.Expr
    block_size_symbols: tuple[tuple[sympy.Symbol, int], ...] = ()
    tile_id_symbols: tuple[tuple[sympy.Symbol, int], ...] = ()


class LoopAxisFact(NamedTuple):
    """One tunable or fixed axis in an enclosing device loop.

    ``extent`` is the full axis length. ``bounded_by_block_id`` records an inner
    loop over exactly one outer tile (for example split-K's
    ``tile(outer.begin, outer.end)``); in that case the candidate outer block is
    the real extent, not the whole underlying axis. ``bounded_extent`` is set
    only when that outer extent is a literal; a symbolic fixed parent remains
    explicitly uncertain. ``symbolic_bound`` preserves a candidate-dependent
    loop bound instead of matching one source expression. Block-size leaves are
    replaced with the candidate values and tile IDs with the lower-median valid
    tile before evaluating it. The per-program block is deliberately not
    recorded here: it is a candidate property and must be resolved from the
    emitted ``block_sizes`` before the trip count is used.
    """

    block_id: int
    extent: int | None
    bounded_by_block_id: int | None = None
    bounded_extent: int | None = None
    symbolic_bound: SymbolicLoopBound | None = None


class PipelinedRegion(NamedTuple):
    """Memory operations belonging to one sequential device-loop body.

    Separate regions are siblings unless their loop descriptors explicitly contain
    the same ancestor axes.  Loads are conservatively considered stageable for now;
    the tuple representation keeps that uncertainty local to this fact boundary
    while allowing useful depth to be capped by the candidate-real loop length.
    """

    loop_axes: tuple[LoopAxisFact, ...]
    tiles: tuple[LiveTile, ...]


class ResidentRegion(NamedTuple):
    """Memory operations belonging to one non-loop graph."""

    tiles: tuple[LiveTile, ...]


class RootGridFact(NamedTuple):
    """One top-level device grid before a candidate block size is selected."""

    root_graph_id: int
    block_ids: tuple[int, ...]


class KernelGridFact(NamedTuple):
    """Root-grid topology shared by every specialized kernel fact.

    ``roots`` preserves the independent top-level grids in source order.
    ``graph_to_root`` assigns nested device graphs to their owning root. Concrete
    program counts are intentionally absent: they depend on the candidate block
    sizes and must be recomputed while a heuristic edits its draft.
    """

    roots: tuple[RootGridFact, ...]
    graph_to_root: tuple[tuple[int, int], ...]

    @property
    def grid_groups(self) -> tuple[tuple[int, ...], ...]:
        return tuple(root.block_ids for root in self.roots)

    def root_id_for_graph(self, graph_id: int) -> int | None:
        for candidate, root_id in self.graph_to_root:
            if candidate == graph_id:
                return root_id
        return None

    def group_for_graph(self, graph_id: int) -> tuple[int, ...]:
        root_id = self.root_id_for_graph(graph_id)
        for root in self.roots:
            if root.root_graph_id == root_id:
                return root.block_ids
        return ()

    def groups_for_graphs(
        self, graph_ids: tuple[int, ...]
    ) -> tuple[tuple[int, ...], ...]:
        groups: list[tuple[int, ...]] = []
        for graph_id in graph_ids:
            group = self.group_for_graph(graph_id)
            if group and group not in groups:
                groups.append(group)
        return tuple(groups)


class DotSite(NamedTuple):
    """Where one contraction sits in the kernel, and how much work it does.

    Attribution of a :class:`MatmulFact` (recorded at trace time, in source order) to
    a graph node is a COMPUTED pairing validated by a post-condition, never an
    assumed one: :attr:`KernelMatmulFact.attribution_complete` is False when the
    pairing could not be proven, and a consumer that needs per-dot placement must
    check it rather than trusting these fields.

    - ``graph_id`` — the device graph the dot's node lives in.
      :class:`KernelGridFact` maps that graph to its root grid; the topology is
      intentionally not copied into each site.
    - ``updates_carry`` — the dot writes into a value carried by an enclosing loop
      (``acc=`` into a loop-carried accumulator). Such a dot's accumulator is
      resident for the whole loop, which is why it gets ranking priority.
    - ``loop_axes`` — the enclosing loop axes before a candidate block size is
      selected. This is the canonical execution-count representation; consumers
      resolve it against the candidate they are evaluating.
    - ``exact_loop_trips`` — an exact dynamic execution count proven independently
      of the loop-bound expression. This is used for work estimation only; it does
      not claim that the same loop is a useful software-pipeline opportunity.
    - ``max_loop_trips`` — an optional conservative upper bound used only by
      safety-oriented consumers such as pipeline-depth capping. It must not be used
      as candidate work.
    - ``rank_reduction_scaled_accumulator_batch_block_id`` — the leading batch
      block id of a rank-3 ``baddbmm`` whose ``acc=`` input is the loop-carried
      accumulator rescaled by a row reduction derived from an earlier dot.
    """

    graph_id: int
    updates_carry: bool
    loop_axes: tuple[LoopAxisFact, ...] = ()
    exact_loop_trips: int | None = None
    max_loop_trips: int | None = None
    rank_reduction_scaled_accumulator_batch_block_id: int | None = None


class ResolvedMatmulFact(NamedTuple):
    """One :class:`MatmulFact` interpreted in its graph and config context.

    ``MatmulFact`` remains the trace-local description of the dot. This fact binds
    it to the axis roles and execution site that consumers previously recovered
    through parallel kernel-wide arrays.
    """

    fact: MatmulFact
    axes: DotAxes
    site: DotSite


class KernelMatmulFact(NamedTuple):
    """Every resolved matmul plus the shared facts needed to configure the kernel.

    Built for any kernel with at least one contraction, so the single-matmul and
    multi-matmul front ends read the same description of the workload and only their
    POLICY differs. Kernel-name- and role-free by construction: every field is a
    measured property of the contraction structure. Generic root-grid topology lives
    in :class:`KernelGridFact` and is not duplicated here.

    - ``matmuls`` — the contextual facts, one per dot.
    - ``knob_users`` — for each tunable block id, the ``(dot_index, axis)`` pairs
      whose axis maps onto it, i.e. which dots COMPETE for that knob.
    - ``sequential_loop_trips`` — product of the trip counts of the kernel's
      sequential (non-grid) loops. For a chunked recurrence this is the number of
      chunks, so ``sequential_loop_trips * fixed_k`` recovers the logical contraction
      length even though each dot only sees one chunk.
    - ``live_dot_outputs`` — the live set at the step holding the most simultaneously
      live dot-output tiles, including ancestor loop graphs. Those of one graph are in
      its order, in which a tensor-memory estimate places them (``tmem_columns``).
    - ``live_promoted_lhs`` — the peak transformed-LHS set after adding ancestor
      loop graphs. Direct loads are excluded; values retain their original
      ``kind`` so a dot output reused as another dot's LHS is counted in both roles.
    - ``live_tile_steps`` — the live tile set at EVERY step of the kernel's graphs, deduped,
      each in the order of its graph. A register estimate resolves each step under the
      candidate block sizes and selects the peak by bytes, and a tensor-memory estimate
      places the dot outputs of a step in this order.
    - ``pipelined_regions`` — the loads/stores and enclosing loop axes of each LOOP
      BODY. The axes let a candidate cap useful pipeline depth by the iterations it
      actually executes. The SMEM operand ring is charged over every conservatively
      stageable load, not only the dot's own A and B: a sum within a region times its
      useful stage count, and a max across regions (separate loops run one after the
      other).
    - ``resident_regions`` — the loads/stores of the NON-loop graphs. These are charged
      ONCE, with no stage multiplier: a load outside a loop is not multi-buffered, and
      charging it per stage over-states shared memory badly enough to shrink a tile to the
      dot minimum for a phantom overflow.
    - ``attribution_complete`` — post-condition flag described above.
    """

    matmuls: tuple[ResolvedMatmulFact, ...]
    knob_users: tuple[tuple[int, tuple[tuple[int, str], ...]], ...]
    sequential_loop_trips: int
    live_dot_outputs: tuple[LiveTile, ...]
    live_promoted_lhs: tuple[LiveTile, ...]
    live_tile_steps: tuple[tuple[LiveTile, ...], ...]
    pipelined_regions: tuple[PipelinedRegion, ...]
    resident_regions: tuple[ResidentRegion, ...]
    attribution_complete: bool

    def users_of(self, block_id: int) -> tuple[tuple[int, str], ...]:
        for bid, users in self.knob_users:
            if bid == block_id:
                return users
        return ()


class ReductionCategory(enum.Enum):
    """How a reduction axis maps onto the program grid — one category per reduction.

    - ``FULL_SLICE`` — the whole axis is reduced within one program (``x[m, :]``); not on the grid.
    - ``FULL_GRID`` — a full-extent axis on the grid, block == extent (fully resident per program).
    - ``GRID_TILE`` — a grid axis reduced over but NOT full-extent: the grid parallelizes the
      reduction across programs, so the whole-axis size is not a per-program extent.
    - ``USER_TILE`` — a tunable inner sequential ``hl.tile`` over the reduction axis.
    - ``FIXED_TILE`` — an inner sequential ``hl.tile`` whose explicit fixed block differs from
      the full iteration extent.
    - ``DECLINED`` — no static extent (e.g. jagged / data-dependent); recorded but never sized.
    """

    FULL_SLICE = "full_slice"
    FULL_GRID = "full_grid"
    GRID_TILE = "grid_tile"
    USER_TILE = "user_tile"
    FIXED_TILE = "fixed_tile"
    DECLINED = "declined"


# Categories for which the seed has a statically modelable per-program reduction width.
# FIXED_TILE is already fixed rather than chosen by the seed. GRID_TILE (grid-parallelized
# partial) stays a grid row and DECLINED (no static extent) falls back to the default.
SIZED_REDUCTION_CATEGORIES = frozenset(
    {
        ReductionCategory.FULL_SLICE,
        ReductionCategory.FULL_GRID,
        ReductionCategory.USER_TILE,
        ReductionCategory.FIXED_TILE,
    }
)
# Categories that occupy the full reduction extent within one program.
FULL_EXTENT_CATEGORIES = frozenset(
    {ReductionCategory.FULL_SLICE, ReductionCategory.FULL_GRID}
)


class ReductionDescriptor(NamedTuple):
    """One reduction OCCURRENCE: a (``graph_id``, ``block_id``) reduction on the ORIGINAL
    (pre-roll) device graphs. Stage 1 emits a list of these; the allocator consumes them.

    A reduction axis may occur in more than one original graph (e.g. a kernel that reduces the
    same axis in two separate passes) — each occurrence is its own descriptor, so sequential
    passes over one axis are NOT collapsed.

    ``graph_id`` is read off the ORIGINAL graphs only (rolled ``ReductionLoopGraphInfo``
    subgraphs excluded), so it is invariant to the autotuner flipping a
    ``reduction_loops`` knob.

    Fields:
    - ``category``: the :class:`ReductionCategory`.
    - ``block_id`` / ``graph_id``: the reduction axis and original graph.
    - ``size_hint`` / ``input_load_itemsize``: logical extent and the HBM-load element width
      feeding it.
    - ``fixed_tile_size_hint``: fixed per-iteration width for ``FIXED_TILE``; ``None`` otherwise.
    - ``row_reread`` / ``reread_eviction_index``: per-reduction memory-op signals.
    """

    category: ReductionCategory
    block_id: int
    graph_id: int
    size_hint: int
    input_load_itemsize: int = 0
    row_reread: bool = False
    reread_eviction_index: int | None = None
    fixed_tile_size_hint: int | None = None


class ReductionOperand(NamedTuple):
    """One reduction node of an original graph: what it reads and what it leaves.

    ``block_id`` and ``graph_id`` match a :class:`ReductionDescriptor`. Under a
    candidate, ``input_tile``'s elements over ``output_tile``'s are the elements
    each reduced segment covers, and ``output_tile``'s are the segments one
    program reduces (``output_tile`` is ``None`` for a reduction to a scalar).
    """

    graph_id: int
    block_id: int
    input_tile: LiveTile
    output_tile: LiveTile | None
    # Position among its graph's recorded reductions, which
    # ``ReductionKernelFact.load_vectors`` names to say what a load feeds.
    index: int


class ReductionKernelFact(NamedTuple):
    """The per-kernel reduction product: reduction descriptors, every tunable off-grid
    non-reduction loop, parallel grid axes, the complete live-tile timeline, axes whose
    contiguous memory access makes them coalescing-sensitive, and each reduction node's
    input and output tiles.

    Built by ``build_reduction_kernel_fact``. ``reductions`` holds every occurrence, GRID_TILE
    and DECLINED ones included, so it is empty only for a kernel without reductions; the
    reduction seed declines when no member is sized (``SIZED_REDUCTION_CATEGORIES``).
    """

    reductions: tuple[ReductionDescriptor, ...]
    non_reduction_loop_block_ids: tuple[int, ...] = ()
    grid_axis_block_ids: tuple[int, ...] = ()
    live_tile_steps: tuple[tuple[LiveTile, ...], ...] = ()
    coalescing_sensitive_block_ids: tuple[int, ...] = ()
    reduction_operands: tuple[ReductionOperand, ...] = ()
    # A value or a global memory access has no known per-program size under a
    # candidate (``GraphAnalysis.has_unsized_value_or_access``).
    has_unsized_value_or_access: bool = False
    # Each load of the original graphs: its graph, its value tile, the elements
    # one thread reads in one 16-byte access along its last dimension (1 when
    # that cannot be shown), and the ``ReductionOperand.index`` of each
    # reduction its value feeds.
    load_vectors: tuple[tuple[int, LiveTile, int, frozenset[int]], ...] = ()
    # Whether a seed may change the chunk of a rollable axis that no sized
    # reduction reads (``DeviceIRAnalysis.kernel_resizes_copied_axes``).
    resizes_copied_axes: bool = False


class MatmulWithReductionEpilogueFact(NamedTuple):
    """A fused matmul + reduction-over-output-axis epilogue, recorded when a ``MatmulFact`` and
    a register-resident epilogue reduction co-occur in one kernel (e.g.
    ``matmul_rms_norm``: ``acc = x @ y`` then a reduction over N on the carried ``[M_BLOCK,
    N]`` accumulator, then write-back). A COMPOSED fact: it holds the matmul fact plus the few
    derived fields the seed keys on. ``TritonMatmulReductionEpilogueHeuristic`` branches on it.

    - ``matmul``: the composed matmul sub-fact.
    - ``n_extent``: the specialized output width N (= the epilogue reduction's ``size_hint``); N
      is ``hl.specialize``'d (never tiled), so both the ``[M_BLOCK, N]`` accumulator and the
      ``[K_BLOCK, N]`` operand tile scale with N — the resident-footprint signal the
      footprint-aware tile chooser keys on.
    - ``m_block_id`` / ``k_block_id``: the grid M tile and the K tile the seed sizes
      (there is no ``n_block_id`` — N is specialized, not a block_size).
    """

    matmul: MatmulFact
    n_extent: int
    m_block_id: int | None
    k_block_id: int | None


class MemoryOpFact(NamedTuple):
    """Metadata linking one ``Config.indexing`` slot to its graph memory op, one entry per
    lowering of a load/store in the order code generation lowers them (a ``while`` condition's
    load gets two on a backend that slots each lowering): ``indexing_index`` is the slot for the
    configs that roll no reduction and emit both sides of every branch (a load of a
    ``tile.index`` value or of a stack tensor, which takes none, has one after the others).
    Use ``DeviceIR.config_memory_op_facts`` for the actual indexing and eviction slots of a
    config that rolls reductions or folds branches.
    Lets heuristics reason about *which* load/store a slot is, not a bare positional index.

    The reduction-fact builders consume the enrichment fields below (all reduction-AGNOSTIC — no
    notion of which axis is "the" reduction; the builders index them by the reduction's ``block_id``).
    """

    indexing_index: int  # slot in Config.indexing
    kind: str  # "load" | "store"
    eviction_index: int | None  # slot in Config.load_eviction_policies, else None
    tensor_name: str | None  # host buffer name being accessed, e.g. "x", "weight"
    dtype: torch.dtype | None  # element dtype of the accessed tensor
    ndim: int  # rank of the accessed tensor
    num_reuses: int  # downstream FX consumers of the load (0 for stores)
    matmul_operand: str | None  # matmul/dot operand: "lhs" | "rhs" | None
    # --- reduction-fact enrichment (reduction-agnostic; () / False / None for stores) ---
    # device_ir.graphs index this op lives in (scopes per-graph counts).
    graph_id: int = -1
    # per-axis count of reductions this load FEEDS: ((reduction_axis_block_id, count), ...).
    reductions_fed: tuple[tuple[int, int], ...] = ()
    # stores the load's value reaches WITHOUT passing through a reduction, each keyed by the
    # store's full subscript-axis tuple (store[tile_m, tile_n] -> (id_m, id_n)); the forward
    # walk cuts at both reductions and stores. Empty == value never bypasses a reduction.
    stores_fed: tuple[tuple[int | None, ...], ...] = ()
    # The per-dim tuples below have one entry for each subscript that indexes a dim of the
    # accessed tensor, in the tensor's dim order, but for the bare integers (``x[3, tile]`` has
    # one entry, for dim 1). A ``None`` in the subscript adds a dim to the op's value and indexes
    # none of the tensor: it has no entry, and the subscripts behind it keep their dims
    # (``bias[None, tile]`` has one entry, ``tile`` on dim 0; ``new_axes`` counts the ``None``s).
    # block-id per non-bare-int subscript, from the accessed tensor's SHAPE dims (``None`` where
    # unresolvable). Shape-resolved fallback for the gates below (the plain-slice case,
    # e.g. ``out[tile_m, :]``).
    indexed_block_ids: tuple[int | None, ...] = ()
    # inner-dim extent for a rank>=2 op (a reduction-width signal; gates use subscript_block_ids).
    inner_extent: int | None = None
    # AXIS the op's INDEX subscripts address (block-id per non-bare-int position, from the tile/offset
    # subscript so it is reduction-AGNOSTIC; ``None`` for a plain slice). The faithful axis key for
    # the full_width_output / input_load_itemsize gates.
    subscript_block_ids: tuple[int | None, ...] = ()
    # Element stride of the accessed tensor along each subscript position, aligned 1:1 with
    # ``subscript_block_ids`` (from ``.stride()``). A stride-1 position is the contiguous (coalescing)
    # axis — the last subscript for a row-major tensor, a different one for a transposed/strided view.
    subscript_strides: tuple[int, ...] = ()
    # GATHER stride per subscript position: the multiplier on the tile index in the op's
    # ADDRESS expression (``x[tile]`` → 1, ``x[2*tile.index]`` → 2). Independent of
    # ``subscript_strides``, the accessed tensor's LAYOUT stride -- two ops can index the
    # same row-major tensor while one reads it stride-2 and the other stride-1. A stride-k
    # gather wastes ``1 - 1/k`` of every 32B sector, so this is the coalescing signal;
    # 1 means coalesced or unknown. See ``indexing_strategy.subscript_index_scale``.
    subscript_index_scales: tuple[int, ...] = ()
    # Size-hinted extent at each subscript position. With ``subscript_affine_block_ids``
    # this gives the tile ONE op materializes: the product of extents at non-tiled
    # positions (a tiled position contributes its block size). Distinct from
    # ``accessed_numel``, a per-TENSOR count that also grows for an oversized tensor.
    subscript_extents: tuple[int, ...] = ()
    # Block-ids resolved THROUGH an affine (scaled/offset) subscript.
    # ``subscript_block_ids`` reads ``meta["tile_with_offset"]``, which the lowering sets
    # for ``tile_index + const`` but not ``tile_index * const``, so a scaled subscript
    # loses its axis there. Separate field so existing consumers are unaffected.
    subscript_affine_block_ids: tuple[int | None, ...] = ()
    # DISTINCT HBM elements the op's accessed tensor touches: product of its size-hinted shape dims
    # over NON-broadcast dims (``stride != 0``); a stride-0 dim contributes factor 1 (``0`` if no
    # resolvable fake tensor). A FULL-EXTENT op has ``accessed_numel`` == the problem numel; a
    # BROADCAST operand has a STRICTLY SMALLER count — whether it is a small tensor (``bias[N]``,
    # ``[M,1]``, ``[1,N]``) OR a full-SIZE ``.expand()``/``broadcast_tensors`` view with a stride-0
    # dim. The faithful signal for per-element HBM traffic at ANY rank/stride, unlike a bare ``ndim``
    # check (a full-rank ``[M,1]`` broadcast passes ndim) or a shape-only product (a stride-0 expand
    # passes shape).
    accessed_numel: int = 0
    # For an op indexed through an INDEX TENSOR that no tile axis resolves (a gather or
    # scatter: the ``ids[tile]`` in ``table[ids[tile], tile_d]``): the elements it addresses
    # for one element of the tunable tiles, i.e. the numel of the region ``tensor[index]`` with
    # every tunable block size (``ConfigSpec.block_sizes``) set to one and every other block
    # at its loop's extent. 1 for an embedding lookup, the row width for
    # ``table[ids[tile], :]``, k for k ids per token. Such an op is addressed once per index
    # element, however long the gathered axis is, so its footprint is this, not
    # ``subscript_extents`` or ``accessed_numel``. A scalar subscript selects one element, a
    # grid index included.
    # ``None`` for any other op, and for a region without such a numel: one that is not linear
    # in a tunable block size (a size of ``tile // 2``, or two index tensors over one tile), or
    # one that depends on a registered tunable.
    gather_numel: int | None = None
    # For an op with a subscript computed from a load (``ids[tile]`` or anything derived from
    # it), whose address therefore waits on that load: whether it takes rows of what the
    # loaded index picks, i.e. its other subscripts span more than one element and no loaded
    # index addresses a stride-1 dim of the tensor. True for ``table[ids[tile], tile_d]``
    # however the rest of the row is written (a tile, a slice, ``hl.arange``), False for
    # ``x[tile_m, cols[tile_n]]``, which scatters the elements themselves, and for one
    # element per index element (``scales[ids[tile]]``, ``t[ids[tile], 3]``). None for an op
    # without such a subscript (``hl.arange`` alone is computed, not loaded, and so is
    # ``tile.index``, subscripted or not). Independent of ``gather_numel``.
    row_gather: bool | None = None
    # For such an op: the blocks its loaded indices run along, one entry per dim of such an
    # index that is not of size one, None for a dim without a block. ``(block of tile,)`` for
    # the ``ids[tile]`` of an embedding lookup: one fetch per element of the tile.
    loaded_index_block_ids: tuple[int | None, ...] = ()
    # The ``None``s in the op's subscript: dims of the op's value that are no dim of the accessed
    # tensor (``out[None, tile_m, tile_n]`` -> 1). The per-dim tuples have no entry for them.
    new_axes: int = 0
    # Per entry of the per-dim tuples: whether the subscript is a scalar index, which selects one
    # element and adds no dim to the op's value: a 0-d index tensor, or a SymInt other than a
    # tile's own size (``tile.begin``, ``tile.id``, a grid index, a kernel argument).
    # ``subscript_block_ids`` names the block such a scalar comes from, as it does for the block's
    # tile: a reader that needs the tile itself on a dim (its lanes) checks this. The transposed
    # and batched layout readers (``transposed_stores._tile_dims``, ``_batched_blocks``) do; the
    # other readers of the lanes of a dim read the block as before: the seed heuristics, and
    # two rules of config normalization (``packet_store_policy.store_policy_reaches_a_packet``,
    # ``search_surface.loads_take_packets`` through ``_reads_along``).
    subscript_is_scalar: tuple[bool, ...] = ()
    # Per subscript position: the length a step-1 slice (``:``, ``a:b``) reads
    # along its dim, else 0 (a tile, an index tensor, a scalar, a stepped
    # slice). Aligned with ``subscript_block_ids``.
    subscript_slice_runs: tuple[int, ...] = ()
    # The blocks that the op relies on beyond their lanes: what it reaches or
    # stores depends on the block size, and nothing checks that it is the
    # statement on whole tensors at any one.
    # - A block whose lanes the subscript pairs with other lanes block by
    #   block. One that two entries carry, as a tile or as a dim of an index
    #   tensor (``dst[tile, tile, :]``, ``dst[c, c, :]`` with ``c =
    #   cols[tile]``, ``out[tile, i + i, :]`` with ``i = tile.index``), is
    #   reached against itself (KNOWN_GAPS.md,
    #   one-tiles-index-tensor-at-two-dims-indexes-by-block). So are the
    #   blocks of an index tensor beside another index tensor, 0-d ones
    #   included (KNOWN_GAPS.md, tile-index-and-range-pair-by-block and
    #   index-tensor-of-several-dims-apart-from-another-index-tensor).
    # - A block that the subscript's region and an operand that nothing
    #   compares with it, the value of a store or the mask of a load or
    #   store, do not have at the same dim: ``out[1, :] = y[tile]`` stores a
    #   block over a whole row, and ``out[tile, :] = x[:, :]`` whole rows
    #   through a block (KNOWN_GAPS.md,
    #   store-value-of-a-tiles-block-over-a-whole-dim). An operand's dim of
    #   one element broadcasts, and is no such dim.
    relied_block_ids: tuple[int, ...] = ()
    # For a region sized by registered tunables, the initial width for
    # warp selection. Other widths must still fit the register budget.
    default_gather_numel: int | None = None


class AccumulatorFact(NamedTuple):
    """One loop-carried tensor accumulator in a reduction loop, recorded at compile time.
    Reduction-AGNOSTIC (like ``MemoryOpFact``): ``dim_block_ids`` is the per-dim block-id
    provenance (``None`` for a static dim), and ``itemsize`` is the element size.
    """

    dim_block_ids: tuple[int | None, ...]
    itemsize: int


# A dsmem transport's limits (``cross_loop_dsmem``): the cluster shared memory
# every CTA declares opens with a header (the flag, 8 bytes, then one barrier
# an entry), and every entry's slab together takes at most ``MAX_CLUSTER_SLAB``
# bytes after it, leaving the rest of what a CTA may take (227 KB on sm_100) to
# the kernel's dynamic shared memory (past 48 KB a static array needs a ptxas
# of CUDA 13, which Triton uses for sm_100 and up); clusters of at most
# ``MAX_CLUSTER_SIZE`` (the launcher's portable limit), one size for every
# entry but local ones (one CTA's: size 1) and replicated ones (the launch's).
CLUSTER_SMEM_HEADER = 128
MAX_DSMEM_ENTRIES = (CLUSTER_SMEM_HEADER - 8) // 8


def cluster_barrier_offset(entry: int) -> int:
    """The byte offset of the ``entry``-th entry's barrier in the header,
    after the launch flag's 8 bytes (``cluster_entry`` arms them)."""
    return 8 + 8 * entry


MAX_CLUSTER_SLAB = 96 * 1024


class DsmemLayout:
    """A CTA's cluster shared memory for the ``cross_loop_dsmem`` entries
    taken so far, in candidate order: the header, then each entry's slab,
    16-byte aligned.  Normalize and codegen pack entries with it alike."""

    def __init__(self) -> None:
        self.size: int | None = None
        self.entries = 0
        self.offset = CLUSTER_SMEM_HEADER

    def refusal(self, cluster: int, nbytes: int) -> str | None:
        """The limit one more entry (``nbytes`` of slab in clusters of
        ``cluster``) breaks, or None."""
        end = self._buffer() + nbytes - CLUSTER_SMEM_HEADER
        if not 1 <= cluster <= MAX_CLUSTER_SIZE:
            return f"clusters of {cluster} (1 to {MAX_CLUSTER_SIZE})"
        if self.entries >= MAX_DSMEM_ENTRIES:
            return f"more than {MAX_DSMEM_ENTRIES} entries"
        if cluster > 1 and cluster != (self.size or cluster):
            return f"clusters of {cluster}, unlike an earlier entry's"
        if end > MAX_CLUSTER_SLAB:
            return f"slabs of {end} bytes (at most {MAX_CLUSTER_SLAB})"
        return None

    def take(self, cluster: int, nbytes: int) -> tuple[int, int]:
        """Take one more entry: the offsets of its slab and its barrier."""
        buffer, barrier = self._buffer(), cluster_barrier_offset(self.entries)
        self.size, self.entries, self.offset = (
            cluster if cluster > 1 else self.size,
            self.entries + 1,
            buffer + nbytes,
        )
        return buffer, barrier

    def _buffer(self) -> int:
        return (self.offset + 15) // 16 * 16


def dsmem_replicated(size: int, tasks: Sequence[int | None]) -> bool:
    """Whether a load of the whole allocation has a replicated slab
    (``cross_loop_dsmem``; clusters of 1 in ``DsmemLayout``), its consumer
    root's axes running ``tasks`` each (None: unknown): more than one axis of
    several tasks, or one of other than ``size`` (else a per-rank consumer's
    split axis, or one consumer task a key)."""
    several = [count for count in tasks if count != 1]
    return len(several) > 1 or (len(several) == 1 and several[0] != size)


class TransportEntry(NamedTuple):
    """One ``cross_loop_transport`` entry: a symmetric allocation whose
    cross-rank dependencies may travel as tagged words (its mailbox, or the
    mirror of its pushed tiles where the in-band rules fail: ``mirror``), as
    Lamport words (a Lamport candidate's mailbox: ``lamport``) or under keyed
    peer counters.  A mailbox's facts for the rules entries break together:
    the ranks its loads poll each launch (R4), whether every rank polls it in
    full each launch (the mirrors' parity credit, T5), and whether it is an
    inband scatter (its skipped tasks need static or claimed roots)."""

    allocation_id: int
    name: str
    mirror: bool = False
    lamport: bool = False
    polled_ranks: frozenset[int] = frozenset()
    credit: bool = False
    scatter: bool = False

    @property
    def choices(self) -> tuple[str, ...]:
        """Its values, its rule's pick first (Lamport words by request only)."""
        return TRANSPORTS if self.lamport else ("tagged", "counter")


class DsmemSlabFacts(NamedTuple):
    """A dsmem candidate's slab under a config (``cross_loop_dsmem``): the
    factors of its elements (the ranges its load reads), of each store's tile
    (the ranges it writes; a producer task's tile is their sum) and, for a
    load of the whole allocation, its consumer root's axes (an extent and a
    block size each), each factor an integer, a tunable expression
    (``ConfigValueExpression``) or ``("block", i)``, the config's
    ``block_sizes[i]``.  Its 32-bit elements make ``4 * numel`` bytes, in
    clusters of ``numel // tile``, or of 1 when the axes' task counts make the
    slab replicated (``dsmem_replicated``).  ``refusal`` is the rule a
    candidate breaks under every config, which is never carried."""

    numel: tuple[object, ...]
    tiles: tuple[tuple[object, ...], ...]
    axes: tuple[tuple[object, object], ...] | None = None
    refusal: str | None = None
    # The candidate's load, which a refusal names.
    name: str | None = None

    def evaluate(self, config: dict[str, object]) -> tuple[int, int] | None:
        """``(cluster size, slab bytes)`` under ``config``, or None when a
        factor has no integer value there."""
        block_sizes = config.get("block_sizes")

        def product(factors: tuple[object, ...]) -> int | None:
            total = 1
            for factor in factors:
                if isinstance(factor, tuple):
                    index = factor[1]
                    value = (
                        block_sizes[index]
                        if isinstance(block_sizes, list) and index < len(block_sizes)
                        else None
                    )
                elif isinstance(factor, int):
                    value = factor
                else:
                    try:
                        value = factor.evaluate(config)  # pyrefly: ignore [missing-attribute]
                    except (KeyError, TypeError):
                        return None
                if not isinstance(value, int) or value < 1:
                    return None
                total *= value
            return total

        def tasks(extent: object, block: object) -> int | None:
            count, size = product((extent,)), product((block,))
            return None if count is None or size is None else -(-count // size)

        numel, tiles = product(self.numel), [product(tile) for tile in self.tiles]
        if numel is None or None in tiles:
            return None
        tile = sum(t for t in tiles if t is not None)
        if numel % tile:
            return None
        size = numel // tile
        if self.axes is not None and dsmem_replicated(
            size, list(itertools.starmap(tasks, self.axes))
        ):
            size = 1
        return size, 4 * numel


class PointwiseElementwiseFact(NamedTuple):
    """Workload facts for a PURE elementwise/pointwise kernel — DEFINED by the absence of any
    reduction/matmul/accumulator fact (the disjointness rule): if one of those fired, the kernel
    belongs to that family and this fact is never built. Bandwidth-bound; the compiler defaults it to
    ``block_size=32`` (which starves HBM), so the seed sizes a saturating tile from these fields
    (derived from the walker ``MemoryOpFact`` list + block-size specs, plus one graph walk).

    - ``total_numel``: product of the tiled block dims' ``size_hint``s (the problem element count,
      M*N); the occupancy / grid-saturation input.
    - ``slab_numel``: the untiled inner slab, in ELEMENTS, that full-extent ops drag per tiled element
      = ``sum(accessed_numel // total_numel)`` over those ops (flat kernel: 1 per op; rope:
      heads*head_dim). A BROADCAST operand (``bias[N]``, ``[M,1]``, stride-0) has
      ``accessed_numel < total_numel`` → amortized → excluded; an OVERSIZED operand still touches the
      full problem → counted (hence ``>=``). A GATHERED op (one indexed through an index tensor,
      ``table[ids[tile], tile_d]``; see ``MemoryOpFact.gather_numel``) is the exception
      to the tensor-size ratio: it reads one row per index element however many rows the table
      has, so it adds ``MemoryOpFact.gather_numel`` (1 for an embedding lookup; the row width
      for ``table[ids[tile], :]``), not ``vocab / tokens``.
    - ``storage_itemsize`` / ``compute_itemsize``: the STORAGE (HBM) and widest COMPUTE (fp32) byte
      widths that scale slab_numel into the two budgets — ``slab_numel * storage`` = bandwidth traffic,
      ``slab_numel * compute`` = register cap (compute reads the promoted dtype; a memory op knows only
      storage). NOTE: the register cap is a COARSE proxy (blind to compute temporaries), but benign —
      pointwise is memory-bound; its only jobs are relaxing the floor for a heavy slab and capping the
      transpose-conflict tile. (Mixed-dtype storage uses the max width — a minor seed approximation.)
    - ``contig_block_ids``: TILED block-ids that are the stride-1 axis of some full-extent op (from
      ``subscript_strides``, no graph walk). Row-major → the last dim (seed unchanged); transposed →
      a different dim; two+ entries = a load-vs-store CONFLICT → the seed emits a BALANCED tile.
    - ``sfu_ops``: count of transcendental (SFU) ops. SFU ops are latency-bound on a distinct unit, so
      a transcendental-heavy tile wants more warps while an all-FMA tile of the same op count does not
      — so SFU count (not total op count) drives the num_warps ramp.
    - ``gather_stride``: the widest GATHER stride any full-extent op applies to a tiled axis in
      its ADDRESS expression (``x[tile]`` → 1, ``x[2*tile.index]`` → 2). A stride-k gather
      touches k 32B sectors per useful sector, so the same useful bytes cost ~k× the requests —
      the coalescing input to the byte budget and the num_warps ramp. NOT the layout stride,
      which cannot distinguish two ops indexing one row-major tensor at different strides.
      1 means coalesced, or an address form the walk does not recognize.
    - ``max_op_slab_numel``: the LARGEST single op's untiled fan-out, vs ``slab_numel``'s SUM
      of the same quantity. Bytes ADD across ops (so the sum sizes the byte/register budgets)
      but LANES do not (separate vector instructions over the same threads), so the max is what
      bounds a num_warps starvation cap: the product of the op's extents at untiled positions,
      or for a gathered op its ``gather_numel``.
    - ``untiled_contig_run``: the shortest run, in elements, that the full-extent ops moving a
      slab read along their stride-1 dim through a step-1 slice (``out[tile, :] =
      table[ids[tile], :]``; ``MemoryOpFact.subscript_slice_runs``); 0 when one of them
      addresses that dim any other way (a tile, an index tensor, a scalar, a stepped slice).
      Ops of a rolled alternative graph are left out: they copy the ones outside it.
    - ``relied_block_ids``: the blocks that the kernel's code may rely on beyond their lanes,
      so that it can be what its source says at one block size and not at another. One
      whose tile gives the kernel a scalar that places or counts a program's block
      (``tile.begin``, ``tile.end``, ``tile.id``, ``tile.count``): ``out[tile.id, :] =
      y[tile]`` stores each block to a row, which is right where the block is the row. And
      the ones that a load or store relies on (``MemoryOpFact.relied_block_ids``).
    - ``row_gather``: the kernel has a LOAD behind a loaded index that takes rows
      (``MemoryOpFact.row_gather``), as an embedding lookup does, and every element gather
      beside it fetches along blocks the rows are picked along
      (``MemoryOpFact.loaded_index_block_ids``): one scale per row does not make the kernel an
      element gather, one weight per column does. The address of a row load waits on another
      load, and all warps of the program wait with it, so the warps a tile's lanes ask for
      beyond the default buy nothing; a grid too small to fill the device keeps its residency
      warps (see ``TritonPointwiseSeedHeuristic._warps_for_sm100``). Unlike the slab fields it
      also counts a table with fewer elements than the output.
    """

    total_numel: int
    slab_numel: int
    storage_itemsize: int
    compute_itemsize: int
    contig_block_ids: tuple[int, ...] = ()
    sfu_ops: int = 0
    gather_stride: int = 1
    max_op_slab_numel: int = 1
    row_gather: bool = False
    untiled_contig_run: int = 0
    relied_block_ids: tuple[int, ...] = ()


def shrink_block_sizes_for_numel_constraints(
    constraints: list[TensorNumelConstraint],
    block_sizes: list[int],
    min_sizes: Sequence[int | None],
) -> None:
    """Shrink *block_sizes* in-place so every *constraint* is satisfied.

    Halves the largest involved block size first for balanced tiles, never
    below its entry of *min_sizes* (``None``: a size that never shrinks).
    Fixed-point loop handles cross-constraint interactions.
    """
    prev = list(block_sizes)
    while True:
        for constraint in constraints:
            while not constraint.check_fn(
                *(block_sizes[i] for i in constraint.block_indices)
            ):
                best_idx = widest_halvable(
                    (i, block_sizes[i], min_sizes[i]) for i in constraint.block_indices
                )
                if best_idx is None:
                    log.warning(
                        "tensor numel constraint unsatisfiable at minimum "
                        "block sizes: %s",
                        constraint.expr_str,
                    )
                    break
                block_sizes[best_idx] //= 2
        if block_sizes == prev:
            break
        prev = list(block_sizes)


def fit_thread_count(threads: int, block_size: int) -> int:
    """The largest power of two at most ``threads`` that divides
    ``block_size`` (at least 1): a ``num_threads`` entry fitted to its block.
    ``NumThreadsSpec`` takes any whole number of warps, and halving one that
    is not a power of two (96) never divides a power-of-two block."""
    threads = prev_power_of_2(threads, block_size)
    while threads > 1 and block_size % threads != 0:
        threads //= 2
    return threads


DEFAULT_NUM_WARPS = 4
DEFAULT_NUM_STAGES = 1
# CUDA Tile takes ``num_warps`` as its ``num_worker_warps_per_cta`` hint,
# a power of two from 1 to 32.
TILEIR_MAX_NUM_WARPS = 32
# setmaxnreg's per-thread register range (``worker_registers``).
MIN_REGISTERS, MAX_REGISTERS = 24, 256
VALID_CROSS_LOOP_PIPELINES = ("barrier", "static", "dynamic")
# Upper bound (power of two) that a matmul tile dimension's block size may reach
# even when the dimension itself is smaller. Applied only to dimensions that
# feed an hl.dot (see enforce_dot_requirements), so the autotuner can mask-
# overshoot a small matmul dimension up to a hardware-friendly tile (e.g. an M
# tile matching the native MMA shape). We restrict this to matmuls because such
# kernels are memory/MMA-bound on the small dimension -- the masked-off rows/cols
# are effectively free and the larger, hardware-aligned tile runs faster -- while
# for elementwise/reduction kernels a larger-than-dimension tile is pure waste.
SMALL_DIM_BLOCK_SIZE_OVERSHOOT = 64

# Programs per compute unit in the budget ``raise_grid_block_minimums`` gives
# each root grid: programs beyond it only queue behind the first waves.
GRID_PROGRAMS_PER_COMPUTE_UNIT = 64

# Base backend tunable keys (public)
_BASE_BACKEND_TUNABLE_KEYS: frozenset[str] = frozenset(
    {
        "waves_per_eu",
        "matrix_instr_nonkdim",
        "num_ctas",
        "occupancy",
        "pallas_worklist_grouping",
        "pallas_worklist_bucket_rows",
        "pallas_loop_type",
        "pallas_emit_pipeline_group_size",
        "pallas_use_low_level_scheduler",
        "pallas_fold_dot_lhs_cast",
        "pallas_pre_broadcast",
    }
)


def _get_backend_tunable_keys() -> frozenset[str]:
    """Get all backend tunable keys, including FB-private ones if available."""
    try:
        from ..fb.mtia_tunables import MTIA_TUNABLES  # pyrefly: ignore [missing-import]

        return _BASE_BACKEND_TUNABLE_KEYS | frozenset(MTIA_TUNABLES)
    except ImportError:
        return _BASE_BACKEND_TUNABLE_KEYS


# cross_loop_transport's values: "tagged" words carry the launch epoch (in the
# allocation's whole-buffer mailbox where the in-band rules hold, else in a
# mirror of each pushed tile that ring producers poll); "lamport" words carry
# none, each lane xor'd with a NaN key, in three launch slots that readers
# re-arm; "counter": keyed peer counters order plain peer stores.
TRANSPORTS: tuple[str, ...] = ("tagged", "lamport", "counter")

BACKEND_TUNABLE_KEYS: frozenset[str] = _get_backend_tunable_keys()
# Generic keys whose support is gated per backend (``supports_config_key``)
# rather than declared by one backend's surface: the Triton host descriptor and
# cache-modifier knobs, the Pallas loop knobs, the AMD XCD remap, transposed
# dot operand loads, dot-store flattening and reduction splits, the cross-loop
# pipeline and Gluon ring knobs, and the prefetch forms.
_BACKEND_GATED_GENERIC_KEYS: frozenset[str] = frozenset(
    {
        "cross_loop_pipeline",
        "cross_loop_tmem_prefetch",
        "cross_loop_dsmem",
        "cross_loop_transport",
        "worker_registers",
        "cross_loop_claim_groups",
        "load_cache_modifiers",
        "store_cache_modifiers",
        "host_tensor_descriptors",
        "prefetch_indexing",
        "pallas_loop_type",
        "pallas_emit_pipeline_group_size",
        "pallas_use_low_level_scheduler",
        "pallas_fold_dot_lhs_cast",
        "pallas_load_buffer_count",
        "pallas_worklist_buffer_count",
        "pallas_indirect_access_mode",
        "pallas_pre_broadcast",
        "transposed_dot_loads",
        "xcd_remap",
        "flatten_dot_stores",
        "reduction_splits",
    }
)
# The generic keys every backend's ``ConfigSpec`` understands.
GENERIC_KEYS: frozenset[str] = frozenset(
    {
        "block_sizes",
        "loop_orders",
        "l2_groupings",
        "reduction_loops",
        "flatten_loops",
        "range_unroll_factors",
        "range_warp_specializes",
        "range_num_stages",
        "range_multi_buffers",
        "range_flattens",
        "static_ranges",
        "num_warps",
        "num_stages",
        "pid_type",
        "num_sm_multiplier",
        "maxnreg",
        "reduction_fusion",
        "indexing",
        "atomic_indexing",
        "load_eviction_policies",
        "pallas_internal_scratch",
        "advanced_controls_file",
        "epilogue_subtile",
    }
)
# Loop types the autotuner searches by default for every Pallas inner loop.
AUTOTUNED_PALLAS_LOOP_TYPES = ("emit_pipeline", "unroll", "fori_loop")
VALID_PALLAS_LOOP_TYPES = AUTOTUNED_PALLAS_LOOP_TYPES
VALID_PALLAS_WORKLIST_GROUPINGS = (0, 1, 2)
AUTOTUNED_PALLAS_WORKLIST_BUCKET_ROWS = (0, 16, 32, 64)
VALID_PID_TYPES = (
    "flat",
    "xyz",
    "persistent_blocked",
    "persistent_interleaved",
)
MIN_NUM_SM_MULTIPLIER = 1
MAX_NUM_SM_MULTIPLIER = 128
DEFAULT_NUM_SM_MULTIPLIER = 1


def ring_depth(config: Mapping[str, object], backend_name: str) -> int:
    """Slots of the gluon backend's shared-memory ring (``gluon_ring``):
    ``num_stages`` when at least 2 on programs of whole warpgroups (Triton
    warp-specializes only those) with tensor-descriptor loads (the ring's only
    kind), else 0 (no ring: loads are plain loads, dot operands staged from
    registers)."""
    stages = cast("int", config.get("num_stages", DEFAULT_NUM_STAGES))
    indexing = config.get("indexing", "pointer")
    if (
        backend_name != "gluon"
        or stages < 2
        or cast("int", config.get("num_warps", DEFAULT_NUM_WARPS)) % 4
        or "tensor_descriptor"
        not in ([indexing] if isinstance(indexing, str) else cast("list", indexing))
    ):
        return 0
    return stages


EPILOGUE_SUBTILE_EXTENDED_CHOICES = (None, 2, 4)
EPILOGUE_SUBTILE_DEFAULT_CHOICES = (None, 2)
EPILOGUE_SUBTILE_MIN_K_HINT = 1024
EPILOGUE_SUBTILE_MIN_K_HINT_EXTENDED = 16384
# None means no limit. The autotuner retains this deliberately small search
# domain, while explicit configs may select any positive integer up to the
# existing supported upper bound.
AUTOTUNED_MAXNREG = (None, 32, 64, 128, 256)
# Backward-compatible name for callers that inspect the autotuning surface.
VALID_MAXNREG = AUTOTUNED_MAXNREG
MIN_MAXNREG = 1
MAX_MAXNREG = 256
DEFAULT_MAXNREG = None


# For tileir backend or AMD ROCM, eviction policies are not supported.
# Keep this uncached: some tests patch the AMD capability helper, and caching
# only on backend name can poison later Triton ConfigSpec construction inside
# the same worker process.
def get_valid_eviction_policies(backend: Backend) -> tuple[str, ...]:
    if backend.uses_triton_compiler and not supports_amd_cdna_tunables():
        return ("", "first", "last")
    return backend.config_spec_extension().eviction_policies()


def get_valid_load_cache_modifiers(backend_name: str) -> tuple[str, ...]:
    if backend_name == "triton" and supports_amd_cdna_tunables():
        return ("", ".cg")
    return ("",)


def get_valid_store_cache_modifiers(backend_name: str) -> tuple[str, ...]:
    if backend_name == "triton" and supports_amd_cdna_tunables():
        return ("", ".cs", ".wt")
    return ("",)


def _canonical_config(config: helion.Config | None) -> str | None:
    """``config`` as the persistent cache identity names a compiler config
    (``ConfigSpec.cache_fingerprint_hash``)."""
    if config is None:
        return None
    return json.dumps(
        config.config,
        sort_keys=True,
        separators=(",", ":"),
    )


class SearchDimensionInfo(NamedTuple):
    """One tunable search dimension described from the config spec.

    ``cardinality`` is the number of distinct values (``None`` if unknown /
    unbounded); ``values`` are the explicit choices when cheaply enumerable.
    """

    name: str
    cardinality: int | None
    values: list[object] | None
    is_sequence: bool
    num_items: int


_SeedFieldT = TypeVar("_SeedFieldT")


@dataclasses.dataclass(slots=True)
class CompilerSeeds:
    """All the compiler seed ranking sets (``rank_compiler_seed_configs``, its
    heuristics and the backend's postprocessing included): a config spec's
    ``seeds`` and its fields of these names (``_CompilerSeedField``), ranked
    first where deferred: a reader sees what an eager ranking would leave."""

    compiler_default_config: helion.Config | None = None
    compiler_seed_configs: list[helion.Config] = dataclasses.field(default_factory=list)
    # A compiler may request complete initial coverage of its normalized
    # seeds after the unchanged nominal and declared-coverage population.
    compiler_seed_overflow_requested: bool = False
    # Compiler paths can opt their seeds into a single bounded timeout
    # retry. ``None`` leaves all benchmark behavior unchanged.
    compiler_seed_timeout_retry_repetitions: int | None = None
    autotuner_heuristics: list[str] = dataclasses.field(default_factory=list)
    # Seeds the compiler ranks first, in its order: its structural pick
    # for this kernel among the seeds it emits. ``HeuristicSearch``, which
    # times only some of the seeds, takes these right after a promoted
    # default; no other search reads them. They are part of the
    # persistent cache identity (``cache_fingerprint_hash``).
    autotuner_lead_seeds: list[helion.Config] = dataclasses.field(default_factory=list)
    # Seeds that a heuristic leaves to the backend's postprocessing, which plants them
    # behind those of every other family but two (``postprocess_seed_configs``).
    later_seeds: list[helion.Config] = dataclasses.field(default_factory=list)
    # Set by the CuTe seed postprocessing when the compiler seeds held
    # seeds of the gathered pipeline (``cute_collective_compute``
    # ``"tma_gather"``), whether or not it kept them: the pipeline's knobs
    # are searchable then. It withholds the seeds from a binding whose
    # operand layouts the pipeline's proof refuses
    # (``withhold_unproved_gathered_seeds``), and knobs that only the kept
    # seeds opened would change the search space with the operands' sizes
    # and alignment.
    cute_gathered_mma_seeded: bool = False
    # The compiler seeds that CuTe's ``cute_tile_packets`` heuristic added for
    # the strides of the kernel's accesses. They depend on the extents (and
    # on how many seeds the kernel has without them), so they open no knob
    # of the search: it stays the same at every shape.
    cute_tile_packet_seeds: list[helion.Config] = dataclasses.field(
        default_factory=list
    )
    # The compiler seeds in which CuTe's ``cute_transposed_store_seeds`` heuristic
    # issues all loads of a thread first (``cute_lane_unroll``). A kernel has them only
    # at extents where a packet fits, so this setting of theirs opens no knob either.
    cute_loads_first_seeds: list[helion.Config] = dataclasses.field(
        default_factory=list
    )


class _CompilerSeedField(Generic[_SeedFieldT]):
    """A config spec's field of its ``seeds`` (``CompilerSeeds``)."""

    def __set_name__(self, owner: type[ConfigSpec], name: str) -> None:
        self._name = name

    @overload
    def __get__(
        self, spec: None, owner: type[ConfigSpec]
    ) -> _CompilerSeedField[_SeedFieldT]: ...

    @overload
    def __get__(self, spec: ConfigSpec, owner: type[ConfigSpec]) -> _SeedFieldT: ...

    def __get__(
        self, spec: ConfigSpec | None, owner: type[ConfigSpec]
    ) -> _SeedFieldT | _CompilerSeedField[_SeedFieldT]:
        return self if spec is None else getattr(spec.seeds, self._name)

    def __set__(self, spec: ConfigSpec, value: _SeedFieldT) -> None:
        setattr(spec.seeds, self._name, value)

    def __delete__(self, spec: ConfigSpec) -> None:
        # ``unittest.mock.patch.object`` deletes the field to restore it.
        delattr(spec.seeds, self._name)


class ConfigSpec:
    compiler_default_config: _CompilerSeedField[helion.Config | None] = (
        _CompilerSeedField()
    )
    compiler_seed_configs: _CompilerSeedField[list[helion.Config]] = (
        _CompilerSeedField()
    )
    compiler_seed_overflow_requested: _CompilerSeedField[bool] = _CompilerSeedField()
    compiler_seed_timeout_retry_repetitions: _CompilerSeedField[int | None] = (
        _CompilerSeedField()
    )
    autotuner_heuristics: _CompilerSeedField[list[str]] = _CompilerSeedField()
    autotuner_lead_seeds: _CompilerSeedField[list[helion.Config]] = _CompilerSeedField()
    cute_gathered_mma_seeded: _CompilerSeedField[bool] = _CompilerSeedField()
    cute_tile_packet_seeds: _CompilerSeedField[list[helion.Config]] = (
        _CompilerSeedField()
    )
    cute_loads_first_seeds: _CompilerSeedField[list[helion.Config]] = (
        _CompilerSeedField()
    )

    def __init__(
        self,
        *,
        backend: Backend,
        user_defined_tunables: Mapping[str, ConfigSpecFragment] | None = None,
        target_device_capability: tuple[int, int]
        | object
        | None = _TARGET_DEVICE_CAPABILITY_UNSET,
        device: torch.device | None = None,
        num_sm: int | None = None,
        log_restrictions_verbose: bool = False,
    ) -> None:
        self.backend = backend
        self.backend_name = backend.name
        # Explicit dependency markers fix launch placement independently of
        # backend scheduling knobs; populated during type propagation.
        self.has_explicit_pdl = False
        # The backend's contribution to this spec's search surface (keys,
        # fields, normalization phases, seeds); stateless, so one object per
        # backend serves every spec.
        self.search_surface: BackendSearchSurface = backend.config_spec_extension()
        # Resolve an indexless ROCm target before recording any of its
        # tuning facts. A current-device change after binding must not
        # change the MFMA guard, XCD count or wave size used for search.
        if (
            torch.version.hip is not None
            and (device is None or (device.type == "cuda" and device.index is None))
            and torch.cuda.is_available()
        ):
            device = torch.device("cuda", torch.cuda.current_device())
        self.device = device
        # A direct spec can leave the ordinal implicit. Freeze the grid
        # target without changing how the backend models such a spec.
        self._grid_device = device
        if (
            device is None or (device.type == "cuda" and device.index is None)
        ) and torch.cuda.is_available():
            self._grid_device = torch.device("cuda", torch.cuda.current_device())
        self._cdna_tunables = supports_amd_cdna_tunables(device)
        self._amd_tunable_arch = (
            amd_tunable_arch(device) if self.backend_name == "triton" else None
        )
        self._legacy_gcn5 = self._amd_tunable_arch in GCN5_APUS
        # ``VALID_KEYS`` split into (supported, unsupported), keyed on the
        # backend and target it was computed for; see ``_config_key_support``.
        self._config_key_support_cache: (
            tuple[tuple[object, ...], frozenset[str], frozenset[str]] | None
        ) = None
        # When True, search-space restriction decisions are logged live (at
        # INFO) the moment they are applied, in addition to being recorded for
        # the end-of-run summary. Sourced from
        # ``Settings.autotune_log_search_space_verbose`` by the compile path
        # (see CompileEnvironment); left False otherwise so restrictions applied
        # outside verbose autotuning stay quiet.
        self.log_restrictions_verbose = log_restrictions_verbose
        self.max_reduction_threads = backend.max_reduction_threads()
        self.max_reduction_loop = backend.max_reduction_loop()
        self.reduction_loop_force_threshold = self.max_reduction_threads
        # Every reduction block, including static/non-rollable persistent
        # dimensions that have no ReductionLoopSpec.  DeviceIR fills this
        # before configs are normalized.
        self.reduction_block_ids: set[int] = set()
        # What the backend's ``register_search_surface`` found in the kernel,
        # for its search surface's fields and normalization: an object of the
        # backend's own type, or None when it recorded nothing.
        self.backend_facts: object | None = None
        self.cute_indexed_reduction_block_ids: set[int] = set()
        # The reduction blocks with a static extent, and that extent (a
        # dynamic one is planned from its hint and never runs unpadded).
        self.cute_static_reduction_extents: dict[int, int] = {}
        # The reduction blocks an ``hl.reduce`` may reduce: its padded slots
        # fold the user's ``other``, which need not be the combine's
        # identity, so such a row never runs unpadded.
        self.cute_user_reduce_block_ids: set[int] = set()
        # Those among them whose ``hl.reduce`` has a combine function of the
        # user's own: its threads join through warp shuffles, so it runs
        # persistent only with one element per thread of one warp.
        self.cute_custom_reduce_block_ids: set[int] = set()
        # The tile blocks whose loops fold their tiles' ``hl.reduce`` into
        # carried values with the reduction's own combine function, which
        # CuTe lowers as one reduction over the loop
        # (``carried_fold.prove``), and those among them whose threads may
        # join behind the loop.
        self.cute_carried_fold_block_ids: frozenset[int] = frozenset()
        self.cute_carried_fold_joining_block_ids: frozenset[int] = frozenset()
        # The reduction blocks a scan may run along (``_block_is_scanned``):
        # their parallel scans walk the cyclic lanes, so such a row never
        # holds several packets per thread.
        self.cute_scanned_block_ids: set[int] = set()
        # Set by DeviceIR analysis: per block, the widest element of a value
        # a load or a store moves along it (``row_itemsizes``).  A persistent
        # row holds several packets per thread only where they fit
        # (``fits_row_packets``).
        self.cute_row_itemsizes: dict[int, int] = {}
        # The full slices that threads can move in packets (``slices_in_packets``), in
        # a kernel of one root loop that loads, computes elementwise and stores: no
        # reduction combines the threads of a slice, and no view reads it through
        # another dim, so any number of threads can take it, on an axis of its own or
        # on that of another one of them (``plan_axis_partner``).
        self.cute_packed_slices: frozenset[int] = frozenset()
        # CuTe: the full slices that a kernel scans, where threads can hold runs of
        # their elements (``cute.packet_scans``).
        self.cute_packet_scan_block_ids: frozenset[int] = frozenset()
        # Non-reduction tiles that execute simultaneously. Sibling loops and
        # separate roots reuse physical axes during CuTe launch planning.
        # Their paths (``cute_tile_loop_paths``), each with the reduction
        # blocks it runs beside: used between the path's root and its
        # innermost loop, or inside that loop.
        self.cute_tile_loop_path_reductions: dict[TileLoopPath, frozenset[int]] = {}
        # The blocks reduced inside the innermost loop of one of those paths,
        # as opposed to behind or around it
        # (``innermost_loop_reduction_blocks``).
        self.cute_innermost_loop_reduction_blocks: frozenset[int] = frozenset()
        # The static size of each block on the ``cute_tile_loop_paths`` that
        # no config tunes: a fixed ``hl.tile`` block size, or an ``hl.grid``'s
        # step (``hl.grid(0, 64, 8)`` records 8, although its loop runs one
        # thread per index).
        self.cute_tile_fixed_block_sizes: dict[int, int] = {}
        # The blocks on those paths whose fixed size is not a static int: an
        # expression of tunables (``block_size=next_power_of_2(bm)``), or
        # another SymInt such as a dynamic size or an int argument.
        self.cute_tile_symbolic_fixed_blocks: frozenset[int] = frozenset()
        # The path of each tile strategy a launch builds, ending at its
        # blocks: every root's grid and every tile loop, so a path repeats
        # when loops share their blocks.
        self.cute_tile_strategy_paths: tuple[TileLoopPath, ...] = ()
        # The blocks of the persistent reductions of which the first reduces the
        # results of the second (``cute.nested_reductions``).
        self.cute_nested_reductions: tuple[tuple[int, int], ...] = ()
        self.cute_inactive_tile_block_ids: set[int] = set()
        # The loops of the ``cute_tile_loop_paths`` (block-id tuples) the
        # per-thread planner lays out N-D whatever their ``flatten_loops`` entry
        # (``per_thread_planning.tile_loop_keeps_nd_layout``).
        self.cute_nd_tile_loops: frozenset[tuple[int, ...]] = frozenset()
        # Whether fp32 matmuls stay exact (dot_precision ieee / tf32x3): the
        # SIMT GEMM knob's precondition, recorded by DeviceIR.
        self.cute_fp32_dot_exact: bool = False
        self.user_defined_tunables = (
            {} if user_defined_tunables is None else dict(user_defined_tunables)
        )
        # Bound kernels pass an explicit target capability; the backend's
        # surface picks the default a direct spec validates against.
        if target_device_capability is _TARGET_DEVICE_CAPABILITY_UNSET:
            self.target_device_capability: tuple[int, int] | None = (
                self.search_surface.default_target_device_capability()
                if device is None
                else self.search_surface.default_target_device_capability_for(device)
            )
        else:
            self.target_device_capability = cast(
                "tuple[int, int] | None",
                target_device_capability,
            )

        # Keep descriptor lowering and all indexing menus on the same
        # target, even if the current GPU changes between bind and render.
        # A direct spec's backend may not otherwise need a capability.
        if (
            target_device_capability is _TARGET_DEVICE_CAPABILITY_UNSET
            and self.target_device_capability is None
            and device is not None
            and device.type == "cuda"
            and self.search_surface is EMPTY_SEARCH_SURFACE
        ):
            self.target_device_capability = config_device_capability(device)
        self.tensor_descriptor_supported = supports_tensor_descriptor(
            self.target_device_capability, device
        )

        # XCD count for the *compile* device, captured once so xcd_remap's
        # support/search/normalize decisions match the device used in codegen
        # (rather than the current device).  1 disables/no-ops xcd_remap.
        self.num_xcd: int = get_num_xcd(device)
        # Whether a store writes a dot result (``flatten_dot_stores`` applies):
        # set by the backend's ``register_search_surface``.
        self.has_dot_stores: bool = False
        # Persistent grid SM/CU count of the compile device (after reserved_sms);
        # used to check XCD-alignment of the persistent_interleaved grid stride.
        # Defaults to the device CU count (consistent with num_xcd) when not
        # passed explicitly by the compile path.
        self.num_sm: int = num_sm if num_sm is not None else device_num_sm(device)

        self.block_sizes: BlockIdSequence[BlockSizeSpec] = BlockIdSequence()
        self.num_threads: BlockIdSequence[NumThreadsSpec] = BlockIdSequence()
        self.loop_orders: BlockIdSequence[LoopOrderSpec] = BlockIdSequence()
        self.l2_groupings: BlockIdSequence[L2GroupingSpec] = BlockIdSequence()
        self.flatten_loops: BlockIdSequence[FlattenLoopSpec] = BlockIdSequence()
        self.reduction_loops: BlockIdSequence[ReductionLoopSpec] = BlockIdSequence()
        # Set by ``TritonBackend.register_search_surface``: the reduction dim
        # of the row reduction ``reduction_splits`` can split across programs
        # (``helion/_compiler/triton/reduction_split.py``).
        self.reduction_splits: BlockIdSequence[ReductionSplitSpec] = BlockIdSequence()
        self.reduction_fusion_available: bool = False
        # Set by ``TritonBackend.register_search_surface`` when a load in a
        # device loop can take the ``transposed_dot_loads`` order.
        self.transposed_dot_loads_available: bool = False
        self.cute_vector_widths: BlockIdSequence[VectorWidthSpec] = BlockIdSequence()
        self.cute_lane_layouts: BlockIdSequence[CuteLaneLayoutSpec] = BlockIdSequence()
        self.cute_reduction_reloads: BlockIdSequence[CuteReductionReloadSpec] = (
            BlockIdSequence()
        )
        # Set by DeviceIR analysis: a looped row reduction the lane jam takes
        # (``CuteReductionLaneJamHeuristic.is_eligible``) beside a kernel-local
        # workspace a later sweep reads back, so ``cute_scratch_forwarding``
        # is tunable at every extent.
        self.cute_scratch_forwarding_sites = False
        # Set by DeviceIR analysis: a row reduction that loads an operand
        # indexed by the reduction dimension alone (``w[:]``), so the kernel's
        # structure offers ``cute_share_invariant_operands`` at every extent.
        self.cute_share_invariant_operand_sites = False
        # Set by DeviceIR analysis: a looped sweep (a reduction loop the roller
        # builds) reads two or more tensors (an add + LayerNorm's input and
        # residual), so ``cute_pipeline_row_packets`` is tunable.
        self.cute_pipeline_row_packet_sites = False
        # Set with the compiler seeds (or the coverage groups when automatic
        # seeds are off): whether ``cute_share_invariant_operands`` is live at
        # this shape (its seeded layout exists, the row-invariant operands
        # carry at least the bytes each row streams in, and none of the pass's
        # known declines applies to that layout:
        # ``share_row_invariant_operands.staging_declines``).
        # Normalization pins the knob off unless it is True, an explicit True
        # included.
        self.cute_share_invariant_operand_fires: bool | None = None
        # Why the knob is not live at this shape, for the warning a provided
        # config's pinned True gives once per binding.
        self.cute_share_invariant_operand_pin_reason = ""
        self.cute_share_invariant_operand_pin_warned = False
        # Device-IR facts enable this only for plausible in-place 16-bit state
        # updates. Generated-AST matching is stricter and remains authoritative.
        self.cute_resident_reduction_blocks: set[int] = set()
        # Whether such a row loop loads a value of the row's own, which
        # ``cute_reduction_row_values`` keeps in the stage or in registers.
        self.cute_resident_row_values = False
        # Whether it loads something for each row alike, which
        # ``cute_reduction_repeated_loads`` loads once per row or per block.
        self.cute_resident_repeated_loads = False
        self.cute_sequence_reduction_blocks: set[int] = set()
        # Persistent reduction blocks whose device IR admits the register-tile
        # lane nesting and whose extent is static (``DeviceIR`` fills this in;
        # see ``cute/register_tile_admission.py``).  Only these may keep a
        # thread count below their extent persistent.
        self.cute_register_tile_reduction_blocks: set[int] = set()
        # Set by DeviceIR analysis: the kernel has a rollable reduction and
        # no two of its memory accesses can need an order across threads (no
        # loop region reads back storage it stores, and a tensor it stores
        # into is touched by that store only and shares no buffer with
        # another tensor it accesses).  A row held in
        # registers on vector lanes has a place for few of the thread barriers
        # such an order takes, so only these kernels keep a lane-unrolled row
        # persistent beside several rows per block or carry row seeds that
        # do (``cute_register_lane_rows``).
        self.cute_accesses_need_no_order = False
        # The same where arguments that are views of one buffer count as sharing
        # none if they share no element.
        self.cute_accesses_of_views_need_no_order = False
        # Set by DeviceIR analysis: block id -> size of each fixed-size tile
        # axis of a root loop beginning at 0 whose block is the whole axis,
        # 2 to 16 elements, and which the kernel reduces over.  Its
        # ``num_threads`` slot (auto or one thread) may hold the axis in
        # registers, each thread with every run of its elements.  Every other
        # fixed-size root tile axis the kernel reduces over has the slot too,
        # on which one thread normalizes to auto (``RegisterRunThreadsSpec``).
        self.cute_register_run_blocks: dict[int, int] = {}
        self.cute_async_load_pipeline_enabled = False
        self.cute_bf16x2_recurrence_enabled = False
        # Set by DeviceIR analysis: a reduction of floats over a strided full
        # slice beside a contiguous grid tile, the layout the strided-reduction
        # seeds sink (``CuteStridedReductionHeuristic.strided_reduction``), so
        # ``cute_vloop_sink`` and ``cute_lane_unroll`` are tunable at every
        # extent.
        self.cute_strided_reduction_sites = False
        # The same of integers.  It gets these seeds too, but its search varies
        # neither knob: which kernels match depends on the types of the inputs and
        # on what the wrapper makes of them, and ``autotune_multi`` compares the
        # knobs that the searches of its inputs vary.
        self.cute_strided_integer_sites = False
        self.cute_signed_bitfield_bf16_available = False
        # Set by DeviceIR analysis: the reductions whose ``reduction_loops``
        # slot may roll (is not pinned), and the persistent rows without a
        # slot, along which a load reads a bool tensor, none in a kernel with
        # a matmul; ``cute_bool_byte_packets`` is tunable when there are any
        # (``bool_reduction_row_blocks``).
        self.cute_bool_byte_packet_blocks: frozenset[int] = frozenset()
        # Set by DeviceIR analysis: the blocks of the device loops over a
        # static extent that load a float tensor along their tile, none in a
        # kernel with a matmul; ``cute_tail_peel`` is tunable when there are
        # any (``tail_peel_blocks``).
        self.cute_tail_peel_blocks: frozenset[int] = frozenset()
        # Set by DeviceIR analysis: the blocks of the device loops that store
        # along their tile into the last dimension of a packet-dtype tensor
        # of two or more dimensions, none in a kernel with a matmul;
        # ``cute_store_packet_tiers`` is tunable when there are any
        # (``store_tier_blocks``).
        self.cute_store_tier_blocks: frozenset[int] = frozenset()
        # Set by DeviceIR analysis: for each of those blocks, the most vector
        # lanes with which its loops still store packets under the layout of
        # the tensors they store (16: any width; 0: none).  Config
        # normalization reads ``cute_store_packet_tiers`` off where no packet
        # is stored; the search space does not depend on it
        # (``store_packet_lane_limits``).
        self.cute_store_tier_packet_lanes: dict[int, int] = {}
        # Set by DeviceIR analysis: for each of those blocks, a number of
        # elements every packet its loops store starts a multiple of from
        # its tensor's base (1: not known).  Vector lanes that divide it
        # need no alignment guard, so ``cute_store_packet_tiers`` reads off
        # there too (``aligned_row_multiples``).
        self.cute_store_tier_row_multiples: dict[int, int] = {}
        # Set by DeviceIR analysis: whether a load or store goes through a
        # stack tensor of a packet dtype (``hl.stacktensor_like``: an address
        # read on the device), in a kernel with static shapes,
        # ``index_dtype=torch.int32`` and no matmul.  The search then gives
        # the configs it decodes ``cute_pointer_packets`` where they have
        # vector lanes (``pointer_packets.device_pointer_accesses``, as the
        # next two).
        self.cute_pointer_packet_sites = False
        # ... the widest element among those accesses (0 without one): the
        # pointwise seeds size their packets by it where the kernel's own
        # tensors hold nothing wider ...
        self.cute_pointer_packet_itemsize = 0
        # Set by DeviceIR analysis: whether such an access has an
        # ``extra_mask``, in a kernel with static shapes and no matmul under
        # any index type.  The search then has ``cute_masked_packets`` among
        # its fields: the flat layout is the same for every index type a
        # binding resolves.  Where ``cute_pointer_packet_sites`` is set too
        # the search draws the field and the pointwise seeds set it on the
        # row tiles of a launch whose rows may be off; elsewhere the search
        # leaves it at its default.
        self.cute_masked_packet_sites = False
        # Set by DeviceIR analysis: whether the kernel has inline assembly
        # (``hl.inline_asm_elementwise``) that is declared pure and proven to
        # be scalar arithmetic, the compiler's own uniform stream
        # (``hl.rand``) apart.  The search then gives the configs it decodes
        # ``cute_asm_packets`` where they have vector lanes
        # (``asm_packets.has_scalar_arithmetic_assembly``).
        self.cute_asm_packet_sites = False
        # Set by DeviceIR analysis: whether the kernel has a scan
        # (``torch.cumsum``, ``hl.associative_scan``), none in a kernel with a
        # matmul or without static shapes.  The search then gives the configs
        # it decodes ``cute_scan_warp_totals``
        # (``scan_ops.has_associative_scan``).
        self.cute_scan_sites = False
        # Set by DeviceIR analysis: the names (``MemoryOpFact.tensor_name``)
        # of the stored tensors whose base is on no 16-byte boundary, none in
        # a kernel with a matmul.  Config normalization reads
        # ``cute_store_policy`` as the default where every packet the policy
        # applies to would go to one of them (``unaligned_store_tensors``).
        self.cute_unaligned_store_tensors: frozenset[str] = frozenset()
        # Set by DeviceIR analysis: ``(MemoryOpFact.tensor_name, subscript
        # position)`` of the store subscripts that are slices, none in a
        # kernel with a matmul.  The same normalization reads a slice's
        # lanes off the blocks that are not tiles (``sliced_store_dims``).
        self.cute_sliced_store_dims: frozenset[tuple[str, int]] = frozenset()
        # Set by DeviceIR analysis: the blocks of the device loops whose
        # reductions over their own tile are all fp32 or fp64 sums added to
        # a value the loop carries, none in a kernel with a matmul;
        # ``cute_defer_tile_reduce`` is tunable when there are any
        # (``carried_tile_sum_blocks``).
        self.cute_carried_tile_sum_blocks: frozenset[int] = frozenset()
        # Set by DeviceIR analysis: an hl.tile loop body that reduces and
        # stores a value that reads none of its reductions, in a kernel
        # without a matmul; ``cute_accumulate_stores`` is tunable
        # (``accumulate_store_sites``).
        self.cute_accumulate_store_sites = False
        # Set by DeviceIR analysis: a flattened gather whose lane tile
        # (``index = row + tile.index``) is a tile of a store but not the one
        # on the stored tensor's last dimension, both tensors of a dtype with
        # 16-byte packets, in a kernel with static shapes and without a
        # matmul: no thread layout makes both the loads and the stores
        # contiguous, so ``cute_staged_store`` is tunable, and
        # ``cute_vloop_sink`` and ``cute_lane_unroll`` (the gather's packet
        # loads) at every extent (``lane_gather_stores``).
        self.cute_lane_gather_store_sites = False
        # Set by DeviceIR analysis: static shapes and no matmul.  A config of such
        # a kernel may have ``cute_staged_load``.  A binding that has no use for it
        # drops it.
        self.cute_staged_load_accepted = False
        # Set by DeviceIR analysis: a load of a tensor whose stride-1
        # dimension a tile indexes other than the tile on the stride-1
        # dimension of a store of the same graph (a transposing copy), the
        # loaded tensor of a dtype with 16-byte packets, in a kernel with
        # static shapes and without a matmul: ``cute_staged_load`` is tunable
        # (``transposed_load_sites``).
        self.cute_transposed_load_sites = False
        # Set by DeviceIR analysis: a reduction over a slice of tensors that are
        # contiguous along different axes, in a kernel with static shapes, without
        # a matmul and without the sites above: ``cute_staged_load`` is tunable
        # (``transposed_sum_sites``).
        self.cute_transposed_sum_sites = False
        # Set by DeviceIR analysis: a store of rank 3 or more, every dim a
        # tile's, into each stored tensor (none of which an access loads),
        # of a dtype with 16-byte packets, beside a load over the
        # same tiles, in a pointwise kernel with static shapes: the
        # structure of a batched layout change, where the threads that read
        # whole cache lines scatter the stores, so ``cute_staged_store`` is
        # tunable, and ``cute_vloop_sink`` (several packets of the load's
        # tile per thread), at every shape (``staged_batched_store_sites``).
        self.cute_staged_batched_store_sites = False
        # The tiles whose occupancy floor the CuTe staged seed lowered
        # (``lower_staged_floors``): a later round of seeding puts these
        # back, and no other, before the heuristics size their seeds.
        self.cute_staged_lowered_floors: tuple[int, ...] = ()
        # Set by DeviceIR analysis under ``Settings.cute_exact_division``: an
        # fp32 quotient whose divisor is a scalar or a broadcast row value
        # (``hoist_loop_invariant_recip``'s exact hoist can apply), so
        # ``cute_exact_div_form`` is tunable.
        self.cute_exact_division_sites = False
        self.cute_pair_lane_math_sites = False
        # Set by DeviceIR analysis: a loop whose stores a block can tell to be
        # masked off, all of them (``idle_blocks.has_idle_blocks``), so
        # ``cute_end_idle_blocks`` is tunable.
        self.cute_idle_block_sites = False
        # Set by DeviceIR analysis: an fp64 sum in a kernel that holds a bf16,
        # fp16 or fp32 tensor (``fixed_point_sums.has_fixed_point_sum_sites``),
        # so ``cute_fixed_point_sums`` is tunable.
        self.cute_fixed_point_sum_sites = False
        # Set by DeviceIR analysis: such a kernel with an fp32 tensor
        # (``fixed_point_sums.has_fixed_point_fold_sites``), whose sums can
        # be limb sums, so ``cute_fixed_point_fold`` is tunable.
        self.cute_fixed_point_fold_sites = False
        # Set by DeviceIR analysis: an fp64 sum of widened fp32 or 16-bit
        # terms (``compensated_sums.has_compensated_sum_sites``), so
        # ``cute_compensated_sums`` is tunable.
        self.cute_compensated_sum_sites = False
        # Set by DeviceIR analysis: a select, inside a loop, on a condition
        # from around the loop (a backend's ``has_invariant_select_sites``),
        # so ``cute_unswitch_selects`` is tunable.
        self.cute_invariant_select_sites = False
        # Set by DeviceIR analysis: the reductions that ``reduction_loops``
        # may roll along the rows of a tensor of several dims (a backend's
        # ``rolled_reduction_row_blocks``), where
        # ``cute_realign_reduction_rows`` is offered, and those of them
        # whose rows can start off a 16-byte packet boundary in this
        # binding's layout, where the knob can change the code.
        self.cute_rolled_reduction_row_blocks: frozenset[int] = frozenset()
        self.cute_off_grid_reduction_row_blocks: frozenset[int] = frozenset()
        # Set by DeviceIR analysis: two fp64 divisions
        # (``lane_quotients.has_lane_quotient_sites``), so
        # ``cute_lane_quotients`` is tunable.
        self.cute_lane_quotient_sites = False
        # Set by DeviceIR analysis: an fp64 sum or mean
        # (``owner_epilogue.has_owner_epilogue_sites``), so
        # ``cute_owner_epilogue`` is tunable.
        self.cute_owner_epilogue_sites = False
        # Set by DeviceIR analysis: a load of a bf16 or 32-bit tensor through
        # a computed or gathered coordinate or with an ``extra_mask``
        # (``unrolled_lane_packets.has_unrolled_lane_packet_sites``), so
        # ``cute_unrolled_lane_packets`` is tunable.
        self.cute_unrolled_lane_packet_sites = False
        # Set by DeviceIR analysis: a load through a computed or gathered
        # coordinate or with an ``extra_mask``
        # (``guarded_lanes.has_guarded_lane_sites``), so
        # ``cute_guarded_lanes`` is tunable at every extent.
        self.cute_guarded_lane_sites = False
        # Set by DeviceIR analysis: a store through a computed or gathered
        # coordinate (``guarded_lanes.has_gathered_store_sites``), which
        # with a reduction beside it opens ``cute_lane_unroll``.
        self.cute_gathered_store_sites = False
        # Set by DeviceIR analysis: a load along a reduced or copied row through an
        # index tensor or, in a row that ``reduction_loops`` can roll, under a mask
        # (``reduction_coordinates.loads_rows_by_index``), so
        # ``cute_indexed_packets`` is tunable.
        self.cute_indexed_row_sites = False
        # Set by DeviceIR analysis: an fp32 ``torch.maximum`` / ``minimum``
        # of two tensors (``handler_ops.has_fp32_extrema``), so
        # ``cute_fmnmx_extrema`` is tunable.
        self.cute_fmnmx_extrema_sites = False
        # Set by DeviceIR analysis: an ``hl.load`` under an ``extra_mask``
        # whose last subscript is a scaled or gathered coordinate that
        # loads no packets
        # (``predicated_element_loads.has_masked_gather_sites``), so
        # ``cute_predicated_element_loads`` is tunable at every extent.
        self.cute_masked_gather_sites = False
        # Set by DeviceIR analysis: one tensor loaded at subscripts a constant
        # apart, the taps of a window (``predicated_element_loads.
        # has_window_taps``), so ``cute_predicated_element_loads`` is tunable
        # at every extent of a kernel with a reduction and no matmul.
        self.cute_window_tap_sites = False
        # Set by DeviceIR analysis: a reduction kernel that loads, indexed by
        # the reduction dimension and every grid dimension, a tensor no
        # reduction reads (``early_sweep_loads.has_late_read_operands``), so
        # ``cute_early_sweep_loads`` is tunable at every extent of a kernel
        # without a matmul.
        self.cute_late_read_sites = False
        # Set by DeviceIR analysis: a reduction kernel that loads through a
        # value it loads (``cached_gathers.has_loaded_index_gathers``), so
        # ``cute_cached_gathers`` is tunable at every extent of a kernel
        # without a matmul.
        self.cute_loaded_index_gather_sites = False
        self.cute_scaled_mma_available = False
        # Set by the CuTe host-structure hook: a batched block-scaled root
        # whose two stores are proved row placements through a forward and
        # an inverse owner table, and the extents (M, N, K) the binding
        # proves for it, which decide the tiles two CTAs can place.
        self.cute_scaled_owned_rows = False
        self.cute_scaled_owned_row_extents: tuple[int, int, int] | None = None
        self.cute_mxfp8_fused_scales_available = False
        self.cute_mxfp8_sf_tma_available = False
        self.cute_mxfp8_problem_shape: tuple[int, int, int] | None = None
        self.cute_mxfp8_output_element_size = 0
        self.cute_mxfp8_tma_output_available = False
        self.cute_mxfp8_mma_available = False
        # Set by DeviceIR analysis (``mxfp8_mma.expose_mxfp8``, ...): an SM120 native block-scaled plan
        # (``sm120_block_scaled_plan``) proves the contraction short of its launch config, so ``cute_scaled_mma``
        # defaults to it on SM120.  The plan must then accept every flat-pid config that selects it: the search
        # surface collapses the replaced root's source-only knobs.
        self.cute_sm120_block_scaled_available = False
        # Set with it when the proved kernel has no generic CuTe lowering on SM120 (``mxfp8_sm120``'s
        # ``generic_lowering_refuses``): ``cute_scaled_mma`` then offers True alone, since a config that turns
        # the native plan off could not compile (``block_scaled_config.sm120_block_scaled_choices``).
        self.cute_sm120_block_scaled_native_only = False
        # Set with it by a format whose plan's CTA tile K is a knob (``nvfp4_sm120.expose_nvfp4_sm120``): the
        # ``cute_scaled_tile_k`` choices, the default first (``block_scaled_config.sm120_block_scaled_choices``).
        self.cute_sm120_block_scaled_tile_k: tuple[int, ...] = ()
        # Set with it by the W4A8 format (``w4a8_sm120.expose_w4a8_sm120``): the proved plan's (M, N, K), which
        # offers its knobs (``block_scaled_config.SM120_W4A8_CHOICES``: ``cute_w4a8_decode``, ``cute_sm120_swizzle``,
        # ``cute_sm120_raster_m``) and gives their canonical values (``canonicalize_sm120_w4a8_config``).
        self.cute_sm120_w4a8_shape: tuple[int, int, int] | None = None
        # Set with it when that W4A8 plan's weight comes pre-decoded (``sm120_prepared_scales``): no decode knob.
        self.cute_sm120_w4a8_predecoded = False
        # Set by DeviceIR analysis (``nvfp4_attention_sm120``): a proved NVFP4-KV prefill attention on SM120.
        self.cute_nvfp4_attention_available = False
        # Set by DeviceIR analysis (``bf16_kv_attention``): a proved BF16-KV pool prefill attention on SM120 or SM89.
        self.cute_bf16_kv_attention_available = False
        # Set with it: the storage that attention reads (``bf16_kv_attention_config.KV_FORMAT_*``); a packed one's
        # CTAs (q4_gs32_zpf16, NVFP4) take more shared memory, which bounds the CTAs per SM.
        self.cute_bf16_kv_attention_kv_format = 0
        self.cute_mxfp8_partition_key: str | None = None
        self.cute_proven_bounds_enabled = False
        self.cute_rng_packet_enabled = False
        self.cute_warp_aggregated_atomics_enabled = False
        self.cute_privatize_atomics_enabled = False
        # Set by DeviceIR analysis: an atomic add to an element that the kernel looks up
        # (``cute/atomic_add_slots.py``), so the option is tunable.
        self.cute_atomic_add_slots_enabled = False
        self.cute_packet_prefetch_enabled = False
        # Set by DeviceIR analysis: a max, a min or an ``any`` reduction whose
        # warp reduction ``cute_warp_fp32_redux`` takes natively on the target
        # (``has_native_redux_reduction``), so the knob is tunable.
        self.cute_native_redux_sites = False
        self.range_unroll_factors: BlockIdSequence[RangeUnrollFactorSpec] = (
            BlockIdSequence()
        )
        self.range_warp_specialize: BlockIdSequence[RangeWarpSpecializeSpec] = (
            BlockIdSequence()
        )
        self.range_num_stages: BlockIdSequence[RangeNumStagesSpec] = BlockIdSequence()
        self.range_multi_buffers: BlockIdSequence[RangeMultiBufferSpec] = (
            BlockIdSequence()
        )
        self.range_flattens: BlockIdSequence[RangeFlattenSpec] = BlockIdSequence()
        self.static_ranges: BlockIdSequence[StaticRangeSpec] = BlockIdSequence()
        # The cross-loop K loops whose ungated weight stream may prefetch into
        # tensor memory ahead of their task's dependency wait, a tile count each
        # (``gluon_ring``): a hand-set override the search never proposes.
        self.cross_loop_tmem_prefetch: BlockIdSequence[CrossLoopTmemPrefetchSpec] = (
            BlockIdSequence()
        )
        # One entry per load a launch cluster may carry from its allocation's
        # stores (TileDependencyGraph.dsmem_candidates); True carries it so.
        self.cross_loop_dsmem = ListOf(BooleanFragment(), length=0)
        # Each candidate's slab facts (``cross_loop_dsmem.dsmem_slab_facts``;
        # None: codegen alone checks it), which ``normalize`` holds to the
        # limits that need no more than the config.
        self.cross_loop_dsmem_slabs: tuple[DsmemSlabFacts | None, ...] = ()

        self.allowed_pid_types: tuple[PidTypeLiteral, ...] = tuple(VALID_PID_TYPES)
        # Keep alternative pid types searchable when an ordered reference uses flat.
        self.cute_ordered_phase_pid_search: bool = False
        # Confirmed dependent owners require ordinary ordered launches, not PDL.
        self.cute_dependent_phase_launches: bool = False
        # Why each disabled pid_type was removed, for search-space logging.
        self.disallowed_pid_type_reasons: dict[str, str] = {}
        # All independent vetoes, including callers without a diagnostic reason.
        # A backend may restore a restriction it owns only if no other veto exists.
        self.disallowed_pid_type_causes: dict[str, set[str | None]] = {}
        # (feature, reason) pairs for every non-pid_type search-space restriction
        # (currently the tcgen05 narrowing applied per matmul), for search-space
        # logging. De-duplicated; ordered by first occurrence.
        self.restriction_reasons: list[tuple[str, str]] = []
        self.max_num_sm_multiplier: int = MAX_NUM_SM_MULTIPLIER
        self.default_num_sm_multiplier: int = backend.default_num_sm_multiplier()
        self.grid_block_ids: list[int] = []
        # A scalar root runs one logical iteration per program. Its stride
        # is independent of that width; None denotes a nonliteral stride.
        self.literal_root_grid_steps: dict[int, int | None] = {}
        # Ordered root grids and nested-graph ownership, independent of any
        # specialized matmul/reduction policy.
        self.kernel_grid_fact: KernelGridFact | None = None
        self.tensor_numel_constraints: list[TensorNumelConstraint] = []
        # The numel constraints of the tiles over each rollable reduction
        # dim, by block id, when that reduction is persistent and its tiles
        # hold its whole padded extent (Triton codegen; checked for a None
        # the override keeps, ``_fit_override_persistence_to_tiles``).
        self.persistent_reduction_numel_constraints: dict[
            int, list[TensorNumelConstraint]
        ] = {}
        with amd_tunable_scope(self._cdna_tunables):
            self.load_eviction_policies = ListOf(
                EnumFragment(choices=get_valid_eviction_policies(backend)),
                length=0,
            )
            self.load_cache_modifiers = ListOf(
                EnumFragment(choices=get_valid_load_cache_modifiers(self.backend_name)),
                length=0,
            )
            self.store_cache_modifiers = ListOf(
                EnumFragment(
                    choices=get_valid_store_cache_modifiers(self.backend_name)
                ),
                length=0,
            )
        self.indexing = ListOf(
            EnumFragment(choices=self.valid_indexing_types()),
            length=0,
        )
        self.atomic_indexing = ListOf(
            EnumFragment(choices=self.valid_atomic_indexing_types()),
            length=0,
        )
        self.prefetch_indexing = ListOf(
            EnumFragment(choices=self.valid_prefetch_indexing_types()),
            length=0,
        )
        self.pallas_load_buffer_count = ListOf(
            IntegerFragment(1, 2, 1),
            length=0,
        )
        self.pallas_worklist_buffer_count = ListOf(
            IntegerFragment(2, 8, 2),
            length=0,
        )
        self.epilogue_subtile_candidate_enabled: bool = False
        self.epilogue_subtile_autotune_choices: tuple[int | None, ...] | None = None
        self.epilogue_subtile_k_hint: int = 0
        # Cleared by the CuTe DeviceIR pass when no contraction can reach the
        # collective marker; the ``cute_collective_*`` fragments then stay out
        # of the search surface while normalization keeps their defaults.
        self.cute_collective_knobs_enabled: bool = True
        self.has_pallas_inner_loops: bool = False
        # Set by the Pallas graph lowering when an inner-loop dot can consume
        # an f32 producer directly instead of its explicit bf16/f16 cast.
        self.pallas_fold_dot_lhs_cast_search_enabled: bool = False
        self.pallas_indirect_access_modes: tuple[str, ...] = ()
        self.pallas_indirect_dma_requires_fori: bool = False
        self.has_symbolic_or_data_dependent_bounds: bool = False
        # Populated only after DeviceIR proves that this kernel contains an
        # implicit cross-root dependency the backend can lower (CuTe offers
        # the barrier pipeline only).
        self.cross_loop_pipeline: EnumFragment | None = None
        # One entry per symmetric allocation a config chooses a transport for
        # (TileDependencyGraph.transport_entries), each its own choices, in
        # allocation order.  These are cross-rank dependencies only; entries
        # for same-rank ones, if they come, go after them, so a list saved
        # before then is a prefix whose missing entries mean "counter".
        self.cross_loop_transport_entries: tuple[TransportEntry, ...] = ()
        self.cross_loop_transport = ListOfChoices(
            EnumFragment(choices=TRANSPORTS), length=0
        )
        # Set when a later write overlaps a load of a prefetch-only root that
        # it no longer waits for: if that leaves no dependency (no
        # cross_loop_pipeline), a config saved before still loads (normalize
        # ignores the key).
        self.cross_loop_pipeline_retired: bool = False
        # Whether the kernel runs several phases in one persistent launch
        # (``hl.barrier()`` or an implicit cross-root dependency).
        self.multi_phase: bool = False
        # Only offer choices representable by the binding's AOT bundle format.
        self.unversioned_aot_bundle: bool = False
        # An AOT cache without a structural policy took the binding after it
        # was made, whatever the kernel's default cache says
        # (``Cache[Search]``, a direct construction).  Searches that exist
        # have laid the fields out, so nothing that decides which fields are
        # offered may read this flag (``unversioned_aot_bundle`` is theirs):
        # it acts on the code that is generated, on what a config
        # normalizes to and on the seeds of the next flag.
        self.unversioned_aot_owner: bool = False
        # Whether a heuristic planted seeds that it keeps out of an unversioned
        # bundle, because they are only right with the inputs at the addresses,
        # modulo a packet, that the binding has them at, or may have, because
        # it asked whether views of one storage share an element (a row's seeds
        # ask ``cute_register_lane_rows``).  An AOT cache that takes the binding
        # later has the seeds ranked again (``_rank_compiler_seeds_again``).
        # Other seeds with packets of an input do not set it and stay in a
        # bundle (KNOWN_GAPS.md, aot-export-serves-other-input-classes).
        self.seeds_rest_on_addresses: bool = False
        # A private initialization may replace only a local cooperative join.
        self.cute_local_grid_init_available: bool = False
        # Set only for a single native paired-attention root. The selected
        # emitter also proves complete load/store effects before adding its ABI.
        self.cute_pdl_capture_overlap_available: bool = False
        # Whether the search samples that kernel's dependent-launch policy:
        # only where candidates are timed as back-to-back launches of one
        # captured graph (``autotune_benchmark_input_banks`` above one), the
        # regime that observes it. Elsewhere searched configs keep the default.
        self.cute_pdl_capture_overlap_searched: bool = False
        # Whether the kernel's searches behind a benchmark prelude time their
        # candidates in back-to-back cycles of the prelude's work and the
        # candidate (``autotune_prelude_regime="cycle"``), the one benchmark
        # that sees what a candidate does to the launch of the kernel its
        # sequence runs next.  Set from the kernel's settings when it binds,
        # so a backend can shape the search space by it at bind.
        self.timed_in_sequence_cycles: bool = False
        # Whether the search samples the range skew of that kernel's balanced
        # work partition: the same regime, whose back-to-back launches of
        # several input banks resolve an effect of a few tenths of a percent.
        self.cute_mma_dag_partition_skew_searched: bool = False
        # Whether the search samples that kernel's boundary L2 prefetch: the
        # same regime, the only one in which a call finds the pages an
        # earlier call requested for it still in L2. Elsewhere searched
        # configs keep it off, as the default does.
        self.cute_mma_dag_boundary_prefetch_searched: bool = False
        # Enabled only when the exact five-factor BT16 recurrence carrier is
        # detected. Choice ordering makes the geometry seed the no-autotune
        # default while leaving both legal schedules in cold/full search.
        self.cute_chunk_recurrence_dv_partitions: EnumFragment | None = None
        # Enabled by the same exact recurrence matcher. The backend turns the
        # selected value into a ptxas max-register constraint; unrelated CuTe
        # kernels never see this search dimension.
        self.cute_chunk_recurrence_register_cap: EnumFragment | None = None
        # Enabled only when the gated-delta-rule chunk recurrence (gdn_fwd_h)
        # is matched. Choices are derived from the matched geometry (shared
        # memory ring budget and TMEM column slicing); first choice is default.
        self.cute_gdn_recurrence_stages: EnumFragment | None = None
        self.cute_gdn_recurrence_epilogue_warps: EnumFragment | None = None
        self.cute_gdn_recurrence_token_groups: EnumFragment | None = None
        self.cute_gdn_recurrence_mma_m: EnumFragment | None = None
        # Each fragment is the union over the admitted dstate tiles;
        # ``normalize`` re-validates a config's values against the tile its
        # ``block_sizes`` entry for ``value_block_id`` selects: the tcgen05 M
        # per (tile, epilogue warps), the ring depth per (tile, M) and the
        # token groups per (tile, epilogue warps, M).
        self.cute_gdn_recurrence_value_block_id: int | None = None
        self.cute_gdn_recurrence_mma_m_choices_by_tile: dict[
            tuple[int, int], tuple[int, ...]
        ] = {}
        self.cute_gdn_recurrence_stage_choices_by_tile: dict[
            tuple[int, int], tuple[int, ...]
        ] = {}
        self.cute_gdn_recurrence_token_group_choices_by_tile: dict[
            tuple[int, int, int], tuple[int, ...]
        ] = {}
        # Enabled only when the warp-MMA state recurrence owner
        # (``cute_mma_dag``) admits the kernel: the mode, its warp count and
        # its operand stage depth.  ``cute_mma_dag_facts`` carries the
        # geometry ``normalize`` validates a tile / warp / stage choice
        # against without the graphs.
        self.cute_mma_dag: EnumFragment | None = None
        self.cute_mma_dag_warps: EnumFragment | None = None
        self.cute_mma_dag_stages: EnumFragment | None = None
        self.cute_mma_dag_store: EnumFragment | None = None
        self.cute_mma_dag_exchange: EnumFragment | None = None
        self.cute_mma_dag_pass_warps: EnumFragment | None = None
        self.cute_mma_dag_v_lag: EnumFragment | None = None
        self.cute_mma_dag_sleep_waits: EnumFragment | None = None
        self.cute_mma_dag_early_tmem_retirement: EnumFragment | None = None
        self.cute_mma_dag_query_tma: EnumFragment | None = None
        self.cute_mma_dag_value_metadata_skip: EnumFragment | None = None
        self.cute_mma_dag_value_metadata_read_overlap: EnumFragment | None = None
        self.cute_mma_dag_probability_schedule: EnumFragment | None = None
        self.cute_mma_dag_key_clip: EnumFragment | None = None
        # The paired schedule's work partition, where the kernel can run more
        # than one unit per CTA, and the range skew of its balanced partition.
        self.cute_mma_dag_partition: EnumFragment | None = None
        self.cute_mma_dag_partition_skew: EnumFragment | None = None
        # The ``setmaxnreg`` counts of the paired schedule's roles (compute,
        # K conversion, V conversion, control), among the measured splits
        # that fit the CTA's register pool; the default is the split the
        # body has always run.
        self.cute_mma_dag_register_quotas: EnumFragment | None = None
        # K pages the paired schedule's idle control warp requests into L2
        # for a unit that has not started, where the bind's grid has a form
        # for it; zero, the default, is off.
        self.cute_mma_dag_boundary_prefetch: EnumFragment | None = None
        # K pages that prefetch's serving CTAs request in a launch without a
        # head start, on a grid of fewer units than SMs; zero is off.
        self.cute_mma_dag_boundary_prefetch_cold: EnumFragment | None = None
        # CTAs ahead of its own for whose stream the spare warp of a
        # persistent CTA of that schedule requests the first pages into L2,
        # on a grid of more units than SMs; zero, the default, is off.
        self.cute_mma_dag_boundary_prefetch_ahead: EnumFragment | None = None
        # Pages ahead of its end at which the paired schedule's loader
        # releases the launch's dependents, where the kernel takes the
        # guarded capture policy; four, the default, is the release's own.
        self.cute_mma_dag_release_lead: EnumFragment | None = None
        # Pages of raw V the paired schedule stages per head, where the
        # device's shared memory holds more than the default's two with one
        # unit per CTA.
        self.cute_mma_dag_value_ring: EnumFragment | None = None
        # Tiles of raw V a persistent CTA of that schedule stages in a ring
        # counted in tiles, for a kernel with a sliding window; zero, the
        # default, is the ring counted in pages.
        self.cute_mma_dag_value_ring_tiles: EnumFragment | None = None
        # The order in which the paired schedule streams a unit's pages,
        # where fast math licenses another than the source's: the bucketed
        # one where some unit can have enough interior pages for it to pay,
        # the reversed walk under a sliding window.
        self.cute_mma_dag_page_order: EnumFragment | None = None
        # Where a walk in reversed page order takes the work item's oldest
        # page, wherever the kernel is offered that order.
        self.cute_mma_dag_clipped_page_lead: EnumFragment | None = None
        # Which threads of a balanced CTA of that schedule look at the
        # counter of the split unit it runs the lowest part of, on a grid
        # of more units than SMs: the compute group, the default, or the
        # CTA's spare warp.
        self.cute_mma_dag_partition_look: EnumFragment | None = None
        self.cute_mma_dag_loads: EnumFragment | None = None
        # How the warp mode's TMA ring hands slots back
        # (``cute_mma_dag_slot_release``: barrier / mbarrier).
        self.cute_mma_dag_slot_release: EnumFragment | None = None
        # The unroll hint of the loops walking a ring (``cute_mma_dag_unroll``).
        self.cute_mma_dag_unroll: EnumFragment | None = None
        self.cute_mma_dag_aux: EnumFragment | None = None
        # How a dot operand that is a pointwise chain over loaded tiles
        # reaches its tile (``cute_mma_dag_derived``: the exchange of a
        # derived fragment, or a packet pass from the staged sources).
        self.cute_mma_dag_derived: EnumFragment | None = None
        # The tensor-memory region programs' epilogue layout
        # (``cute_mma_dag_epilogue``: one row per thread on four warps, or
        # the row's columns split over a warp pair on eight, or ``chain``
        # for the 6-warp persistent vertical-chain schedule).
        self.cute_mma_dag_epilogue: EnumFragment | None = None
        # N-tile work-unit splitting for ``cute_mma_dag_epilogue='chain'``.
        self.cute_mma_dag_chain_groups: EnumFragment | None = None
        # The region programs' ring-loop schedule (``cute_mma_dag_lookahead``:
        # the one dot of the loop issued one iteration ahead of its epilogue).
        self.cute_mma_dag_lookahead: EnumFragment | None = None
        # The tcgen05 mode's persistent launch (CTAs per SM); None where the
        # mode or its one-tile-per-CTA region programs leave it no subject.
        self.cute_mma_dag_persistent: EnumFragment | None = None
        # The region programs' plain K loop: how many iterations ahead of the
        # ring's refill its idle warps prefetch the tiles' source lines into
        # L2 (``cute_mma_dag_ring_prefetch``); None without such a loop.
        self.cute_mma_dag_ring_prefetch: EnumFragment | None = None
        # The fixup grid's exchange round: the cycles a CTA lets pass ahead
        # of its first read of the row tile's records
        # (``cute_mma_dag_fixup_settle``); None without such a round.
        self.cute_mma_dag_fixup_settle: EnumFragment | None = None
        # The region programs' side vectors along a fragment's columns (a
        # layer norm's weight and bias): staged in shared memory or read as
        # global packets (``cute_mma_dag_side``); None without one.
        self.cute_mma_dag_side: EnumFragment | None = None
        # The tcgen05 region renderer's thread-block cluster over a
        # full-slice fragment axis; None where the program has no such axis.
        self.cute_mma_dag_cluster: EnumFragment | None = None
        # How the split's CTAs combine their row reductions: one cluster's
        # distributed shared memory, or the fixup grid's global workspace.
        self.cute_mma_dag_split: EnumFragment | None = None
        self.cute_mma_dag_facts: CuteMmaDagFacts | None = None
        # A single MMA-DAG phase in an explicitly ordered launch bundle.
        self.cute_mma_dag_phase_index: int | None = None
        self.cute_mma_dag_phase_eviction_map: dict[int, int] = {}
        self.cute_mma_dag_phase_load_slots: frozenset[int] = frozenset()
        self.cute_mma_dag_phase_owned_blocks: frozenset[int] = frozenset()
        # Enabled only when the register sub-block family
        # (``cute_register_subblocks``, cute_register_subblocks.py) admits
        # the root: the family switch and its knobs; the facts carry the
        # register estimates ``normalize`` validates a knob choice against.
        self.cute_register_subblocks: EnumFragment | None = None
        self.cute_register_subblocks_warps: EnumFragment | None = None
        self.cute_register_subblocks_prefetch: EnumFragment | None = None
        self.cute_register_subblocks_mask: EnumFragment | None = None
        self.cute_register_subblocks_colside: EnumFragment | None = None
        self.cute_register_subblocks_roll: EnumFragment | None = None
        self.cute_register_subblocks_facts: RegisterSubblockFacts | None = None
        # Enabled only when the exact five-factor BT16 chunk-prepare carrier is
        # detected. Choice order defines the default and ranked seed order.
        self.cute_chunk_prepare_schedule: EnumFragment | None = None
        # Enabled only after a generic matcher proves a compatible affine scan.
        # The first choice is the semantic-neutral ordinary lowering.
        self.cute_affine_scan_schedule: EnumFragment | None = None
        # Enabled only when the whole root is a supported top-k load/store
        # dataflow. Its emitter owns the row geometry and vector layout.
        self.cute_topk_search_enabled = False
        self.cute_topk_coarse_keys_available = False
        self.cute_topk_coarse_keys_search_enabled = False
        self.cute_topk_key_recovery_search_enabled = False
        self.cute_topk_choices = dict(CUTE_TOPK_CHOICES)
        self.cute_radix_selection_graph: RadixSelectionGraph | None = None
        # The backend's per-spec state (``BackendSearchSurface.new_spec_state``):
        # CuTe stores its tcgen05 GEMM facade here (read through ``tcgen05``);
        # every other backend stores ``None`` and never reads it.
        self._cute_tcgen05_config: CuteTcgen05Config = cast(
            "CuteTcgen05Config", self.search_surface.new_spec_state(self)
        )
        self.cute_host_paired_sum_available: bool = False
        # Whether the host body holds a ``partial.sum(0)`` that the kernel can
        # compute itself (the knob's ``"epilogue"`` choice).
        self.cute_host_partial_sum_available: bool = False
        # A separately launched, proved pointwise producer can share one
        # Config with a native GEMM. Keep its ordinary SIMT layout knobs in
        # the native search schema; MMA-owned axes retain their auto layout.
        self.cute_pointwise_region_block_ids: frozenset[int] = frozenset()
        # Root-grid axes fixed at one element per tile -> static tile count
        # (``cute_tiles_per_block`` packs several of their tiles per CTA).
        self.cute_tile_pack_counts: dict[int, int] = {}
        # Separately launched pointwise grids whose axes have one root owner.
        # Their search floors use the rank of that launch, independently of
        # any native MMA region sharing the complete kernel configuration.
        self.cute_pointwise_region_grid_groups: tuple[tuple[int, ...], ...] = ()
        self.cute_split_k_cluster_facts: ClusterKFacts | None = None
        self.cute_split_k_workspace_available: bool = False
        # ``cute_split_k_partitions`` values of a proved plain GEMM store
        # (``split_k_workspace.plain_store_partition_choices``); empty for
        # the atomic pattern, which partitions through its own tunable.
        self.cute_split_k_partition_choices: tuple[int, ...] = ()
        # ``cute_split_k_atomic_epilogue`` is offered when the proved split-K
        # reduction is an atomic add into an output kept in a dtype with a
        # packed atomic add (``split_k_workspace.atomic_epilogue_admissible``).
        self.cute_split_k_atomic_epilogue_available: bool = False
        # A proved per-group row contraction and the tiles its in-place
        # ``cute_ragged_k_gemm`` lowering has for it (the backend's
        # ``RaggedKFacts``, read through its ``ragged_k_facts_of``).
        self.cute_ragged_k_gemm_facts: object | None = None
        # The reason that lowering refuses a contraction it proved, as a
        # sentence for the error of a config that asks for it.
        self.cute_ragged_k_gemm_refusal: str | None = None
        # SM100 persistent CLC / K-gather ragged-K facts (the backend's
        # ``RaggedKSm100Facts``, read through ``ragged_k_sm100_facts_of``).
        self.cute_ragged_k_sm100_facts: object | None = None
        # The reason the SM100 persistent lowering refuses a proved contraction.
        self.cute_ragged_k_sm100_refusal: str | None = None
        # A producer loop and the consumer loop that reads its rows, bound as
        # kernels of their own (the backend's ``CompanionState``, read through
        # its ``companion_state_of``): ``cross_loop_pipeline="companion"``.
        self.cute_companion_pipeline: object | None = None
        # CuTe's loops that launch in turn (``cute/loop_launch_config.py``).
        self.cute_loop_launches: object | None = None
        # ``cute_split_k_partials="output"`` (16-bit partials) is offered when
        # a proved plain GEMM store's 16-bit output may take them
        # (``split_k_workspace.partials_admissible``).
        self.cute_split_k_partials_available: bool = False
        # The tiles and rings the proved schedule's producer takes (the CuTe
        # backend's ``WorkspaceGeometry``), read by the search's repair of the
        # workspace knobs; None without a proof.
        self.cute_split_k_workspace_geometry: object | None = None
        self.cute_materialized_schedule_available: bool = False
        self.cute_materialized_schedule_search_enabled: bool = False
        self.cute_row_matrix_transport_available: bool = False
        self.cute_fragment_scan_root_ids: frozenset[int] = frozenset()
        self.cute_fragment_scan_search_enabled = False
        self.cute_fragment_reduction_root_ids: frozenset[int] = frozenset()
        self.cute_fragment_reduction_search_enabled = False
        self.cute_fragment_reduction_shared = False
        self.cute_fragment_cta_requires_flat = False
        self.cute_explicit_local_barrier = False
        self.cute_fragment_warp_topk_requires_flat = False
        self.cute_fragment_warp_reduction_requires_flat = False
        self.cute_normalizable_column: tuple[int, int] | None = None
        self.cute_column_sum_structure = False
        self.cute_ordered_column_sum_roots: dict[int, tuple[int, int, int, int]] = {}
        self.cute_selection_handoff_structure = False
        self.cute_selection_handoff_roots: tuple[int, int] | None = None
        self.cute_packed_publication_pattern = False
        self.cute_row_publication_structure = False
        self.cute_row_reduction_structure = False
        self.cute_row_prefetch_structure = False
        self.cute_indexed_row_structure = False
        self.cute_staged_grid_structure = False
        self.cute_row_epilogue_structure = False
        self.cute_early_indexed_axis: int | None = None
        self.cute_single_row_publication_roots: dict[int, tuple[int, int]] = {}
        self.cute_spare_row_prefetch_root: int | None = None
        self.cute_warp_row_reduction_roots: dict[int, tuple[int, int, int, int]] = {}
        # Flat field presence follows the carry's FX structure. Physical roots
        # and extents below authorize a choice separately on each binding.
        self.cute_warp_row_dot_structure = False
        self.cute_shared_row_carry_structure = False
        self.cute_reusable_row_inputs: dict[int, int] = {}
        self.cute_indexed_row_epilogue_axes: tuple[tuple[int, ...], ...] = ()
        self.cute_staged_row_domains: tuple[tuple[int, int, int], ...] = ()
        self.cute_staged_indexed_row_axes: tuple[
            tuple[int, int, int, int, bool], ...
        ] = ()
        self.cute_warp_row_dot_roots: dict[int, tuple[tuple[int, int], ...]] = {}
        self.cute_fragment_compact_row_extents: dict[int, int] = {}
        self.cute_fragment_row_carry_root_ids: frozenset[int] = frozenset()
        self.cute_fragment_row_carry_unmasked_rows: tuple[tuple[int, int], ...] = ()
        self.cute_fragment_row_carry_contractions: tuple[tuple[int, int], ...] = ()
        self.cute_fragment_row_carry_row_axes: frozenset[int] = frozenset()
        self.cute_fragment_row_carry_packet_tiles: frozenset[tuple[int, int]] = (
            frozenset()
        )
        self.cute_fragment_row_carry_shared: bool = False
        self.cute_fragment_row_carry_search_enabled = False
        self.cute_fp32_dot_root_ids: frozenset[int] = frozenset()
        self.cute_fp32_dot_search_enabled = False
        self.cute_fragment_half_mma_root_ids: frozenset[int] = frozenset()
        self.cute_fragment_half_mma_search_enabled = False
        # Validated lane carrier of an ordinary-barrier gathered phase pair.
        self.cute_gathered_phase_carriers: tuple[dict[str, object], ...] = ()
        # Row, column and split block IDs, output extents and static split capacity.
        self.cute_parallel_split_merge_axes: (
            tuple[int, int, int, int, int, int] | None
        ) = None
        self.cute_gathered_page_value_bid: int | None = None
        self.cute_gathered_phase_search_lanes: frozenset[tuple[int, ...]] = frozenset()
        self.cute_fp32_dot_seed_worthy = False
        self.cute_fragment_thread_root_ids: frozenset[int] = frozenset()
        self.cute_fragment_threads_search_enabled = False
        self.cute_fragment_producer_cache_root_ids: frozenset[int] = frozenset()
        self.cute_fragment_producer_cache_search_enabled = False
        self.cute_fragment_register_lanes_root_ids: frozenset[int] = frozenset()
        # What their lanes hold (``fragment_registers.held_values``).
        self.cute_fragment_register_values: tuple[tuple[int, tuple[int, ...]], ...] = ()
        self.cute_fragment_register_lanes_search_enabled = False
        self.cute_fragment_register_warp_sums_search_enabled = False
        self.cute_fragment_register_load_root_ids: frozenset[int] = frozenset()
        self.cute_fragment_warp_scan_root_ids: frozenset[int] = frozenset()
        self.cute_fragment_warp_scan_requirements: tuple[
            FragmentRootRequirement, ...
        ] = ()
        self.cute_fragment_warp_scan_search_enabled = False
        self.cute_fragment_topk_network_root_ids: frozenset[int] = frozenset()
        self.cute_shared_selection_network_root_ids: frozenset[int] = frozenset()
        self.cute_fragment_topk_network_search_enabled = False
        self.cute_fragment_cta_topk_root_ids: frozenset[int] = frozenset()
        self.cute_fragment_cta_topk_search_enabled = False
        self.cute_fragment_atomic_aggregation_root_ids: frozenset[int] = frozenset()
        self.cute_fragment_integer_atomic_epochs_root_ids: frozenset[int] = frozenset()
        self.cute_fragment_integer_atomic_epochs_search_enabled = False
        self.cute_fragment_atomic_aggregation_search_enabled = False
        self.cute_fragment_local_atomic_registers_root_ids: frozenset[int] = frozenset()
        self.cute_fragment_local_atomic_registers_search_enabled = False
        self.cute_fragment_atomic_consumer_fusion_root_ids: frozenset[int] = frozenset()
        self.cute_fragment_atomic_consumer_fusion_search_enabled = False
        self.cute_fragment_pure_producer_regions_root_ids: frozenset[int] = frozenset()
        self.cute_fragment_pure_producer_regions_search_enabled = False
        self.cute_fragment_local_atomic_register_min_threads = 0
        self.cute_fragment_register_snapshots_root_ids: frozenset[int] = frozenset()
        self.cute_fragment_register_snapshot_while_root_ids: frozenset[int] = (
            frozenset()
        )
        self.cute_fragment_register_snapshots_search_enabled = False
        self.cute_fragment_register_producer_root_ids: frozenset[int] = frozenset()
        self.cute_fragment_register_producers_search_enabled = False
        self.cute_fragment_scan_exports_root_ids: frozenset[int] = frozenset()
        self.cute_fragment_scan_exports_search_enabled = False
        self.cute_fragment_warp_producer_regions_root_ids: frozenset[int] = frozenset()
        self.cute_fragment_warp_producer_regions_search_enabled = False
        self.cute_fragment_bounded_gather_root_ids: frozenset[int] = frozenset()
        self.cute_fragment_bounded_gather_search_enabled = False
        self.cute_integer_loop_reduction_available = False
        self.cute_integer_loop_reduction_search_enabled = False
        self.cute_fragment_register_snapshot_min_threads = 0
        self.cute_fragment_packet_load_root_ids: frozenset[int] = frozenset()
        self.cute_fragment_packet_loads_search_enabled = False
        self.cute_fragment_padded_rows_root_ids: frozenset[int] = frozenset()
        self.cute_fragment_padded_rows_search_enabled = False
        self.cute_fragment_unrolled_loops_root_ids: frozenset[int] = frozenset()
        self.cute_fragment_unrolled_loops_search_enabled = False
        self.cute_fragment_vector_io_root_ids: frozenset[int] = frozenset()
        self.cute_fragment_vector_io_search_enabled = False
        self.cute_fragment_batched_loads_root_ids: frozenset[int] = frozenset()
        self.cute_fragment_batched_loads_search_enabled = False
        self.cute_fragment_split_k_root_ids: frozenset[int] = frozenset()
        self.cute_fragment_split_k_search_enabled = False
        self.cute_fragment_mma_rows_root_ids: frozenset[int] = frozenset()
        self.cute_fragment_mma_rows_search_enabled = False
        self.cute_fragment_slab_loads_root_ids: frozenset[int] = frozenset()
        self.cute_fragment_slab_loads_search_enabled = False
        self.cute_fragment_register_loads_search_enabled = False
        self.cute_fragment_warp_result_root_ids: frozenset[int] = frozenset()
        self.cute_fragment_warp_results_search_enabled = False
        self.cute_fragment_published_scalar_root_ids: frozenset[int] = frozenset()
        self.cute_fragment_published_scalars_search_enabled = False
        self.cute_fragment_skip_zero_atomics_root_ids: frozenset[int] = frozenset()
        self.cute_fragment_skip_zero_atomics_search_enabled = False
        self.cute_fragment_private_scalar_loop_root_ids: frozenset[int] = frozenset()
        self.cute_fragment_private_scalar_loops_search_enabled = False
        self.cute_fragment_warp_result_min_threads = 32
        self.cute_materialized_operand_schedule_available: bool = False
        self.cute_materialized_operand_schedule_search_enabled: bool = False
        self.cute_grouped_rna_k_choices: tuple[int, ...] = ()
        self.cute_grouped_warp_tf32_available = False
        self.cute_grouped_rn_two_stage_ctas: tuple[int, ...] = ()
        self.cute_grouped_block_prefix_recipes: tuple[tuple[int, int, int], ...] = ()
        self.cute_grouped_block_prefix_seed_enabled = False
        self.cute_grouped_wrapped_descriptors_available = False
        # CuTe flash-attention autotune surface gating.
        # Default False so the flash knobs never appear in the search surface
        # and behavior is byte-identical to the env-only path. Set True when the
        # flash detector fires (see ``lower_to_device_ir``). The shape needed to
        # build the fragments (head_dim / num_kv) is captured at the same time.
        self.cute_flash_search_enabled: bool = False
        # Knobs whose value picks a distinct kernel body (a pipeline family).
        # The full-effort final selection keeps the best shortlisted config
        # of every such family in contention for its steady windows
        # (``FinalSelectionConfig.family_finalists``); a surface that offers
        # several bodies names its family knobs when it is enabled.
        self.final_selection_family_keys: tuple[str, ...] = ()
        # Gated (softmax-free) attention surface: pins the 128x128 tile shape
        # and exposes only the K/V TMA ring depth. See ``cute_flash_gated``.
        self.cute_flash_gated_search_enabled: bool = False
        self._cute_flash_gated_block_size_targets: dict[int, int] = {}
        self._cute_flash_gated_kv_block_id: int | None = None
        self._cute_flash_gated_q_block_id: int | None = None
        self._cute_flash_gated_q_tile_choices: tuple[int, ...] = (128,)
        self._cute_flash_gated_kv_tile_choices: tuple[int, ...] = ()
        self._cute_flash_gated_kv_stage_choices: tuple[int, ...] = ()
        self._cute_flash_gated_kv_stage_default: int = 2
        self._cute_flash_gated_gate_warpgroup_choices: tuple[int, ...] = (1,)
        self._cute_flash_gated_gate_warpgroup_default: int = 1
        self._cute_flash_gated_kv_stage_choices_by_tile: dict[
            tuple[int, int], tuple[int, ...]
        ] = {}
        # Register-MMA row-program tiles of the gated surface
        # (``cute_flash_gated_row_mma``): the legal warp counts per (query
        # rows, KV tile) and the ring depths per (query rows, KV tile, warps).
        self._cute_flash_gated_row_warp_choices_by_tile: dict[
            tuple[int, int], tuple[int, ...]
        ] = {}
        self._cute_flash_gated_row_stage_choices: dict[
            tuple[int, int, int], tuple[int, ...]
        ] = {}
        # 16-row programs of the grid when known (the row seeds are capped).
        self._cute_flash_gated_row_seed_programs: int | None = None
        self._cute_flash_head_dim: int | None = None
        # V/O head dim when it differs from the Q/K head dim (MLA prefill).
        self._cute_flash_head_dim_v: int | None = None
        self._cute_flash_num_kv: int | None = None
        self._cute_flash_num_bh: int | None = None
        # Grouped-query divisor (``heads_q // heads_kv``; 1 for plain rows).
        self._cute_flash_kv_group: int = 1
        # SM count of the bound device (0 when unknown); small grids seed the
        # 64-row flash tile from it.
        self._cute_flash_device_sm_count: int = 0
        self._cute_flash_tensor_4d_heads: int | None = None
        self._cute_flash_dtype: torch.dtype = torch.float16
        self._cute_flash_is_causal: bool = False
        self._cute_flash_has_kv_tile_pruning: bool = False
        self._cute_flash_requires_ws_overlap: bool = False
        self._cute_flash_has_list_walk: bool = False
        self._cute_flash_small_biased_candidate: bool = False
        self._cute_flash_standard_dense_output: bool = False
        self._cute_flash_dense_lse_output: bool = False
        self._cute_flash_standard_causal_output: bool = False
        self._cute_flash_tmem_rowmax_compatible: bool = False
        self._cute_flash_causal_resident_compatible: bool = False
        self._cute_flash_output_requires_tma: bool = False
        self._cute_flash_supports_tensor_4d_tma: bool = True
        self._cute_flash_has_row_epilogue: bool = False
        self._cute_flash_plain_row_body: bool = True
        self._cute_flash_has_score_modifiers: bool = False
        self._cute_flash_score_modifier_kinds: tuple[str, ...] = ()
        # Flex-envelope facts (``score_modifier_kinds == ("flex",)``): the
        # data-dependent BlockMask list walk (a third variable-trip-count
        # category next to causal / pruned-interval plans), the captured
        # region kinds and the separate Q / KV lengths. Recorded here for the
        # resolver / seed sites that key on them; no searchable field.
        self._cute_flash_has_list_walk: bool = False
        self._cute_flash_flex_has_score_region: bool = False
        self._cute_flash_flex_has_mask_region: bool = False
        self._cute_flash_flex_trivial_walk: bool = False
        self._cute_flash_q_seq: int | None = None
        self._cute_flash_kv_seq: int | None = None
        self._cute_flash_flex_aux_smem_candidates: tuple[int, ...] = ()
        self._cute_flash_flex_prefetch_regs: tuple[int, ...] = ()
        self._cute_flash_flex_coalesce_steps: tuple[int, ...] = ()
        self._cute_flash_flex_hook_ops: int = 0
        # The kernel's ``fast_math`` setting: the polynomial exp2 packets are
        # approximations and reach the flash surface only under it. Recorded
        # by ``enable_cute_flash_search`` and passed to every flash surface
        # call this spec makes (fragments, resolver, seeds, packet overrides).
        self._cute_flash_fast_math: bool = False
        self._cute_flash_block_size_targets: dict[int, int] = {}
        # The ``HELION_CUTE_FLASH_*`` knob channel captured when the flash
        # surface was enabled (bind time); every flash builder this spec calls
        # reads it instead of the process environment.
        self._cute_flash_env: FlashEnv | None = None
        # Memo for ``flash_fragments_from_facts``: the facts, the two overrides
        # and the target capability. The builder resolves dozens of
        # configs per call and normalization calls it for every candidate,
        # so this cache dominates coverage-design cost.
        self._cute_flash_fragments_cache: dict[
            tuple[FlashSurfaceFacts, str | None, str | None, tuple[int, int] | None],
            dict[str, ConfigSpecFragment],
        ] = {}
        # Memoized ``flash_surface._resolve_cute_flash_pins`` results; reset by
        # ``enable_cute_flash_search``.
        self._cute_flash_pin_resolutions: dict[
            tuple[object, ...], FlashAttentionConfig
        ] = {}
        # Some large attention outputs require the FA4-only TMA epilogue, but
        # odd KV-tile counts and some score plans require the incompatible WS
        # flash topology. Keep that narrow fallback explicit so codegen does
        # not rediscover the unavailable flash path for a 128x128 candidate.
        self.cute_attention_generic_fallback_enabled: bool = False
        self._cute_attention_generic_fallback_block_size_targets: dict[int, int] = {}
        # CuTe flash-attention BACKWARD surface: set when the fused
        # backward-attention detector fires (see cute_flash_bwd.py). Pins the
        # (kv_tile, q_tile) block sizes to the 128x128 flash envelope.
        self.cute_flash_bwd_search_enabled: bool = False
        self._cute_flash_bwd_aux_smem_candidates: tuple[int, ...] = ()
        self._cute_flash_bwd_ds_tmem_allowed: bool = False
        self._cute_flash_bwd_stats_mma_allowed: bool = True
        self._cute_flash_bwd_s_first_allowed: bool = False
        self._cute_flash_bwd_kv_stage_allowed: bool = False
        self._cute_flash_bwd_has_mask: bool = True
        self._cute_flash_bwd_has_hook: bool = True
        self._cute_flash_bwd_additive_bias: bool = True
        self._cute_flash_bwd_block_size_targets: dict[int, int] = {}
        self._cute_flash_bwd_two_cta_allowed: bool = False
        self._cute_flash_bwd_persistent_allowed: bool = True
        self._cute_flash_bwd_table_step_choices: tuple[int, ...] = (0,)
        # The 2-CTA pair kernel's automatic step table (0: no pair kernel).
        self._cute_flash_bwd_two_cta_table_steps: int = 0
        # The FlexAttention backward envelope: opens the mask-form knob.
        self._cute_flash_bwd_flex: bool = False
        self._cute_flash_bwd_tile_groups: tuple[int, ...] = (0,)
        self._cute_flash_bwd_fast_math: bool = False
        # The dense backward's register-MMA row family: the plan facts that
        # legalize its knobs (None off the dense bwd surface).
        self._cute_flash_bwd_row_facts: FlashBwdRowFacts | None = None
        # Each reduction_loops slot, by position, whose entry the override
        # sets to None: its value in the autotuning reference config without
        # the override, which the slot takes where the backend cannot keep
        # it persistent (``mark_override_persistent_reductions``).  A slot
        # whose None stands unchecked (a runtime extent) has no entry.
        self._override_reference_values: dict[int, object] = {}
        # Whether ``warn_override_persistence_refused`` has warned.
        self._override_refusal_warned = False
        # Whether ``warn_wide_persistent_rows_refused`` has warned.
        self._wide_row_refusal_warned = False
        # A ranking that waits until the seeds are used (``defer_compiler_seeds``).
        self._deferred_compiler_seeds: Callable[[], None] | None = None
        self._seeds = CompilerSeeds()
        self._compiler_coverage_groups: tuple[CompilerCoverageGroup, ...] = ()
        self._compiler_coverage_fields: tuple[tuple[str | int, ...], ...] = ()
        self.cute_matmul_min_blocks_search_enabled: bool = False
        self.matmul_facts: list[MatmulFact] = []
        # Whole-kernel composed contraction fact (built for ANY kernel with >=1
        # matmul fact); both matmul front ends read it so workload analysis is
        # independent of which heuristic runs.
        self.kernel_matmul_fact: KernelMatmulFact | None = None
        # The Stage-1 categorizing product the reduction seed + allocator consume.
        self.reduction_kernel_fact: ReductionKernelFact | None = None
        self.matmul_reduction_epilogue_facts: list[MatmulWithReductionEpilogueFact] = []
        self.accumulator_facts: list[AccumulatorFact] = []
        self.pointwise_facts: list[PointwiseElementwiseFact] = []
        self.store_indices: list[int] = []
        self.memory_op_facts: list[MemoryOpFact] = []
        # FlattenLoopSpecs dropped by the vector-model partial-access gate
        # (``update_allow_flattened``); re-registered for PURE pointwise
        # kernels on cute once device-IR analysis proves the fact.
        self.cute_reflatten_candidates: list[FlattenLoopSpec] = []
        # Blocks whose tile.index the kernel reads (``defer_flatten_loop``
        # with ``per_element``): a flattened tile decodes each of their
        # indices from the flat offset.
        self.cute_tile_index_block_ids: set[int] = set()
        with amd_tunable_scope(self._cdna_tunables):
            self.backend_tunable_fragments = self.backend.tunable_fragments()
        # A backend may give a fragment to any of its own surface's keys
        # (built-in or plugin) except Helion's gated generic ones;
        # _surface_key_fragments adds those to the search.
        unknown_tunables = (
            set(self.backend_tunable_fragments)
            - BACKEND_TUNABLE_KEYS
            - self._own_surface_keys()
        )
        if unknown_tunables:
            raise RuntimeError(
                f"Backend {self.backend_name!r} returned unknown tunables: {sorted(unknown_tunables)!r}"
            )
        unsupported = sorted(
            key
            for key in self._surface_key_fragments()
            if not self.supports_config_key(key)
        )
        if unsupported:
            raise RuntimeError(
                f"Backend {self.backend_name!r} gives fragments to its surface keys "
                f"{unsupported!r} but its supports_config_key rejects them here; "
                "return a fragment only for a key it supports (an override must "
                "defer to super() for its surface keys)"
            )

    def rollable_reduction_block_ids(self) -> set[int]:
        """Axes that may roll, without changing legacy reduction-loop slots."""
        return {
            spec.block_id
            for spec in self.reduction_loops
            if spec.persistent_reason is None
        }

    def reduced_block_ids(self) -> frozenset[int]:
        """The blocks that some reduction of the kernel reduces, as
        ``TileStrategyDispatch.reduced_block_ids`` finds them for the code.  A
        full slice that is only copied is in ``reduction_block_ids`` and not
        here."""
        fact = self.reduction_kernel_fact
        return frozenset(r.block_id for r in fact.reductions) if fact else frozenset()

    @property
    def cute_tile_loop_paths(self) -> tuple[TileLoopPath, ...]:
        """The CuTe tile loop paths: the keys of
        ``cute_tile_loop_path_reductions``, which records each path's
        reductions."""
        return tuple(self.cute_tile_loop_path_reductions)

    @property
    def compiler_coverage_groups(self) -> tuple[CompilerCoverageGroup, ...]:
        return self._compiler_coverage_groups

    def forget_compiler_coverage_groups(self) -> None:
        """Take back the coverage of seeds that are about to be ranked again."""
        self._compiler_coverage_groups = ()
        self._compiler_coverage_fields = ()

    def register_compiler_coverage_group(self, group: CompilerCoverageGroup) -> None:
        """Register ranked coverage after ordinary facts/defaults/seeds are built.

        Consumers expose and normalize their own optional scalar field. They
        must not change old field domains to make a coverage mode admissible.
        No user config, compiler default or seed is changed by registration.
        """
        for current in self._compiler_coverage_groups:
            if current.mechanism == group.mechanism or current.key == group.key:
                raise ValueError("Duplicate compiler coverage mechanism or field")
        fields = self._flat_fields()
        fragment = fields.get(group.key)
        if not isinstance(fragment, ConfigSpecFragment):
            raise ValueError(f"Unknown or non-scalar coverage field {group.key!r}")
        group.validate_field(fragment)
        group.validate_dependencies(self._compiler_coverage_groups)
        groups = (*self._compiler_coverage_groups, group)
        owned = {entry.key for entry in groups}
        fingerprint = tuple(
            (key, *value.fingerprint()) for key, value in fields.items()
        )
        if self._compiler_coverage_groups and tuple(
            row for row in self._compiler_coverage_fields if row[0] not in owned
        ) != tuple(row for row in fingerprint if row[0] not in owned):
            raise ValueError("Compiler coverage registration changed old field layout")
        self._compiler_coverage_groups = groups
        self._compiler_coverage_fields = fingerprint

    def validate_compiler_coverage_groups(self) -> None:
        """Reject stale domains before constructing an immutable initial view."""
        if not self._compiler_coverage_groups:
            return
        fields = self._flat_fields()
        fingerprint = tuple(
            (key, *value.fingerprint()) for key, value in fields.items()
        )
        if fingerprint != self._compiler_coverage_fields:
            raise ValueError(
                "Config fields changed after compiler coverage registration"
            )
        for index, group in enumerate(self._compiler_coverage_groups):
            fragment = fields[group.key]
            if not isinstance(fragment, ConfigSpecFragment):
                raise ValueError("Compiler coverage requires independent scalar fields")
            group.validate_field(fragment)
            group.validate_dependencies(self._compiler_coverage_groups[:index])

    def _should_keep_epilogue_subtile_for_autotune(self) -> bool:
        if self.epilogue_subtile_autotune_choices is None:
            return False
        return self.tensor_descriptor_supported

    def fix_epilogue_subtile_store_indexing(self, config: dict[str, object]) -> None:
        """Force subtiled store indexing to tensor_descriptor for correctness."""
        if (
            not self.epilogue_subtile_candidate_enabled
            or "epilogue_subtile" not in config
        ):
            return
        indexing = config.get("indexing")
        if isinstance(indexing, list):
            if len(indexing) <= max(self.store_indices, default=-1):
                raise InvalidConfig(
                    f"indexing={indexing!r} has no entry for some of the "
                    "kernel's loads and stores"
                )
            for i in self.store_indices:
                indexing[i] = "tensor_descriptor"

    @staticmethod
    def _infer_epilogue_subtile_k_hint(args: Sequence[object]) -> int:
        def _as_concrete_dim(dim: object) -> int | None:
            return dim if type(dim) is int else None

        tensor_args = [
            arg for arg in args if isinstance(arg, torch.Tensor) and arg.ndim >= 2
        ]
        best = 0
        for lhs, rhs in itertools.combinations(tensor_args, 2):
            candidates: list[int] = []
            lhs_last = _as_concrete_dim(lhs.shape[-1])
            lhs_prev = _as_concrete_dim(lhs.shape[-2])
            rhs_last = _as_concrete_dim(rhs.shape[-1])
            rhs_prev = _as_concrete_dim(rhs.shape[-2])
            if lhs_last is not None and rhs_prev is not None and lhs_last == rhs_prev:
                candidates.append(lhs_last)
            if lhs_prev is not None and rhs_last is not None and lhs_prev == rhs_last:
                candidates.append(lhs_prev)
            if candidates:
                best = max(best, *candidates)
        return best

    def configure_epilogue_subtile_autotune(self, args: Sequence[object]) -> None:
        self.epilogue_subtile_k_hint = self._infer_epilogue_subtile_k_hint(args)
        arch = self.target_device_capability
        if arch is None:
            self.epilogue_subtile_autotune_choices = None
            return

        if arch >= (10, 0):
            arch_enabled = (
                self.epilogue_subtile_candidate_enabled
                and self.tensor_descriptor_supported
            )
        else:
            arch_enabled = False

        enabled = (
            arch_enabled and self.epilogue_subtile_k_hint >= EPILOGUE_SUBTILE_MIN_K_HINT
        )
        if not enabled:
            self.epilogue_subtile_autotune_choices = None
        elif (
            arch >= (10, 0)
            and self.epilogue_subtile_k_hint >= EPILOGUE_SUBTILE_MIN_K_HINT_EXTENDED
        ):
            self.epilogue_subtile_autotune_choices = EPILOGUE_SUBTILE_EXTENDED_CHOICES
        else:
            self.epilogue_subtile_autotune_choices = EPILOGUE_SUBTILE_DEFAULT_CHOICES

    def valid_indexing_types(self) -> tuple[IndexingLiteral, ...]:
        if self.tensor_descriptor_supported:
            return ("pointer", "tensor_descriptor")
        if not self.backend.supports_block_ptr_indexing():
            return ("pointer",)
        return ("pointer", "block_ptr")

    def valid_atomic_indexing_types(self) -> tuple[IndexingLiteral, ...]:
        """Atomic ops only support pointer and tensor_descriptor (no block_ptr)."""
        if self.tensor_descriptor_supported:
            return ("pointer", "tensor_descriptor")
        return ("pointer",)

    def valid_prefetch_indexing_types(self) -> tuple[IndexingLiteral, ...]:
        """Prefetches lower as pointers or as TMA boxes (tensor_descriptor)."""
        return self.valid_atomic_indexing_types()

    def _remove_duplicates(self) -> None:
        self.num_threads._remove_duplicates()
        self.loop_orders._remove_duplicates()
        self.l2_groupings._remove_duplicates()
        self.flatten_loops._remove_duplicates()
        self.range_unroll_factors._remove_duplicates()
        self.range_warp_specialize._remove_duplicates()
        self.range_num_stages._remove_duplicates()
        self.range_multi_buffers._remove_duplicates()
        self.range_flattens._remove_duplicates()
        self.static_ranges._remove_duplicates()

    def defer_flatten_loop(
        self,
        block_id: int,
        *,
        spec: FlattenLoopSpec | None = None,
        per_element: bool = False,
    ) -> None:
        """Drop the flatten_loops choice of ``block_id``'s loop until the
        kernel proves pure pointwise: it waits in ``cute_reflatten_candidates``,
        which CuTe's device-IR analysis offers again for such a kernel
        (``restore_pointwise_flatten_choices``).  ``spec``: the loop's own
        choice, the one that waits (a partial access of the loop); without
        it, every choice that holds the block waits, unless it shares a block
        with one already waiting (the loop or loops that read the block's
        tile.index: the choices of a [bm, bn, bk] loop and a [bm, bn] loop
        would come back both).  ``per_element``: the kernel reads the block's
        tile.index (``cute_tile_index_block_ids``)."""
        if per_element:
            self.cute_tile_index_block_ids.add(block_id)
        waiting = self.cute_reflatten_candidates
        if spec is not None:
            if all(c.block_ids != spec.block_ids for c in waiting):
                waiting.append(spec)
        else:
            for held in self.flatten_loops:
                if block_id in held.block_ids and all(
                    not set(c.block_ids) & set(held.block_ids) for c in waiting
                ):
                    waiting.append(held)
        self.flatten_loops.disable_block_id(block_id)

    def reads_tile_index(self, spec: FlattenLoopSpec) -> bool:
        """Whether the kernel reads the tile.index of a block of ``spec``'s
        loop (``cute_tile_index_block_ids``)."""
        return any(
            block_id in self.cute_tile_index_block_ids for block_id in spec.block_ids
        )

    def pin_reduction_loops(self, block_ids: Collection[int], reason: str) -> None:
        """Pin the reduction_loops slots of ``block_ids`` to None after they were
        registered (``ReductionLoopSpec.persistent_reason``)."""
        for i, spec in enumerate(self.reduction_loops):
            if spec.block_id in block_ids and not spec.pinned:
                spec.persistent_reason = reason
                # An override that keeps the dim persistent has nothing left to do, and
                # no config may roll it to the override's reference value.
                spec.override_persistent = False
                self._override_reference_values.pop(i, None)

    def pin_flatten_loop(self, block_id: int) -> None:
        """Pin the flatten_loops choice of ``block_id``'s loop to False.

        Its slot stays (``FlattenLoopSpec.pinned``).  So does that of a CuTe
        pointwise re-registration candidate (``cute_reflatten_candidates``):
        CuTe re-offers it pinned, so a config saved before the pin still loads.
        """
        for spec in (*self.flatten_loops, *self.cute_reflatten_candidates):
            if block_id in spec.block_ids:
                spec.pinned = True

    def disallow_pid_type(
        self, pid_type: PidTypeLiteral, reason: str | None = None
    ) -> None:
        """Disallow a pid_type from being used in the config.

        ``reason`` explains why the pid_type is unavailable for this kernel; it is
        recorded (first reason wins) and surfaced by the search-space logger. When
        verbose search-space logging is enabled it is also logged live.

        If no choice would remain, raise BackendUnsupported without changing
        the spec. The failed-bind handler still needs a default config.
        """

        remaining = tuple(t for t in self.allowed_pid_types if t != pid_type)
        if not remaining:
            reasons = {**self.disallowed_pid_type_reasons, pid_type: reason}
            details = ", ".join(
                f"{pt} ({reasons[pt]})" if reasons.get(pt) else pt
                for pt in VALID_PID_TYPES
            )
            raise BackendUnsupported(
                self.backend_name, f"any pid_type for this kernel. Ruled out {details}"
            )
        newly_disabled = pid_type in self.allowed_pid_types
        self.disallowed_pid_type_causes.setdefault(pid_type, set()).add(reason)
        if newly_disabled and reason is not None:
            self.disallowed_pid_type_reasons.setdefault(pid_type, reason)
        self.allowed_pid_types = remaining
        if newly_disabled and reason is not None and self.log_restrictions_verbose:
            _live_log_restriction(
                f"pid_type={pid_type!r} disabled", reason, self.log_restrictions_verbose
            )

    def record_restriction(self, feature: str, reason: str | None) -> None:
        """Record a backend's search-space restriction (``restriction_reasons``).

        ``reason`` explains why ``feature`` was narrowed for this kernel; it is
        recorded once (first occurrence wins) and surfaced by the search-space
        logger, and logged live under verbose restriction logging.
        """
        _record_restriction(
            self.restriction_reasons, feature, reason, self.log_restrictions_verbose
        )

    @property
    def tcgen05(self) -> CuteTcgen05Config:
        """The CuTe tcgen05 GEMM facade (``_cute_tcgen05_config``).

        Built in ``__init__`` by ``BackendSearchSurface.new_spec_state``: one
        ``CuteTcgen05Config`` per CuTe spec.  Every other backend's spec stores
        ``None`` in the slot and nothing in core reads it (the per-block thread
        knobs ask ``BackendSearchSurface.pins_thread_knobs``), so the return
        type describes the CuTe case only.  The setter exists for tests that
        install a stand-in.
        """
        return self._cute_tcgen05_config

    @tcgen05.setter
    def tcgen05(self, value: CuteTcgen05Config) -> None:
        self._cute_tcgen05_config = value

    @property
    def flash_facts(self) -> FlashSurfaceFacts:
        """This spec's flash surface facts, built from its ``_cute_flash_*``
        attributes (written by ``enable_cute_flash_search``; tests adjust them
        directly) and the knob channel captured when the surface was enabled.
        """
        assert self._cute_flash_head_dim is not None
        return FlashSurfaceFacts(
            head_dim=self._cute_flash_head_dim,
            num_kv=self._cute_flash_num_kv,
            num_bh=self._cute_flash_num_bh,
            tensor_4d_heads=self._cute_flash_tensor_4d_heads,
            dtype=self._cute_flash_dtype,
            block_size_targets=self._cute_flash_block_size_targets,
            is_causal=self._cute_flash_is_causal,
            has_kv_tile_pruning=self._cute_flash_has_kv_tile_pruning,
            requires_ws_overlap=self._cute_flash_requires_ws_overlap,
            small_biased_candidate=self._cute_flash_small_biased_candidate,
            standard_dense_output=self._cute_flash_standard_dense_output,
            dense_lse_output=self._cute_flash_dense_lse_output,
            standard_causal_output=self._cute_flash_standard_causal_output,
            tmem_rowmax_compatible=self._cute_flash_tmem_rowmax_compatible,
            causal_resident_compatible=self._cute_flash_causal_resident_compatible,
            output_requires_tma=self._cute_flash_output_requires_tma,
            supports_tensor_4d_tma=self._cute_flash_supports_tensor_4d_tma,
            has_row_epilogue=self._cute_flash_has_row_epilogue,
            plain_row_body=self._cute_flash_plain_row_body,
            has_score_modifiers=self._cute_flash_has_score_modifiers,
            score_modifier_kinds=self._cute_flash_score_modifier_kinds,
            device_sm_count=self._cute_flash_device_sm_count,
            head_dim_v=self._cute_flash_head_dim_v,
            kv_group=self._cute_flash_kv_group,
            fast_math=self._cute_flash_fast_math,
            has_list_walk=self._cute_flash_has_list_walk,
            flex_has_score_region=self._cute_flash_flex_has_score_region,
            flex_has_mask_region=self._cute_flash_flex_has_mask_region,
            flex_trivial_walk=self._cute_flash_flex_trivial_walk,
            q_seq=self._cute_flash_q_seq,
            kv_seq=self._cute_flash_kv_seq,
            flex_aux_smem_candidates=self._cute_flash_flex_aux_smem_candidates,
            flex_prefetch_regs=self._cute_flash_flex_prefetch_regs,
            flex_coalesce_steps=self._cute_flash_flex_coalesce_steps,
            flex_hook_ops=self._cute_flash_flex_hook_ops,
            env=self._cute_flash_env,
        )

    @property
    def flash_env(self) -> FlashEnv | None:
        """The knob channel the flash surface was bound under (None: unbound)."""
        return self._cute_flash_env

    def autotune_seed_configs(self) -> list[helion.Config]:
        """The backend's ordered compiler seeds for this spec's enabled families."""
        return self.search_surface.seed_configs(self)

    def _config_key_support(self) -> tuple[frozenset[str], frozenset[str]]:
        """``VALID_KEYS`` partitioned into (supported, unsupported) keys.

        ``normalize`` asks about every key of every config it sees, and the
        answer depends only on the backend and target.  Tests reassign those
        after construction, so the partition is cached against them.
        """
        state = (
            self.backend,
            self.backend_name,
            self.device,
            self.target_device_capability,
            self._cdna_tunables,
            registry_generation(),
        )
        cached = self._config_key_support_cache
        if cached is None or cached[0] != state:
            keys = valid_keys()
            with amd_tunable_scope(self._cdna_tunables):
                supported = frozenset(
                    key for key in keys if self._supports_config_key_uncached(key)
                )
            cached = (state, supported, keys - supported)
            self._config_key_support_cache = cached
        return cached[1], cached[2]

    def supports_config_key(self, key: str) -> bool:
        if key in valid_keys():
            return key in self._config_key_support()[0]
        return self._supports_config_key_uncached(key)

    def _supports_config_key_uncached(self, key: str) -> bool:
        # Reads only the attributes in ``_config_key_support``'s state tuple;
        # a new dependency here must join that tuple or the cache goes stale.
        if key == "reduction_fusion":
            return self.backend.supports_config_key(key)
        if key == "host_tensor_descriptors":
            return (
                self.device is not None
                and self.device.type == "cuda"
                and self.target_device_capability is not None
                and self.target_device_capability >= (9, 0)
                and self.backend.supports_config_key(key)
            )
        if key == "prefetch_indexing":
            # Prefetches lower only to PTX (``CompileEnvironment.ptx_capability``).
            return (
                self.target_device_capability is not None
                and self.backend.supports_config_key(key)
            )
        if key == "flatten_dot_stores":
            return self.backend.supports_config_key(key) and (
                is_amd_cdna_device(self.device)
            )
        if (
            key == "cross_loop_pipeline"
            and self.device is not None
            and self.device.type != "cuda"
        ):
            return False
        return self.backend.supports_config_key(key)

    def enable_cross_loop_pipeline(
        self, *, choices: tuple[str, ...] = VALID_CROSS_LOOP_PIPELINES
    ) -> None:
        """Expose the compiler-owned cross-loop execution dimension."""
        if not self.supports_config_key("cross_loop_pipeline"):
            raise InvalidConfig(
                f"cross_loop_pipeline is not supported by backend {self.backend_name!r}"
            )
        self.cross_loop_pipeline = EnumFragment(choices)

    @property
    def offers_megakernel(self) -> bool:
        """Whether some config compiles this kernel as a megakernel: it has
        cross-loop dependencies and its backend lowers a pipeline other than
        root barriers between separate phases."""
        fragment = self.cross_loop_pipeline
        # "companion" joins two roots in one launch without the megakernel's
        # task schedule (and its timeline).
        return fragment is not None and any(
            choice not in ("barrier", "companion") for choice in fragment.choices
        )

    @property
    def cute_l2_evict_last_store_policy_supported(self) -> bool:
        """Whether the fixed store-policy descriptor is valid for this target."""

        return self.search_surface.l2_evict_last_store_policy_supported(self)

    @property
    def cute_materialized_schedule_choices(self) -> tuple[str, ...]:
        choices = ("off", "warp_rows2")
        if self.cute_row_matrix_transport_available:
            return (*choices, "warp_rows2_matrix")
        return choices

    @property
    def cute_simt_mma_enabled(self) -> bool:
        """Whether the exact fp32 SIMT GEMM (``cute_simt_mma``) has a target.

        fp32 contractions under ``dot_precision="tf32"`` belong to the tensor
        cores; the knob exists only when the kernel's precision keeps them
        exact (``cute_fp32_dot_exact``, recorded by DeviceIR).
        """
        return self.cute_fp32_dot_exact and any(
            fact.lhs_dtype == torch.float32 and fact.rhs_dtype == torch.float32
            for fact in self.matmul_facts
        )

    def supported_config_keys(self) -> frozenset[str]:
        return self._config_key_support()[0]

    def _default_num_stages(self) -> int:
        return DEFAULT_NUM_STAGES

    def _num_stages_fragment(self) -> ConfigSpecFragment:
        if self.backend_name == "tileir":
            # 0 emits no latency hint; 1 to 10 become the latency hint. The
            # first choice is the default. 0 is not the default: without the
            # hint a load may move past a store through an aliasing argument,
            # which TileIR does not order.
            default = self._default_num_stages()
            return EnumFragment(
                choices=(default, *(s for s in range(11) if s != default))
            )
        if self._cdna_tunables:
            return IntegerFragment(1, 4, self._default_num_stages())
        if self.backend_name == "metal":
            return IntegerFragment(1, 1, 1)
        return IntegerFragment(1, 8, self._default_num_stages())

    def unsupported_config_keys(self, config: Mapping[str, object]) -> list[str]:
        return sorted(self._config_key_support()[1].intersection(config))

    def is_supported_config(self, config: Mapping[str, object]) -> bool:
        return not self.unsupported_config_keys(config)

    @staticmethod
    def _config_from_requested_values(values: dict[str, object]) -> helion.Config:
        return helion.Config(**values)  # pyrefly: ignore[bad-argument-type]

    def normalized_config(
        self,
        config: helion.Config | Mapping[str, object],
        *,
        _cute_register_tiles: bool = True,
        _override_persistence: bool = True,
        _wide_persistent_rows: bool = True,
        _rows_inside_lanes: bool = True,
    ) -> helion.Config:
        """Return a normalized copy without mutating the requested config."""
        values = config.config if isinstance(config, helion.Config) else config
        copied_values = {
            key: _copy_config_structure(value) for key, value in values.items()
        }
        normalized = self._config_from_requested_values(copied_values)
        self.normalize(
            normalized,
            _cute_register_tiles=_cute_register_tiles,
            _override_persistence=_override_persistence,
            _wide_persistent_rows=_wide_persistent_rows,
            _rows_inside_lanes=_rows_inside_lanes,
        )
        return normalized

    def _normalize_amd_mfma(
        self, config: dict[str, object], *, fix_invalid: bool
    ) -> None:
        if (
            config.get("matrix_instr_nonkdim") != 32
            or self.backend_name != "triton"
            or torch.version.hip is None
            or not (3, 4) <= get_triton_version().release < (3, 8)
        ):
            return
        properties = torch.cuda.get_device_properties(self.device)
        arch = properties.gcnArchName  # pyrefly: ignore [missing-attribute]
        if amd_base_arch(arch) != "gfx950":
            return

        block_sizes = cast("list[int]", config["block_sizes"])
        for fact in self.matmul_facts:
            n = (
                self.block_sizes.config_get(block_sizes, fact.n_block_id, fact.static_n)
                if fact.n_block_id is not None
                else fact.static_n
            )
            if n is None or n >= 16:
                continue
            # Triton 3.4-3.7 lack triton-lang/triton#10305 (fixed in 3.8):
            # MFMA32's wide-store epilogue corrupts the compiler heap for N < 16.
            # Automatic instruction selection avoids that layout.
            if fix_invalid:
                config["matrix_instr_nonkdim"] = 0
                return
            raise InvalidConfig(
                "matrix_instr_nonkdim=32 with a matmul N tile smaller than 16 "
                "can crash Triton 3.4-3.7 on gfx950; use matrix_instr_nonkdim=0 "
                "or 16, or an N tile of at least 16"
            )

    def _hold_registered_sizes(self, config: dict[str, Any]) -> bool:
        """Give each block the one size that the kernel registered for it
        (``BlockSizeSpec.only_size``), and fit the thread count of a shorter block.
        Then no tile keeps a warp of its own for its loads (``range_warp_specializes``).
        Whether a block got another size than the config named.  The backend checks the
        config after this, as its other options can depend on both."""
        block_sizes = config.get("block_sizes")
        if not isinstance(block_sizes, list):
            return False
        config["block_sizes"] = block_sizes = list(block_sizes)
        # The size that the config named and the one that it gets, by block id
        held: dict[int, tuple[int, int]] = {}
        for i, (spec, named) in enumerate(
            zip(self.block_sizes, block_sizes, strict=False)
        ):
            if spec.only_size is None or spec.structural_pin is not None:
                continue
            size = max(spec.only_size, spec.min_size)
            if named is not None and named != size:
                block_sizes[i] = size
                held[spec.block_id] = named, size
        return self.refit_changed_blocks(config, held)

    def refit_changed_blocks(
        self,
        config: dict[str, Any],
        held: dict[int, tuple[int, int]],
        *,
        forced_fields: frozenset[str] = frozenset(),
    ) -> bool:
        # Fit warp specialization and thread counts to changed block sizes.
        specialized = config.get("range_warp_specializes")
        if (
            held
            and isinstance(specialized, list)
            and "range_warp_specializes" not in forced_fields
        ):
            # Whether a tile can have a warp of its own for the loads through tensor
            # descriptors, only Triton's compiler knows ("PassManager::run failed").
            config["range_warp_specializes"] = [None] * len(specialized)
        threads = config.get("num_threads")
        if not held or not isinstance(threads, list):
            return bool(held)
        config["num_threads"] = threads = list(threads)
        for i, (spec, count) in enumerate(zip(self.num_threads, threads, strict=False)):
            if spec.block_id not in held or type(count) is not int or count <= 0:
                continue
            named, size = held[spec.block_id]
            if "num_threads" in forced_fields:
                # The backend knows which dimensions flatten together.
                # Their product can be divisible where this block is not.
                continue
            # 64 elements on 32 threads become 32 elements on 16 threads: a thread that
            # had several keeps two, as a reduction in stages needs a loop over them.
            most = size if count >= named else max(size // 2, 2)
            threads[i] = fit_thread_count(min(count, most), size)
        return True

    def clamp_bounded_block_sizes(self, config: dict[str, Any]) -> None:
        """Clamp inner block sizes that are bounded by an outer block (e.g.
        ``hl.tile(outer.begin, outer.end)``) to the outer's block size in
        ``config``, which the inner extent can never exceed, and fit the
        ``num_threads`` entries of the clamped blocks to their new sizes.  A
        block keeps its minimum and its structural pin, as ``_normalize``
        does: below the minimum it stays at the minimum, wider than its
        extent, and a pinned block stays at its pin.  ``config`` holds
        normalized ``block_sizes`` and ``num_threads``.  A block at or above
        its default's floor (``BlockSizeSpec.default_floor``) stays there, so
        a default keeps its meaning where the search goes below the floor."""
        block_sizes_list = config.get("block_sizes")
        if not isinstance(block_sizes_list, list):
            return
        # The new size of each block the clamp changes, by block id.
        clamped: dict[int, int] = {}
        new_block_sizes = list(block_sizes_list)
        for i, spec in enumerate(self.block_sizes):
            bb = spec.bounded_by_block_id
            minimum = spec.shrink_minimum
            if (
                bb is None
                or minimum is None
                or i >= len(new_block_sizes)
                or new_block_sizes[i] is None
            ):
                continue
            size = new_block_sizes[i]
            if isinstance(size, int) and size >= spec.default_floor:
                minimum = max(minimum, spec.default_floor)
            try:
                outer_index = self.block_sizes.block_id_to_index(bb)
            except KeyError:
                continue
            outer_val = (
                new_block_sizes[outer_index]
                if outer_index < len(new_block_sizes)
                else None
            )
            if (
                isinstance(outer_val, int)
                and isinstance(new_block_sizes[i], int)
                and new_block_sizes[i] > max(outer_val, minimum)
            ):
                new_block_sizes[i] = clamped[spec.block_id] = max(outer_val, minimum)
        if not clamped:
            return
        config["block_sizes"] = new_block_sizes
        num_threads = config.get("num_threads")
        if not isinstance(num_threads, list):
            return
        new_num_threads = list(num_threads)
        # Fit the slots of the clamped blocks, found by block id: the two
        # sequences need not share an order.
        for i, nt_spec in enumerate(self.num_threads):
            if i >= len(new_num_threads):
                break
            num_thread = new_num_threads[i]
            if (
                nt_spec.block_id not in clamped
                or type(num_thread) is not int
                or num_thread <= 0
            ):
                continue
            new_num_threads[i] = fit_thread_count(num_thread, clamped[nt_spec.block_id])
        config["num_threads"] = new_num_threads

    def transport_picks(
        self, config: Mapping[str, object], *, refused: str | None = None
    ) -> list[str]:
        """Each ``cross_loop_transport`` entry's pick under ``config`` without
        the key, where the compiler decides: tagged words, but keyed peer
        counters for a mirror without a Gluon ring to poll it or whose tagged
        words a rule only codegen checks refused (``refused``: the refusal,
        ``CompileEnvironment.tagged_mirrors_refused``; e.g. ring pollers past
        their register floor).  A config that spells the key is honored or
        refused (``_normalize_transport``, ``TaggedRefusal``)."""
        ring = ring_depth(config, self.backend_name) > 0
        return [
            "counter" if entry.mirror and (refused or not ring) else "tagged"
            for entry in self.cross_loop_transport_entries
        ]

    def _normalize_transport(self, config: dict[str, object], fix: bool) -> None:
        """``cross_loop_transport``: a value per entry, from the entry's own
        choices (``TransportEntry.choices``).  A config without the key takes
        each entry's rule pick (``transport_picks``) and keeps no key (the
        default config's case); a config with it keeps exactly its values.  A
        value the entries refuse together refuses the config, or under ``fix`` (a
        search's config) takes the offending entries' picks: a mirror's
        tagged words need a ring; the mailboxes left in band keep the in-band
        rules (``tile_dependency.inband_rules``), as all of them do."""
        entries = self.cross_loop_transport_entries
        supported = self.supports_config_key("cross_loop_transport")
        if not (supported and entries):
            requested = config.pop("cross_loop_transport", None)
            # A request a kernel without entries cannot honor refuses.
            if supported and requested:
                raise InvalidConfig(
                    f"cross_loop_transport={requested!r}: this kernel has no "
                    "transport entry"
                )
            return
        ring = ring_depth(config, self.backend_name) > 0
        picks = self.transport_picks(config)
        values = config.get("cross_loop_transport")
        if values is None:
            # Absent: the compiler picks (``transport_picks``); a rule only
            # codegen checks may still refuse its tagged mirrors, which then
            # take keyed peer counters (``GluonRegeneration``).
            return
        if not isinstance(values, (list, tuple)) or len(values) != len(entries):
            if not fix:
                raise InvalidConfig(
                    f"cross_loop_transport must list one value per entry "
                    f"(expected {len(entries)}, got {values!r})"
                )
            values = picks
        values = list(values)

        def refuse(indices: Iterable[int], reason: str) -> None:
            indices = list(indices)
            if not fix:
                names = ", ".join(
                    f"cross_loop_transport[{i}]={values[i]!r} ({entries[i].name})"
                    for i in indices
                )
                raise InvalidConfig(f"{names}: {reason}")
            for i in indices:
                log.debug(
                    "cross_loop_transport[%d] (%s): %r -> %r: %s",
                    *(i, entries[i].name, values[i], picks[i], reason),
                )
                values[i] = picks[i]

        bad = [i for i, v in enumerate(values) if v not in entries[i].choices]
        if bad:
            refuse(bad, "not among its choices")
        mirrored = [
            i for i, e in enumerate(entries) if e.mirror and values[i] != "counter"
        ]
        if mirrored and not ring:
            refuse(mirrored, "a mirror's tagged words need a Gluon ring to poll them")
            mirrored = []
        inband = [
            e
            for e, v in zip(entries, values, strict=True)
            if not e.mirror and v != "counter"
        ]
        polled = set().union(*(e.polled_ranks for e in inband))
        ranks = [e.polled_ranks for e in entries if inband and not e.mirror]
        credit = any(e.credit for e in inband)
        if inband_rules(polled, set().union(*ranks), bool(mirrored), credit):
            refuse(
                [
                    i
                    for i, v in enumerate(values)
                    if not entries[i].mirror and v == "counter"
                ],
                "the mailboxes left in band must poll every rank each launch (R4), "
                "and with a mirror on tagged words one of them in full (T5)",
            )
        config["cross_loop_transport"] = values

    def _normalize_dsmem(self, config: dict[str, object]) -> None:
        """Refuse (``exc.InvalidConfig``) a config whose ``cross_loop_dsmem``
        entries' slabs break a limit of the config alone (clusters of 1 to
        ``MAX_CLUSTER_SIZE``, one size for every entry but local and replicated
        ones, ``MAX_DSMEM_ENTRIES`` entries, ``MAX_CLUSTER_SLAB`` bytes of
        slabs), in candidate order as codegen takes them, or a rule it breaks
        under every config.  A candidate whose slab has no value here
        (``DsmemSlabFacts``) keeps its entry for codegen to check, and to count
        against the later entries' limits."""
        flags = list(cast("list[bool]", config["cross_loop_dsmem"]))
        # Set together from the candidates (``lower_to_device_ir``).
        assert len(self.cross_loop_dsmem_slabs) == len(flags)
        layout = DsmemLayout()
        for index, (enabled, facts) in enumerate(
            zip(flags, self.cross_loop_dsmem_slabs, strict=True)
        ):
            if not enabled:
                continue
            if facts is not None and facts.refusal is not None:
                refusal: str | None = facts.refusal
            elif (slab := None if facts is None else facts.evaluate(config)) is None:
                # Codegen checks its slab; it still takes an entry, and the
                # count's limit needs no slab.
                refusal = None
                if layout.entries >= MAX_DSMEM_ENTRIES:
                    refusal = f"C1: more than {MAX_DSMEM_ENTRIES} entries"
                else:
                    layout.entries += 1
            elif (refusal := layout.refusal(*slab)) is None:
                layout.take(*slab)
            else:
                refusal = f"C1: {refusal}"
            if refusal is not None:
                load = f"{facts.name}: " if facts is not None and facts.name else ""
                raise InvalidConfig(f"cross_loop_dsmem[{index}]: {load}{refusal}")

    def normalize(
        self,
        config: helion.Config | dict[str, object],
        *,
        _fix_invalid: bool = False,
        _cute_register_tiles: bool = True,
        _override_persistence: bool = True,
        _wide_persistent_rows: bool = True,
        _rows_inside_lanes: bool = True,
    ) -> None:
        """Normalize the config to match the block_sizes and validate the config.

        Args:
            config: The config to normalize (modified in place).
            _fix_invalid: If True, silently fix invalid combinations instead of raising
                errors. Used internally during autotuning config generation.
            _cute_register_tiles: If False, a CuTe persistent reduction whose
                threads cannot cover its extent is looped even when the config
                spells out a per-thread register tile
                (``cute_config_forms_register_tile``).  ``generate_ast`` uses
                it to regenerate a kernel whose register tile the lowering
                rejected as the config without the register tile.
            _override_persistence: If False, the reductions that
                ``autotune_config_overrides`` keeps persistent
                (``ReductionLoopSpec.override_persistent``) normalize as
                without the override: the thread budget rolls their None.
                A config that keeping them makes invalid normalizes so too,
                with a warning (``warn_override_persistence_refused``).
            _wide_persistent_rows: If False, a persistent reduction that the
                backend keeps on fewer threads than its elements in a layout
                its threads hold in registers
                (``BackendSearchSurface.keeps_wide_persistent_reduction``:
                CuTe's unrolled masked row and wide vector row) normalizes as
                without that layout: the thread budget rolls its None into
                chunks. On this retry CuTe also counts fixed tile threads
                for a single rollable row that would otherwise stay
                persistent. ``BoundKernel.render_rolled_fallback`` requests
                this normalization after the backend refuses a render.
            _rows_inside_lanes: If False, every persistent reduction that is
                not pinned and has a chunk in the search space normalizes to
                chunks, as the same function requests where the backend
                refuses one inside the lanes of another slice
                (``Backend.refuses_a_row_inside_lanes``).
        """
        if isinstance(config, helion.Config):
            self.normalize(
                config.config,
                _fix_invalid=_fix_invalid,
                _cute_register_tiles=_cute_register_tiles,
                _override_persistence=_override_persistence,
                _wide_persistent_rows=_wide_persistent_rows,
                _rows_inside_lanes=_rows_inside_lanes,
            )
            return
        if not _override_persistence or not any(
            spec.override_persistent for spec in self.reduction_loops
        ):
            self._normalize_values(
                config,
                _fix_invalid=_fix_invalid,
                _cute_register_tiles=_cute_register_tiles,
                _override_persistence=False,
                _wide_persistent_rows=_wide_persistent_rows,
                _rows_inside_lanes=_rows_inside_lanes,
            )
            return
        given = {key: _copy_config_structure(value) for key, value in config.items()}
        try:
            self._normalize_values(
                config,
                _fix_invalid=_fix_invalid,
                _cute_register_tiles=_cute_register_tiles,
                _override_persistence=True,
                _wide_persistent_rows=_wide_persistent_rows,
                _rows_inside_lanes=_rows_inside_lanes,
            )
        except InvalidConfig as refusal:
            # Rolled as without the override, the config may hold; if it does
            # not either, its error is the one it raised before.
            config.clear()
            config.update(given)
            self._normalize_values(
                config,
                _fix_invalid=_fix_invalid,
                _cute_register_tiles=_cute_register_tiles,
                _override_persistence=False,
                _wide_persistent_rows=_wide_persistent_rows,
                _rows_inside_lanes=_rows_inside_lanes,
            )
            self.warn_override_persistence_refused(refusal)

    def _use_own_names(
        self, config: dict[str, object], *, fix_invalid: bool = False
    ) -> None:
        """Rename in ``config`` what it gives by another name of an option:
        ``l2_grouping=4`` is ``l2_groupings=[4]``."""
        # ``cross_loop_schedule`` was the former public name. Accept old configs
        # only at this boundary, then keep ``cross_loop_pipeline`` as the sole
        # internal key.
        if "cross_loop_schedule" in config:
            legacy_value = config.pop("cross_loop_schedule")
            legacy_pipeline = (
                {
                    "barrier": "barrier",
                    "static_pipeline": "static",
                }.get(legacy_value)
                if isinstance(legacy_value, str)
                else None
            )
            if legacy_pipeline is None:
                if not fix_invalid:
                    raise InvalidConfig(
                        "cross_loop_schedule must be one of "
                        "('barrier', 'static_pipeline')"
                    )
            elif "cross_loop_pipeline" not in config:
                config["cross_loop_pipeline"] = legacy_pipeline
            elif config["cross_loop_pipeline"] != legacy_pipeline and not fix_invalid:
                raise InvalidConfig(
                    "cross_loop_schedule and cross_loop_pipeline select "
                    "conflicting execution policies"
                )

        for name in (
            "block_size",
            "loop_order",
            "reduction_loop",
            "l2_grouping",
            "flatten_loop",
            "range_unroll_factor",
            "range_warp_specialize",
            "range_num_stage",
            "range_multi_buffer",
            "range_flatten",
            "static_range",
        ):
            if name in config:
                names = f"{name}s"
                if names in config:
                    raise InvalidConfig(f"Cannot specify both {name} and {names}")
                value = config.pop(name)
                if name == "reduction_loop" and len(self.reduction_loops) > 1:
                    # Apply the same reduction_loop setting to every
                    # reduction dimension so a single scalar value works
                    # when multiple dims can be rolled.
                    config[names] = [value for _ in range(len(self.reduction_loops))]
                else:
                    config[names] = [value]

    def _normalize_values(
        self,
        config: dict[str, object],
        *,
        _fix_invalid: bool,
        _cute_register_tiles: bool,
        _override_persistence: bool,
        _wide_persistent_rows: bool,
        _rows_inside_lanes: bool,
    ) -> None:
        """``normalize`` of a config's values, keeping the reductions the
        override marks persistent where ``_override_persistence``, those
        the backend holds wide in registers where ``_wide_persistent_rows``,
        and those inside the lanes of another slice where
        ``_rows_inside_lanes``."""
        surface = self.search_surface
        surface.normalize_entry(self, config, fix_invalid=_fix_invalid)
        if surface.is_normal(self, config):
            return

        self._use_own_names(config, fix_invalid=_fix_invalid)

        # A config saved before the kernel lost its cross-loop dependencies:
        # its cross_loop_pipeline goes, and cross_loop_tmem_prefetch, whose
        # candidates exist only under the pipeline (the other pipeline keys
        # are dropped where they are normalized).
        if self.cross_loop_pipeline_retired and (
            saved := {
                key: config.pop(key)
                for key in ("cross_loop_pipeline", "cross_loop_tmem_prefetch")
                if key in config and self.supports_config_key(key)
            }
        ):
            log.warning(
                "Ignoring %s: this kernel no longer has cross-loop dependencies "
                "(its prefetch-only roots' loads order no later write)",
                ", ".join(f"{key}={value!r}" for key, value in saved.items()),
            )

        if (
            "cross_loop_pipeline" in config
            and self.cross_loop_pipeline is None
            and self.supports_config_key("cross_loop_pipeline")
        ):
            if _fix_invalid:
                config.pop("cross_loop_pipeline", None)
            else:
                raise InvalidConfig(
                    "cross_loop_pipeline is available only for kernels "
                    "with compiler-inferred cross-loop dependencies"
                )

        surface.normalize_family_gates(self, config, fix_invalid=_fix_invalid)

        if self._amd_tunable_arch is not None and not self._cdna_tunables:
            # A process that queried CDNA first searched the whole CDNA
            # menu even on RDNA. Saved winners and explicit settings look
            # alike. Drop the retired keys before backend validation.
            for name in (
                "matrix_instr_nonkdim",
                "xcd_remap",
                "load_cache_modifiers",
                "store_cache_modifiers",
            ):
                if name in config:
                    log.warning(
                        "Ignoring legacy CDNA option %s on %s",
                        name,
                        self._amd_tunable_arch,
                    )
                    config.pop(name)
        if unsupported := self.unsupported_config_keys(config):
            # Separate backend-specific keys (e.g. AMD tunables, TileIR tunables)
            # from common keys (e.g. num_warps, num_stages, indexing).
            # Backend-specific keys should raise errors; common keys are
            # silently stripped so configs are portable across backends.
            specific_keys = backend_specific_keys()
            backend_specific = [k for k in unsupported if k in specific_keys]
            common = [k for k in unsupported if k not in specific_keys]
            for key in common:
                config.pop(key, None)
            if backend_specific:
                if _fix_invalid:
                    for key in backend_specific:
                        config.pop(key, None)
                else:
                    raise InvalidConfig(
                        f"Unsupported config keys for backend {self.backend_name!r}: {backend_specific}"
                    )
        surface.normalize_knobs(self, config, fix_invalid=_fix_invalid)
        provided_keys = set(config)
        surface.normalize_before_sequences(self, config, fix_invalid=_fix_invalid)

        for name, mapping, flatten in [
            ("block_sizes", self.block_sizes, True),
            ("num_threads", self.num_threads, True),
            ("flatten_loops", self.flatten_loops, True),
            ("l2_groupings", self.l2_groupings, True),
            ("loop_orders", self.loop_orders, False),
            ("reduction_loops", self.reduction_loops, True),
            ("cute_vector_widths", self.cute_vector_widths, True),
            ("cute_lane_layouts", self.cute_lane_layouts, True),
            ("cute_reduction_reloads", self.cute_reduction_reloads, True),
            ("range_unroll_factors", self.range_unroll_factors, True),
            ("range_warp_specializes", self.range_warp_specialize, True),
            ("range_num_stages", self.range_num_stages, True),
            ("range_multi_buffers", self.range_multi_buffers, True),
            ("range_flattens", self.range_flattens, True),
            ("static_ranges", self.static_ranges, True),
            ("cross_loop_tmem_prefetch", self.cross_loop_tmem_prefetch, True),
        ]:
            if not self.supports_config_key(name):
                if name in config:
                    raise InvalidConfig(
                        f"{name} is not supported on backend {self.backend_name!r}"
                    )
                config.pop(name, None)
                continue
            config[name] = mapping._normalize(
                name, config.get(name, ()), flatten=flatten
            )

        def normalize_rest(config: dict[str, object], fix_invalid: bool) -> None:
            self._normalize_with_sequences(
                config,
                provided_keys,
                _fix_invalid=fix_invalid,
                _cute_register_tiles=_cute_register_tiles,
                _override_persistence=_override_persistence,
                _wide_persistent_rows=_wide_persistent_rows,
                _rows_inside_lanes=_rows_inside_lanes,
            )

        def strict(config: dict[str, object]) -> dict[str, object] | None:
            values = {k: _copy_config_structure(v) for k, v in config.items()}
            try:
                normalize_rest(values, False)
            except InvalidConfig:
                return None
            return values

        named = dict(config)
        if self._hold_registered_sizes(config) and not _fix_invalid:
            if (values := strict(config)) is not None:
                config.clear()
                config.update(values)
                return
            # A config that is valid with the size that it named is repaired, as a
            # search repairs its candidates.  It drops the options that this size does
            # not allow::
            #
            #     rows = hl.register_block_size(32, 32)
            #     Config(block_sizes=[64], cute_fragment_compact_rows=True)
            #
            # Compact rows need 64 rows, so this runs 32 rows without them.
            _fix_invalid = strict(named) is not None
        normalize_rest(config, _fix_invalid)

    def _normalize_with_sequences(
        self,
        config: dict[str, object],
        provided_keys: set[str],
        *,
        _fix_invalid: bool,
        _cute_register_tiles: bool,
        _override_persistence: bool,
        _wide_persistent_rows: bool,
        _rows_inside_lanes: bool,
    ) -> None:
        """The rest of ``_normalize_values``, with the sequences normalized."""
        surface = self.search_surface
        surface.normalize_after_sequences(self, config, fix_invalid=_fix_invalid)

        # The sequences are normalized, so each outer block's size for this
        # config is known: clamp the inner blocks it bounds.
        self.clamp_bounded_block_sizes(config)

        if self.supports_config_key("num_threads"):
            num_threads = cast("list[int]", config.get("num_threads", []))
            if all(value == 0 for value in num_threads):
                config.pop("num_threads", None)
        else:
            config.pop("num_threads", None)

        # Cap reduction loops at the backend's max loop chunk, while using the
        # live reduction thread threshold to decide when a persistent reduction
        # must be rolled.  One the override keeps persistent stays so
        # (``ReductionLoopSpec.override_persistent``), and so does one the
        # backend holds in registers past the threshold
        # (``keeps_wide_persistent_reduction``) unless the caller withholds
        # that layout (``_wide_persistent_rows``).
        if self.max_reduction_threads is not None and self.reduction_loops:
            reduction_loops = config.get("reduction_loops", [])
            if isinstance(reduction_loops, list):
                new_loops = list(reduction_loops)
                changed = False
                rollable_ids = self.rollable_reduction_block_ids()
                for i, spec in enumerate(self.reduction_loops):
                    if i >= len(new_loops):
                        break
                    if spec.block_id not in rollable_ids:
                        continue
                    block_threshold, max_chunk = spec._limits(self)
                    if block_threshold is None:
                        continue
                    # A computed wrapper tensor can grow independently of
                    # every input bucket. Prefer a loop following its live
                    # width, up to the backend's thread budget. As for a
                    # wide row, respect a persistent override until a render
                    # refuses it and retries with persistence disabled.
                    if (
                        new_loops[i] is None
                        and spec.runtime_extent
                        and not (_override_persistence and spec.override_persistent)
                    ):
                        new_loops[i] = min(
                            block_threshold, next_power_of_2(max(8, spec.size_hint))
                        )
                        changed = True
                        continue
                    if (
                        new_loops[i] is None
                        and spec.size_hint > block_threshold
                        and not (_override_persistence and spec.override_persistent)
                        and not (
                            _wide_persistent_rows
                            and surface.keeps_wide_persistent_reduction(
                                self, config, spec.block_id
                            )
                        )
                    ):
                        new_loops[i] = min(spec.size_hint, block_threshold)
                        changed = True
                    elif (
                        new_loops[i] is not None
                        and max_chunk is not None
                        and new_loops[i] > max_chunk
                    ):
                        new_loops[i] = surface.reduction_loop_chunk_cap(
                            self, max_chunk, block_threshold
                        )
                        changed = True
                if changed:
                    config["reduction_loops"] = new_loops
        elif self._override_reference_values:
            self._fit_override_persistence_to_tiles(config, keep=_override_persistence)

        surface.normalize_reduction_threads(
            self,
            config,
            fix_invalid=_fix_invalid,
            register_tiles=_cute_register_tiles,
            override_persistence=_override_persistence,
            wide_persistent_rows=_wide_persistent_rows,
            rows_inside_lanes=_rows_inside_lanes,
        )

        # Disable range_* configs for static ranges
        static_range_block_ids = [
            block_id
            for block_id in self.static_ranges.valid_block_ids()
            if self.static_ranges.config_get(
                cast("list[bool]", config.get("static_ranges", [])),
                block_id,
            )
        ]
        if static_range_block_ids:
            for name, mapping in (
                ("range_unroll_factors", self.range_unroll_factors),
                ("range_warp_specializes", self.range_warp_specialize),
                ("range_num_stages", self.range_num_stages),
                ("range_multi_buffers", self.range_multi_buffers),
                ("range_flattens", self.range_flattens),
            ):
                if self.supports_config_key(name):
                    config[name] = mapping._reset_config_to_default(
                        name, config.get(name, ()), block_ids=static_range_block_ids
                    )

        for name in (
            "loop_orders",
            "l2_groupings",
            "flatten_loops",
            "reduction_loops",
            "cute_vector_widths",
            "cute_lane_layouts",
            "cute_reduction_reloads",
            "range_unroll_factors",
            "range_warp_specializes",
            "range_num_stages",
            "range_multi_buffers",
            "range_flattens",
            "static_ranges",
            "cross_loop_tmem_prefetch",
            "cross_loop_dsmem",
            "load_eviction_policies",
            "load_cache_modifiers",
            "store_cache_modifiers",
            "cross_loop_transport",
            "indexing",
            "atomic_indexing",
            "prefetch_indexing",
        ):
            value = config.get(name)
            if name == "load_eviction_policies" and value == "":
                continue
            # A hand-set override only (never searched): all off is no entry.
            if name == "cross_loop_tmem_prefetch" and not any(
                cast("list[int]", value or [])
            ):
                value = None
            if not value:
                config.pop(name, None)

        # Remove unsupported keys before setting defaults
        for name in (
            "num_warps",
            "num_stages",
            "load_eviction_policies",
            "load_cache_modifiers",
            "store_cache_modifiers",
            "cross_loop_dsmem",
            "cross_loop_transport",
            "cross_loop_claim_groups",
            "indexing",
            "atomic_indexing",
            "prefetch_indexing",
            "pallas_load_buffer_count",
            "pallas_worklist_buffer_count",
            "pid_type",
            "num_sm_multiplier",
            "maxnreg",
            "host_tensor_descriptors",
            "reduction_fusion",
        ):
            if not self.supports_config_key(name):
                config.pop(name, None)
        if self.prefetch_indexing.length == 0:
            # No prefetch here can take the box form: the entry is unused.
            config.pop("prefetch_indexing", None)

        if self.supports_config_key("num_warps"):
            num_warps = config.get("num_warps")
            try:
                warps = (
                    DEFAULT_NUM_WARPS
                    if num_warps is None
                    else operator.index(cast("SupportsIndex", num_warps))
                )
            except TypeError:
                warps = 0
            if warps <= 0:
                raise InvalidConfig(
                    f"num_warps must be a positive integer, got {num_warps!r}"
                )
            config["num_warps"] = warps
        if self.supports_config_key("num_stages"):
            config.setdefault("num_stages", self._default_num_stages())
        if self.supports_config_key("host_tensor_descriptors"):
            value = config.setdefault("host_tensor_descriptors", False)
            if type(value) is not bool:
                if _fix_invalid:
                    config["host_tensor_descriptors"] = False
                else:
                    raise InvalidConfig("host_tensor_descriptors must be a bool")
        if self.supports_config_key("reduction_fusion"):
            if self.reduction_fusion_available:
                config.setdefault("reduction_fusion", False)
            if (
                "reduction_fusion" in config
                and type(config["reduction_fusion"]) is not bool
            ):
                if _fix_invalid:
                    config["reduction_fusion"] = False
                else:
                    raise InvalidConfig("reduction_fusion must be a bool")
        if self.supports_config_key("transposed_dot_loads"):
            if self.transposed_dot_loads_available:
                config.setdefault("transposed_dot_loads", False)
            if (
                "transposed_dot_loads" in config
                and type(config["transposed_dot_loads"]) is not bool
            ):
                if _fix_invalid:
                    config["transposed_dot_loads"] = False
                else:
                    raise InvalidConfig("transposed_dot_loads must be a bool")
        if self.supports_config_key("load_eviction_policies"):
            config.setdefault(
                "load_eviction_policies", self.load_eviction_policies.default()
            )
        if (
            self.supports_config_key("load_cache_modifiers")
            and self.load_cache_modifiers.length > 0
        ):
            config.setdefault(
                "load_cache_modifiers", self.load_cache_modifiers.default()
            )
        if (
            self.supports_config_key("store_cache_modifiers")
            and self.store_cache_modifiers.length > 0
        ):
            config.setdefault(
                "store_cache_modifiers", self.store_cache_modifiers.default()
            )
        for key, flags, entry, candidate, valid in (
            (
                "cross_loop_dsmem",
                self.cross_loop_dsmem,
                "one bool per cluster candidate",
                "cluster candidate",
                lambda value: type(value) is bool,
            ),
        ):
            if not (self.supports_config_key(key) and flags.length > 0):
                requested = config.pop(key, None)
                # A request (any value but a list of defaults: "tagged" or
                # False asks for nothing) a kernel without candidates cannot
                # honor refuses the config.
                if (
                    self.supports_config_key(key)
                    and requested is not None
                    and not (
                        isinstance(requested, (list, tuple))
                        and all(value == flags.inner.default() for value in requested)
                    )
                ):
                    raise InvalidConfig(
                        f"{key}={requested!r}: this kernel has no {candidate}"
                    )
                continue
            values = config.setdefault(key, flags.default())
            if (
                not isinstance(values, (list, tuple))
                or len(values) != flags.length
                or not all(map(valid, values))
            ):
                if not _fix_invalid:
                    raise InvalidConfig(
                        f"{key} must be a list of {entry} "
                        f"(expected {flags.length}, got {values!r})"
                    )
                config[key] = flags.default()
            else:
                config[key] = list(values)
        self._normalize_transport(config, _fix_invalid)
        if self.supports_config_key("indexing"):
            config.setdefault("indexing", self.indexing.default())
        if self.supports_config_key("atomic_indexing"):
            config.setdefault("atomic_indexing", self.atomic_indexing.default())
        if (
            self.supports_config_key("prefetch_indexing")
            and self.prefetch_indexing.length > 0
        ):
            config.setdefault("prefetch_indexing", self.prefetch_indexing.default())
        if config.get("host_tensor_descriptors"):
            indexing_values = (config.get("indexing"), config.get("atomic_indexing"))
            uses_tensor_descriptor = any(
                map(indexing_uses_tensor_descriptor, indexing_values)
            )
            if not uses_tensor_descriptor:
                # Host and device materialization are identical when no memory
                # operation selected descriptor indexing. Keep one tune point.
                config["host_tensor_descriptors"] = False
        for key, fragment in self.backend_tunable_fragments.items():
            config.setdefault(key, fragment.default())
        for key, fragment in self.user_defined_tunables.items():
            if key not in config:
                config[key] = fragment.default()
        self._normalize_amd_mfma(config, fix_invalid=_fix_invalid)
        surface.normalize_after_defaults(self, config, fix_invalid=_fix_invalid)
        cross_loop_pipeline_fragment = self.cross_loop_pipeline
        if cross_loop_pipeline_fragment is not None:
            cross_loop_pipeline = config.setdefault(
                "cross_loop_pipeline",
                cross_loop_pipeline_fragment.default(),
            )
            if cross_loop_pipeline not in cross_loop_pipeline_fragment.choices:
                if _fix_invalid:
                    config["cross_loop_pipeline"] = (
                        cross_loop_pipeline_fragment.default()
                    )
                else:
                    raise InvalidConfig(
                        "cross_loop_pipeline must be one of "
                        f"{cross_loop_pipeline_fragment.choices!r}, got "
                        f"{cross_loop_pipeline!r}"
                    )
            if (
                any(
                    entry.scatter and value != "counter"
                    for entry, value in zip(
                        self.cross_loop_transport_entries,
                        cast("list[str]", config.get("cross_loop_transport"))
                        or self.transport_picks(config),
                        strict=True,
                    )
                )
                and config["cross_loop_pipeline"] == "dynamic"
                and not ring_depth(config, self.backend_name)
            ):
                # Guard-skipped tasks mark their inband scatter's done words
                # from each worker's lanes, which static and claimed roots
                # keep; dynamic packets have none.
                if _fix_invalid:
                    config["cross_loop_pipeline"] = "static"
                else:
                    raise InvalidConfig(
                        "inband scatters need cross_loop_pipeline='static', or "
                        "'dynamic' with a ring (claimed roots)"
                    )
            # Only workers that own their tasks carry a dsmem transport
            # (cross_loop_dsmem's C2): the barrier pipeline and dynamic packets
            # (no ring) refuse an enabled entry.
            pipeline = config["cross_loop_pipeline"]
            dsmem = cast("list[bool]", config.get("cross_loop_dsmem") or [])
            if any(dsmem) and (
                pipeline == "barrier"
                or (pipeline == "dynamic" and not ring_depth(config, self.backend_name))
            ):
                reason = f"C2: cross_loop_pipeline={pipeline!r}" + (
                    " without a Gluon ring" if pipeline == "dynamic" else ""
                )
                names = [
                    facts.name if facts is not None else None
                    for facts in self.cross_loop_dsmem_slabs
                ]
                entries = ", ".join(
                    f"cross_loop_dsmem[{index}]"
                    + (
                        f" ({names[index]})"
                        if index < len(names) and names[index]
                        else ""
                    )
                    for index, flag in enumerate(dsmem)
                    if flag
                )
                raise InvalidConfig(f"{entries}: {reason}")
        dsmem = config.get("cross_loop_dsmem")
        if isinstance(dsmem, list) and any(dsmem):
            self._normalize_dsmem(config)
        # ``cross_loop_claim_groups`` (a hand override the search never
        # proposes): consecutive claimed roots claim one ticket stream, a root's
        # keys a wave of claims behind each earlier member it waits on key by
        # key, after the live keys of the others it waits on and, with a dot on
        # the ring, of the roots with one before it
        # (cross_loop_codegen.claim_group_body).  Only claimed dispatch (dynamic
        # workers under a ring) forms groups: elsewhere the key is no entry
        # (and on a ring that falls back at codegen an error, ``finalize_ring``).
        groups = config.get("cross_loop_claim_groups", False)
        if not isinstance(groups, bool):
            if not _fix_invalid:
                raise InvalidConfig(
                    f"cross_loop_claim_groups must be a bool, got {groups!r}"
                )
            groups = False
        if (
            not groups
            or config.get("cross_loop_pipeline") != "dynamic"
            or not ring_depth(config, self.backend_name)
        ):
            config.pop("cross_loop_claim_groups", None)
        surface.normalize_recurrence_families(self, config, fix_invalid=_fix_invalid)
        surface.normalize_pre_pid_type(self, config, fix_invalid=_fix_invalid)
        indirect_modes = (
            self.pallas_indirect_access_modes
            if self.supports_config_key("pallas_indirect_access_mode")
            else ()
        )
        if indirect_modes:
            mode = config.setdefault("pallas_indirect_access_mode", indirect_modes[0])
            if mode not in indirect_modes:
                if _fix_invalid:
                    config["pallas_indirect_access_mode"] = indirect_modes[0]
                else:
                    raise InvalidConfig(
                        "pallas_indirect_access_mode must be one of "
                        f"{indirect_modes!r}, got {mode!r}"
                    )
        else:
            config.pop("pallas_indirect_access_mode", None)
        if self.has_pallas_inner_loops:
            if (
                self.pallas_indirect_dma_requires_fori
                and config.get("pallas_indirect_access_mode") == "dma"
            ):
                loop_type = config.setdefault("pallas_loop_type", "fori_loop")
                if loop_type != "fori_loop":
                    if _fix_invalid:
                        config["pallas_loop_type"] = "fori_loop"
                    else:
                        raise InvalidConfig(
                            "pallas_indirect_access_mode='dma' requires "
                            "pallas_loop_type='fori_loop' for inner-loop gathers"
                        )
            elif self.has_symbolic_or_data_dependent_bounds:
                # "unroll" uses Python range() which can't handle traced bounds.
                # Between the remaining options, prefer "fori_loop": it handles
                # both DMA-aligned and unaligned inner blocks, while
                # "emit_pipeline" fails on unaligned dims.
                config.setdefault("pallas_loop_type", "fori_loop")
            else:
                config.setdefault("pallas_loop_type", VALID_PALLAS_LOOP_TYPES[0])
        use_low_level_scheduler = config.get("pallas_use_low_level_scheduler")
        if use_low_level_scheduler is not None and not isinstance(
            use_low_level_scheduler, bool
        ):
            raise InvalidConfig("pallas_use_low_level_scheduler must be a bool")
        fold_dot_lhs_cast = config.get("pallas_fold_dot_lhs_cast")
        if fold_dot_lhs_cast is not None and not isinstance(fold_dot_lhs_cast, bool):
            raise InvalidConfig("pallas_fold_dot_lhs_cast must be a bool")
        if config.get("pallas_loop_type") == "emit_pipeline":
            group_size = config.get("pallas_emit_pipeline_group_size")
            if group_size is not None and (
                type(group_size) is not int or group_size < 1
            ):
                raise InvalidConfig(
                    "pallas_emit_pipeline_group_size must be a positive integer"
                )
        else:
            config.pop("pallas_emit_pipeline_group_size", None)
        if (
            self.supports_config_key("pallas_load_buffer_count")
            and self.has_pallas_inner_loops
            and config.get("pallas_loop_type") in ("fori_loop", "unroll")
        ):
            values = config.setdefault(
                "pallas_load_buffer_count", self.pallas_load_buffer_count.default()
            )
            expected = self.pallas_load_buffer_count.length
            if (
                not isinstance(values, list)
                or len(values) != expected
                or any(
                    type(value) is not int or value not in (1, 2) for value in values
                )
            ):
                raise InvalidConfig(
                    "pallas_load_buffer_count must be a list containing one "
                    "buffer count (1 or 2) per input tensor "
                    f"(expected {expected}, got {values!r})"
                )
            if expected == 0:
                config.pop("pallas_load_buffer_count")
        else:
            config.pop("pallas_load_buffer_count", None)
        if (
            self.supports_config_key("pallas_worklist_buffer_count")
            and config.get("pallas_worklist_grouping") in (1, 2)
            and "pallas_worklist_buffer_count" in config
        ):
            values = config["pallas_worklist_buffer_count"]
            expected = self.pallas_worklist_buffer_count.length
            if (
                not isinstance(values, list)
                or len(values) != expected
                or any(
                    type(value) is not int or not 2 <= value <= 8 for value in values
                )
            ):
                raise InvalidConfig(
                    "pallas_worklist_buffer_count must be a list containing one "
                    "buffer count (2 to 8) per input tensor "
                    f"(expected {expected}, got {values!r})"
                )
            if expected == 0:
                config.pop("pallas_worklist_buffer_count")
        else:
            config.pop("pallas_worklist_buffer_count", None)
        if (
            self.supports_config_key("pallas_worklist_bucket_rows")
            and config.get("pallas_worklist_grouping") == 1
            and "pallas_worklist_bucket_rows" in config
        ):
            value = config["pallas_worklist_bucket_rows"]
            if type(value) is not int or value < 0:
                raise InvalidConfig(
                    "pallas_worklist_bucket_rows must be a non-negative int "
                    f"(0 for no row buckets), got {value!r}"
                )
        else:
            config.pop("pallas_worklist_bucket_rows", None)
        if (
            self.supports_config_key("pallas_pre_broadcast")
            and self.has_pallas_inner_loops
            and config.get("pallas_loop_type") not in ("fori_loop", "emit_pipeline")
        ):
            # The transform widens loop-carried VMEM scratch, so it only applies
            # to the streaming lowerings.  "unroll" carries values through the
            # jax.lax.fori_loop tuple and allocates no scratch to widen; pin the
            # flag off there so both settings do not autotune as distinct configs.
            config.pop("pallas_pre_broadcast", None)

        if self.supports_config_key("pid_type"):
            if "pid_type" in config:
                if config["pid_type"] not in VALID_PID_TYPES:
                    raise InvalidConfig(
                        f"Invalid value for 'pid_type': {config['pid_type']!r} must be one of {list(VALID_PID_TYPES)!r}"
                    )
            else:
                # ``allowed_pid_types`` is order-preserving and non-empty, so
                # its head is the preferred legal choice even when ``flat``
                # has been disallowed (``hl.barrier()``, forced persistence).
                config["pid_type"] = self.allowed_pid_types[0]

        if self.supports_config_key("xcd_remap"):
            if "xcd_remap" in config:
                if not isinstance(config["xcd_remap"], bool):
                    raise InvalidConfig(
                        f"Invalid value for 'xcd_remap': {config['xcd_remap']!r} must be a bool"
                    )
                if config["xcd_remap"]:
                    pid_type = config.get("pid_type", "flat")
                    if self.num_xcd <= 1:
                        # No-op on single-XCD devices: silently disable rather
                        # than reject (the remap is the identity at NUM_XCDS=1).
                        config["xcd_remap"] = False
                    elif pid_type not in (
                        "flat",
                        "persistent_blocked",
                        "persistent_interleaved",
                    ):
                        # xcd_remap is only defined for flat and the persistent
                        # (blocked / interleaved) PID strategies.
                        if _fix_invalid:
                            config["xcd_remap"] = False
                        else:
                            raise InvalidConfig(
                                "xcd_remap=True requires pid_type in "
                                "{'flat', 'persistent_blocked', 'persistent_interleaved'}"
                            )
                    elif pid_type == "persistent_interleaved":
                        # interleaved remaps each virtual pid, so it needs the
                        # persistent grid stride to be XCD-aligned (this can be
                        # broken by reserved_sms); otherwise a worker spans
                        # multiple XCD regions.  Silently disable (perf no-op).
                        mult = config.get("num_sm_multiplier", 1)
                        if not isinstance(mult, int) or mult < 1:
                            mult = 1
                        if (self.num_sm * mult) % self.num_xcd != 0:
                            config["xcd_remap"] = False
            else:
                config["xcd_remap"] = False
        else:
            config.pop("xcd_remap", None)

        if self.supports_config_key("flatten_dot_stores") and self.has_dot_stores:
            flatten_dot_stores = config.setdefault("flatten_dot_stores", False)
            if not isinstance(flatten_dot_stores, bool):
                raise InvalidConfig(
                    "Invalid value for 'flatten_dot_stores': "
                    f"{flatten_dot_stores!r} must be a bool"
                )
        else:
            # A hint for stores of dot results: a kernel without them (or a
            # target without the knob, under _fix_invalid) ignores it.
            config.pop("flatten_dot_stores", None)

        if (
            self.supports_config_key("reduction_splits")
            and self.reduction_splits
            and all(spec.splittable for spec in self.reduction_splits)
        ):
            splits = self.reduction_splits._normalize(
                "reduction_splits", config.get("reduction_splits", ()), flatten=True
            )
            # No split is the code of a config without the option.
            if all(split == 1 for split in splits):
                config.pop("reduction_splits", None)
            else:
                config["reduction_splits"] = splits
        else:
            # A kernel without the row reduction it splits, a binding whose
            # extents or dtypes it cannot take (or a target without the
            # knob, under _fix_invalid) ignores it.
            config.pop("reduction_splits", None)

        surface.normalize_strategy(self, config, fix_invalid=_fix_invalid)

        if self.supports_config_key("num_sm_multiplier"):
            # The default autotuning domain remains powers of two, while an
            # explicitly selected configuration may use an intermediate worker
            # count when occupancy has a narrow optimum.
            if "num_sm_multiplier" in config:
                val = config["num_sm_multiplier"]
                if (
                    type(val) is not int
                    or val < MIN_NUM_SM_MULTIPLIER
                    or val > MAX_NUM_SM_MULTIPLIER
                ):
                    raise InvalidConfig(
                        f"Invalid value for 'num_sm_multiplier': {val!r} must be an integer between {MIN_NUM_SM_MULTIPLIER} and {MAX_NUM_SM_MULTIPLIER}"
                    )
            else:
                config["num_sm_multiplier"] = self.default_num_sm_multiplier

        # Only validate maxnreg on CUDA devices (not supported on AMD and Intel GPU)
        if self.supports_config_key("maxnreg") and supports_maxnreg():
            if "maxnreg" in config:
                value = config["maxnreg"]
                if value is not None and (
                    type(value) is not int or value < MIN_MAXNREG or value > MAX_MAXNREG
                ):
                    raise InvalidConfig(
                        f"Invalid value for 'maxnreg': {value!r} must be None or an integer between {MIN_MAXNREG} and {MAX_MAXNREG}"
                    )
            else:
                config["maxnreg"] = DEFAULT_MAXNREG

            # Cap maxnreg so that maxnreg * threads_per_block doesn't exceed
            # the register file.  On sm100+ ptxas honours .maxnreg over
            # .reqntid, so an uncapped value causes "out of resource: threads"
            # at load.
            maxnreg = cast("int | None", config.get("maxnreg"))
            num_warps = config.get("num_warps", DEFAULT_NUM_WARPS)
            if maxnreg is not None and isinstance(num_warps, int):
                limit = _regs_per_block() // warps_to_threads(num_warps)
                if maxnreg > limit:
                    if _fix_invalid:
                        valid = [
                            v for v in AUTOTUNED_MAXNREG if v is not None and v <= limit
                        ]
                        if valid:
                            config["maxnreg"] = max(valid)
                        else:
                            config.pop("maxnreg", None)
                    else:
                        raise InvalidConfig(
                            f"maxnreg={maxnreg} exceeds register budget for "
                            f"num_warps={num_warps} (max {limit})"
                        )
        else:
            # Remove maxnreg if not supported
            config.pop("maxnreg", None)

        # Handle num_sm_multiplier and maxnreg for non-persistent pid_types
        # These options only make sense for persistent kernels
        pid_type = config.get("pid_type")
        if pid_type in ("flat", "xyz"):
            # Handle num_sm_multiplier
            num_sm_multiplier = config.get(
                "num_sm_multiplier", self.default_num_sm_multiplier
            )
            if num_sm_multiplier != self.default_num_sm_multiplier:
                if _fix_invalid:
                    # Silently fix during autotuning config generation
                    config.pop("num_sm_multiplier", None)
                else:
                    # Raise error for user-specified invalid combinations
                    raise InvalidConfig(
                        f"num_sm_multiplier={num_sm_multiplier} can only be used with persistent "
                        f"pid_type ('persistent_blocked' or 'persistent_interleaved'), "
                        f"got pid_type={pid_type!r}"
                    )
            else:
                # Remove default value from config
                config.pop("num_sm_multiplier", None)

            # Handle maxnreg - only makes sense for persistent kernels (and only on non-AMD and non-Intel GPU)
            if supports_maxnreg():
                maxnreg = config.get("maxnreg", DEFAULT_MAXNREG)
                if maxnreg != DEFAULT_MAXNREG:
                    if _fix_invalid:
                        # Silently fix during autotuning config generation
                        config.pop("maxnreg", None)
                    else:
                        # Raise error for user-specified invalid combinations
                        raise InvalidConfig(
                            f"maxnreg={maxnreg} can only be used with persistent "
                            f"pid_type ('persistent_blocked' or 'persistent_interleaved'), "
                            f"got pid_type={pid_type!r}"
                        )
                else:
                    # Remove default value from config
                    config.pop("maxnreg", None)

        if "advanced_controls_file" in config:
            value = config.get("advanced_controls_file") or ""
            if not isinstance(value, str):
                raise InvalidConfig(
                    f"advanced_controls_file must be a string path, got {value!r}"
                )
            config["advanced_controls_file"] = value

        if "worker_registers" in config:
            regs = config["worker_registers"]
            if regs is None or (isinstance(regs, (list, tuple)) and not regs):
                config.pop("worker_registers")
            elif not isinstance(regs, (list, tuple)) or not all(
                type(r) is int and MIN_REGISTERS <= r <= MAX_REGISTERS and r % 8 == 0
                for r in regs
            ):
                raise InvalidConfig(
                    "worker_registers must be a list of multiples of 8 in "
                    f"[{MIN_REGISTERS}, {MAX_REGISTERS}] (setmaxnreg's range), "
                    f"got {regs!r}"
                )
            else:
                config["worker_registers"] = list(regs)

        if "epilogue_subtile" in config:
            val = config["epilogue_subtile"]
            # Normalize bool to int for backward compat
            if val is True:
                config["epilogue_subtile"] = 2
            elif not val:
                config.pop("epilogue_subtile", None)
            elif val not in EPILOGUE_SUBTILE_EXTENDED_CHOICES:
                raise InvalidConfig(
                    f"epilogue_subtile must be one of {EPILOGUE_SUBTILE_EXTENDED_CHOICES!r}, got {val!r}"
                )
            elif _fix_invalid and not self._should_keep_epilogue_subtile_for_autotune():
                config.pop("epilogue_subtile", None)
            # Epilogue subtiling is incompatible with flatten_loops because
            # FlattenedTileStrategy does not support offset_var needed by
            # the epilogue store codegen path.
            flatten_loops = config.get("flatten_loops")
            if (
                "epilogue_subtile" in config
                and isinstance(flatten_loops, list)
                and any(flatten_loops)
            ):
                if _fix_invalid:
                    config.pop("epilogue_subtile", None)
                else:
                    raise InvalidConfig(
                        "epilogue_subtile is incompatible with flatten_loops=True"
                    )

        # Set default values for grid indices when pid_type is not persistent
        if pid_type in ("flat", "xyz") and self.grid_block_ids:
            for name, mapping in (
                ("range_unroll_factors", self.range_unroll_factors),
                ("range_warp_specializes", self.range_warp_specialize),
                ("range_num_stages", self.range_num_stages),
                ("range_multi_buffers", self.range_multi_buffers),
                ("range_flattens", self.range_flattens),
            ):
                if not self.supports_config_key(name):
                    continue
                config[name] = mapping._reset_config_to_default(
                    name, config.get(name, ()), block_ids=self.grid_block_ids
                )

        range_warp_specializes = cast(
            "list[bool | None]", config.get("range_warp_specializes", [])
        )

        if range_warp_specializes and any(range_warp_specializes):
            # Only one range_warp_specializes per loop nest, take the first one
            # Prefer warp specialize on outermost loop
            nest_starts = [0]
            if config.get("cross_loop_pipeline") == "static" or ring_depth(
                config, self.backend_name
            ):
                # Static cross-loop roots are sequential loop nests in one kernel;
                # under the ring (which takes the requests in place of Triton)
                # each root's loop nest is one even when dynamic dispatch
                # wraps the roots.
                grid_ids = {*self.grid_block_ids}
                nest_starts = [
                    i
                    for i, spec in enumerate(self.range_warp_specialize)
                    if i == 0 or spec.block_ids[0] in grid_ids
                ]
            nest_stops = [*nest_starts[1:], len(range_warp_specializes)]
            range_unroll_factors = cast(
                "list[int]", config.get("range_unroll_factors", [])
            )
            for start, stop in zip(nest_starts, nest_stops, strict=True):
                nest = range_warp_specializes[start:stop]
                if True not in nest:
                    continue
                first_idx = start + nest.index(True)
                for i in range(first_idx + 1, stop):
                    range_warp_specializes[i] = None
                if range_unroll_factors and range_unroll_factors[first_idx] > 1:
                    range_unroll_factors[first_idx] = 0
                    config["range_unroll_factors"] = range_unroll_factors

        if self.supports_config_key("range_warp_specializes"):
            config["range_warp_specializes"] = range_warp_specializes

        surface.normalize_finalize(
            self, config, fix_invalid=_fix_invalid, provided_keys=provided_keys
        )

        # Allow tunable parameter keys in addition to backend-supported keys.
        unknown_keys = {*config} - valid_keys()
        invalid_keys = (unknown_keys | {*self.unsupported_config_keys(config)}) - {
            *self.user_defined_tunables.keys()
        }
        if invalid_keys:
            raise InvalidConfig(f"Invalid config keys {sorted(invalid_keys)!r}")

    def grid_compute_units(self, *, device: torch.device | None = None) -> int:
        """The target's physical SM or CU count, before reserved_sms.

        Off-device renders and specs for invisible ordinals retain the
        modelled grid budget (separate from the persistent grid size).
        """
        # An external search may create the config spec before resolving
        # the target. Use its explicit ordinal for workload guidance.
        if device is None or (device.type == "cuda" and device.index is None):
            device = self._grid_device
        if (
            device is not None
            and device.type == "cuda"
            and device.index is not None
            and torch.cuda.is_available()
            and device.index < torch.cuda.device_count()
        ):
            return device_num_sm(device)
        return num_compute_units()

    def grid_needs_device_key(self) -> bool:
        """Whether two visible NVIDIA targets can have different floors.

        ROCm already includes CU count in the device key. Check only at
        bind time and avoid a per-call guard on homogeneous machines.
        """
        if (
            not self.grid_block_ids
            or self._grid_device is None
            or self._grid_device.type != "cuda"
            or torch.version.hip is not None
            or not torch.cuda.is_available()
            or (count := torch.cuda.device_count()) <= 1
        ):
            return False
        units = self.grid_compute_units()
        return any(device_num_sm(i) != units for i in range(count))

    def raise_grid_block_minimums(self) -> None:
        """Raise search floors for grid block dimensions based on problem size.

        Very small block sizes produce enormous grids that the autotuner
        wastes time exploring.  This heuristic floors each root grid so its
        program count (the product of its dimensions' block counts) stays
        within a budget derived from the target's SM or CU count.

        The budget is shared across the dimensions of one grid by water
        filling: a dimension that cannot use its even share of the budget
        (``B=4`` in a ``[B, L]`` grid) is left unfloored and hands its unused
        share to the remaining dimensions, so ``L`` may still tile down to 1
        when the whole grid fits the budget.  Each root grid (``KernelGridFact``
        roots, or the fissioned pointwise launches) owns a full budget; with
        no recorded grid topology every grid axis belongs to one grid, the
        legacy rule.

        The raised minimum never exceeds the default block size that
        ``_fragment`` would compute, so memory and shared-memory
        constraints from non-tiled dimensions are respected.
        """
        if not self.grid_block_ids:
            return

        budget = self.grid_compute_units() * GRID_PROGRAMS_PER_COMPUTE_UNIT
        for grid in self._grid_floor_groups():
            specs: list[BlockSizeSpec] = []
            for grid_bid in grid:
                try:
                    spec = self.block_sizes.block_id_lookup(grid_bid)
                except KeyError:
                    continue
                if spec.size_hint > 0:
                    specs.append(spec)
            remaining = float(budget)
            # Smallest dimensions first: they are the ones that may not use
            # their even share, and the surplus flows to the larger ones.
            # Dimensions of one extent take the same share at once, so a
            # symmetric grid floors every axis alike (for a uniform grid this
            # is exactly the legacy per-axis rule, ceil(budget ** (1 / n))).
            ordered = sorted(specs, key=lambda s: s.size_hint)
            index = 0
            while index < len(ordered):
                size = ordered[index].size_hint
                tied = [spec for spec in ordered[index:] if spec.size_hint == size]
                share = remaining ** (1.0 / (len(ordered) - index))
                index += len(tied)
                if size <= share:
                    # The whole dimension fits in its share at block size 1.
                    remaining = max(remaining / size ** len(tied), 1.0)
                    continue
                max_blocks = math.ceil(share)
                remaining = max(remaining / max_blocks ** len(tied), 1.0)
                for spec in tied:
                    default = spec._fragment(self).default_val
                    min_block = min(size // max_blocks, default)
                    if min_block >= 2:
                        min_block = 1 << (min_block.bit_length() - 1)
                        min_block = min(min_block, spec.max_size)
                        raised = assert_integer_power_of_two(
                            max(min_block, spec.autotuner_min)
                        )
                        if raised != spec.autotuner_min:
                            spec.occupancy_floor = (spec.autotuner_min, raised)
                        spec.autotuner_min = raised

    def _grid_floor_groups(self) -> list[tuple[int, ...]]:
        """Root grids for the occupancy floor, each owning a full budget."""
        independent = [
            tuple(grid) for grid in self.cute_pointwise_region_grid_groups if grid
        ]
        covered = {block_id for grid in independent for block_id in grid}
        if self.kernel_grid_fact is not None:
            roots = [
                tuple(block_id for block_id in root if block_id not in covered)
                for root in self.kernel_grid_fact.grid_groups
            ]
            known = covered | {block_id for root in roots for block_id in root}
            # Axes added after the topology was recorded (a promoted output
            # axis) share one grid with every other unassigned axis.
            rest = tuple(b for b in self.grid_block_ids if b not in known)
        else:
            roots = []
            rest = tuple(b for b in self.grid_block_ids if b not in covered)
        return [grid for grid in (*independent, *roots, rest) if grid]

    def create_config_generation(
        self,
        *,
        overrides: Mapping[str, object] | None = None,
        advanced_controls_files: list[str] | None = None,
        process_group_name: str | None = None,
        compiler_coverage_enabled: bool = True,
    ) -> ConfigGeneration:
        from .config_generation import ConfigGeneration

        effective_overrides, family_override = (
            self.search_surface.prepare_config_generation_overrides(self, overrides)
        )
        return ConfigGeneration(
            self,
            overrides=effective_overrides,
            _flash_pipeline_family_override=family_override,
            advanced_controls_files=advanced_controls_files,
            process_group_name=process_group_name,
            compiler_coverage_enabled=compiler_coverage_enabled,
        )

    def flatten_missing_field_default(
        self,
        key: str,
        config: dict[str, object],
    ) -> tuple[bool, object]:
        return self.search_surface.flatten_missing_field_default(self, key, config)

    def prepare_override_normalization(
        self,
        config: dict[str, object],
        overrides: Mapping[str, object],
    ) -> None:
        self.search_surface.prepare_override_normalization(self, config, overrides)

    def search_proposal(
        self,
        config: helion.Config,
        overrides: Mapping[str, object] | StructuralConfig | None = None,
    ) -> tuple[helion.Config, tuple[str, ...]]:
        """``config``, a proposal that reaches a search from outside its
        flat search space, as the search admits it, and the options the
        backend returned to what the search proposes on its own
        (``BackendSearchSurface.repair_search_proposal``). ``overrides``
        are the search's ``autotune_config_overrides``: what its candidates
        hold can depend on them. They are only read here; the search layers
        them over the proposal it gets back, as over every candidate
        (``ConfigGeneration.layer_overrides``).

        A search draws its candidates from its flat fields. A proposal from
        elsewhere, the configs of an LLM's reply, can name any option
        normalization accepts, among them options the backend validates but
        keeps out of its searches. Such an option goes back to the value a
        candidate of the search has and the proposal is normalized again;
        ``InvalidConfig`` rejects one that is not legal without it. Returns
        ``config`` itself where the backend changes nothing, as on every
        backend that keeps the hook's default. A config the user passes to
        the kernel, a cache hit and a seed do not come through here. The
        first two reach no search: the kernel compiles the config as written
        and takes the hit from the cache as saved. A seed is transferred
        onto the flat fields (``ConfigGeneration.flatten``), as is a config
        that an earlier search of the kernel returned. The cached configs of a
        ``from_best_available`` population reach the search as the flat
        configs that their entries hold."""
        options = {
            key: _copy_config_structure(value) for key, value in config.config.items()
        }
        returned = self.search_surface.repair_search_proposal(
            self, options, _override_entries(overrides) or {}
        )
        if not returned:
            return config, ()
        self.normalize(options, _fix_invalid=True)
        return helion.Config.from_dict(options), returned

    def unsearched_config(
        self,
        config: SelectedConfig,
        overrides: Mapping[str, object] | StructuralConfig | None,
    ) -> SelectedConfig | helion.Config:
        """``config`` as the kernel compiles it when it selected the config
        without a search under ``overrides``, its settings'
        ``autotune_config_overrides``: an autotune cache hit, AOT tuning
        data, the default of a kernel that does not autotune.

        Overrides act on a search, so such a config is compiled as it is,
        except for the entries the backend holds every config the kernel
        selects to (``BackendSearchSurface.overrides_without_search``).
        Returns ``config`` itself unless the backend changes it, whatever
        an autotuner handed back (``set_config`` reads a ``Config``, a
        plain dict of its options and a policy envelope alike), and a
        detached ``Config`` then: caches hand out the configs they hold.
        Options equal to the config's change nothing, so a hook that
        answers for its own result with a copy gets ``config`` back too. A
        config the application passes itself is not selected by the kernel
        and does not come through here. Neither does what a kernel
        remembers of its own selections (a bound kernel's compiled config,
        the configs retained for fresh bindings): those were selected under
        the kernel's overrides, and ``Kernel.reset()`` drops them when the
        settings change afterwards.

        The backend's hook is asked only where the backend holds such a
        config to some of the overrides
        (``BackendSearchSurface.overrides_held_without_search``). Where it
        holds none, ``unsearched_overrides_identity`` is ``None`` and the
        config comes back as it is, whatever the hook would return: what
        is generated under that identity is what a kernel without
        overrides generates."""
        entries, held = self._overrides_held_without_search(overrides)
        if not held:
            return config
        options = config.config if isinstance(config, StructuralConfig) else config
        changed = self.search_surface.overrides_without_search(self, options, entries)
        if changed is None or changed == dict(options):
            return config
        detached = {
            key: _copy_config_structure(value) for key, value in changed.items()
        }
        if isinstance(config, (helion.Config, StructuralConfig)):
            return helion.Config.from_dict(detached)
        # A plain dict of options, read as ``set_config`` reads one.
        return helion.Config(**detached)  # pyrefly: ignore[bad-argument-type]

    def unsearched_overrides_identity(
        self, overrides: Mapping[str, object] | StructuralConfig | None
    ) -> str | None:
        """What ``unsearched_config`` reads of ``overrides`` for a config of
        some binding of the kernel
        (``BackendSearchSurface.overrides_held_without_search``), as one
        canonical string; ``None`` where it applies nothing, as on every
        backend that keeps the hook's default.

        Part of the identity of whatever is generated from a config no
        search produced, such as an AOT standalone export. The same for
        every binding of a kernel: it depends on the backend and the
        overrides alone."""
        _, held = self._overrides_held_without_search(overrides)
        if not held:
            return None
        return json.dumps(held, sort_keys=True, default=repr)

    def _overrides_held_without_search(
        self, overrides: Mapping[str, object] | StructuralConfig | None
    ) -> tuple[Mapping[str, object], dict[str, object]]:
        """The options ``overrides`` name, and what the backend holds a
        config no search produced to among them
        (``BackendSearchSurface.overrides_held_without_search``): nothing
        without overrides."""
        entries = _override_entries(overrides)
        if not entries:
            return {}, {}
        return entries, self.search_surface.overrides_held_without_search(entries)

    def effective_overrides(self, overrides: Mapping[str, object]) -> dict[str, object]:
        """``overrides`` (Settings.autotune_config_overrides) as they apply to
        this kernel.  The scalar ``reduction_loop`` becomes the
        ``reduction_loops`` list that normalize() spreads it to, which a
        generated config, holding that list, takes in its place, and so does
        every other name that normalize() reads as an option's.  Entries of
        None past the kernel's reduction_loops slots go: they ask reductions
        without a loop to roll to stay persistent, which they are.  An entry
        of None that no persistent reduction of the backend can hold
        (``mark_override_persistent_reductions``) becomes the slot's value in
        the autotuning reference config, a chunk for a row that wide, so the
        generated configs roll it too."""
        result = dict(overrides)
        # (every config refuses overrides that give an option by both names)
        with contextlib.suppress(InvalidConfig):
            named = dict(overrides)
            self._use_own_names(named)
            result = named
        slots = len(self.reduction_loops)
        loops = result.get("reduction_loops")
        if not isinstance(loops, (list, tuple)):
            return result
        if len(loops) > slots and all(value is None for value in loops[slots:]):
            if not slots:
                del result["reduction_loops"]
                return result
            loops = loops[:slots]
        result["reduction_loops"] = [
            self._override_reference_values[i]
            if value is None
            and i in self._override_reference_values
            and not self.reduction_loops[i].override_persistent
            else value
            for i, value in enumerate(loops)
        ]
        return result

    def mark_override_persistent_reductions(
        self, overrides: Mapping[str, object]
    ) -> None:
        """Mark each rollable reduction_loops slot whose entry ``overrides``
        (Settings.autotune_config_overrides) sets to None
        (``ReductionLoopSpec.override_persistent``), by its position among
        the slots as configs hold them.  The slots past the end of the
        override's list stay unmarked: as in a config, they take their
        defaults.  So does a reduction no persistent reduction of the
        backend can hold: one wider than the reduction threads where its
        persistent reductions cannot walk that far
        (``Backend.walks_wide_persistent_reductions``), or, without a thread
        budget, where a persistent reduction is one tile, one wider than a
        tile (``Backend.max_tensor_numel``), a runtime extent by its size at
        binding.  (A reduction whose tile has no size to check against that
        limit, a runtime extent without
        ``persistent_reduction_numel_constraints`` within the limit at
        binding, where the reference config gives it a chunk, stays unmarked
        too, but keeps the override's None, unchecked, in the configs that
        hold it: the default config is the one without the override.)  Such
        a slot rolls in the generated configs too (``effective_overrides``),
        and a warning says so.  A config that keeping a marked slot makes the backend refuse
        rolls it as before (``normalize``,
        ``BoundKernel.render_rolled_fallback``)."""
        loops = self.effective_overrides(overrides).get("reduction_loops")
        if not isinstance(loops, (list, tuple)):
            return
        max_numel = self.backend.max_tensor_numel
        rolled: list[str] = []
        for i, (spec, value) in enumerate(
            zip(self.reduction_loops, loops, strict=False)
        ):
            if value is not None or spec.persistent_reason is not None:
                continue
            self._override_reference_values[i] = spec._flat_config(
                self, lambda fragment: fragment.default()
            )
            threshold, _ = spec._limits(self)
            if threshold is not None:
                limit = (
                    f"past its {threshold} reduction threads"
                    if spec.size_hint > threshold
                    and not self.backend.walks_wide_persistent_reductions
                    else None
                )
            elif max_numel is None:
                limit = None
            elif spec.size_hint > max_numel:
                limit = f"past the {max_numel} elements of its tile"
            elif (
                self._override_reference_values[i] is not None
                and spec.block_id not in self.persistent_reduction_numel_constraints
            ):
                # Its tile has no size to check against the limit (a runtime
                # extent, which later calls may lengthen or shorten; one past
                # the limit at binding rolls above), where the reference
                # config gives it a chunk: the None stands
                # unchecked in the configs that hold it, as a None does
                # without the override, and the slot stays unmarked, so the
                # default config is the one without the override.
                del self._override_reference_values[i]
                continue
            else:
                limit = None
            if limit is None:
                spec.override_persistent = True
                continue
            rolled.append(f"reduction_loops[{i}] ({spec.size_hint} wide, {limit})")
        if rolled:
            log.warning(
                "The %s backend cannot keep %s persistent as "
                "autotune_config_overrides asks, so these roll into chunks as "
                "without the override",
                self.backend_name,
                ", ".join(rolled),
            )

    def _fit_override_persistence_to_tiles(
        self, config: dict[str, object], *, keep: bool
    ) -> None:
        """On a backend without a reduction-thread budget, where a persistent
        reduction is one tile over its whole padded extent, fit the Nones the
        override gives (``_override_reference_values``) to its tiles: a slot
        no tile holds (unmarked) takes its reference value, in an explicit
        config too, and a marked slot whose tile in ``config`` passes
        ``Backend.max_tensor_numel`` (``persistent_reduction_numel_constraints``)
        refuses the config, which ``normalize`` then retries with ``keep``
        False, rolling the slot to its reference value.  A slot whose
        reference value is None keeps its None, as without the override."""
        loops = config.get("reduction_loops")
        if not isinstance(loops, list):
            return
        block_sizes = cast("list[int]", config.get("block_sizes", []))
        for i, reference in self._override_reference_values.items():
            if i >= len(loops) or loops[i] is not None or reference is None:
                continue
            spec = self.reduction_loops[i]
            if not keep or not spec.override_persistent:
                loops[i] = reference
                continue
            for constraint in self.persistent_reduction_numel_constraints.get(
                spec.block_id, ()
            ):
                if not constraint.check_fn(
                    *(block_sizes[j] for j in constraint.block_indices)
                ):
                    raise InvalidConfig(
                        f"reduction_loops[{i}]=None makes a persistent tile past "
                        f"the {self.backend.max_tensor_numel} elements a tile of "
                        f"the {self.backend_name} backend holds "
                        f"({constraint.expr_str})"
                    )

    def warn_override_persistence_refused(self, refusal: Exception) -> None:
        """Warn, once for this binding, that the backend refused a config
        that keeps the marked reductions persistent (``refusal``), and that
        such a config rolls them as without the override."""
        if self._override_refusal_warned:
            return
        self._override_refusal_warned = True
        lines = str(refusal).strip().splitlines()
        log.warning(
            "The %s backend refused a config that keeps %s persistent as "
            "autotune_config_overrides asks (%s); such a config rolls them "
            "into chunks as without the override",
            self.backend_name,
            ", ".join(
                f"reduction_loops[{i}]"
                for i, spec in enumerate(self.reduction_loops)
                if spec.override_persistent
            ),
            lines[0] if lines else type(refusal).__name__,
        )

    def warn_wide_persistent_rows_refused(
        self, refusal: Exception, slots: Sequence[int]
    ) -> None:
        """Warn once per binding that the refused persistent rows in ``slots``
        rendered in chunks instead. The retry may have dropped a wide
        register layout, counted fixed tile threads beside the row, or taken
        the row out of the lanes of another one.
        """
        if self._wide_row_refusal_warned:
            return
        self._wide_row_refusal_warned = True
        lines = str(refusal).strip().splitlines()
        log.warning(
            "The %s backend refused a config that keeps %s persistent (%s); "
            "such a config rolls them into chunks",
            self.backend_name,
            ", ".join(f"reduction_loops[{i}]" for i in slots),
            lines[0] if lines else type(refusal).__name__,
        )

    def defer_compiler_seeds(self, rank: Callable[[], None]) -> None:
        """Have ``rank`` set the ``seeds`` when they are first used, not now: a
        binding that can wait (``deferred_seed_heuristics``) spends the ranking only
        on a default config or a search."""
        self._deferred_compiler_seeds = rank

    @property
    def seeds(self) -> CompilerSeeds:
        """The compiler seed ranking's fields, ranked first where deferred.
        A deferred ranking that fails, or is interrupted, is forgotten,
        with the fields it had set: later reads hand out no seeds."""
        if (rank := self._deferred_compiler_seeds) is not None:
            self._deferred_compiler_seeds = None  # (the ranking reads its seeds)
            try:
                rank()
            except BaseException:  # (an interrupted ranking as well)
                # (the ranking sets the heuristics' names and a promoted
                # default before its last steps)
                self._seeds = CompilerSeeds()
                raise
        return self._seeds

    def _base_default_config(self) -> helion.Config:
        try:
            config = self.flat_config(lambda x: x.default())
        except InvalidConfig:
            other = self.search_surface.other_reference_config(self)
            if other is None:
                raise
            return other
        # The transports' default is the rule picks, which the key's absence
        # means: merged into another config, the default takes that config's.
        config.config.pop("cross_loop_transport", None)
        self.search_surface.trim_reference_config(self, config)
        self._shrink_for_numel_constraints(config)
        return config

    def autotune_reference_config(self) -> helion.Config:
        """Return the conservative fragment config used as the autotuning
        reference."""
        return self._base_default_config()

    def default_config(self) -> helion.Config:
        """Return the spec default. For execution without tuning a backend
        may select another config in ``Backend.unsearched_default_config``.
        """
        if self.compiler_default_config is None:
            return self.autotune_reference_config()
        return self.promoted_config(self.compiler_default_config)

    def promoted_config(self, seed: helion.Config) -> helion.Config:
        """``seed`` as the config of a kernel that runs without a search."""
        # A promoted seed only specifies the knobs it cares about (e.g. block_sizes); layer it over
        # the full base defaults so every other key — including user register_tunable defaults — is
        # preserved rather than dropped.
        merged = self.promoted_default_values(seed.config)
        loops = merged.get("reduction_loops")
        marked = [spec.override_persistent for spec in self.reduction_loops]
        if isinstance(loops, list) and any(marked):
            # The override's None holds over a chunk the promoted seed gives.
            config = helion.Config.from_dict(
                {
                    **merged,
                    "reduction_loops": [
                        None if keep else value
                        for keep, value in zip(marked, loops, strict=False)
                    ]
                    + loops[len(marked) :],
                }
            )
        else:
            config = helion.Config.from_dict(merged)
        # Then normalize, so a promoted compiler default has the same canonical field set as the
        # ``_base_default_config`` path: without this its ``repr``/equality differs from its own
        # flatten/unflatten round-trip, which breaks callers that key on the config identity
        # (e.g. benchmark result maps).
        self.normalize(config, _fix_invalid=True)
        if any(
            keep and value is not None
            for keep, value in zip(
                marked,
                cast("list[int | None]", config.config.get("reduction_loops", [])),
                strict=False,
            )
        ):
            # The backend refused the override's None, which normalize rolled:
            # the promoted seed's own chunk is the default without the override.
            config = helion.Config.from_dict(merged)
            self.normalize(config, _fix_invalid=True, _override_persistence=False)
        self.search_surface.trim_default_config(self, config)
        self._shrink_for_numel_constraints(config)
        return config

    def promoted_default_values(
        self, promoted: Mapping[str, object]
    ) -> dict[str, object]:
        """The base default with ``promoted`` layered over it, as
        ``default_config`` merges a compiler default: the backend first drops
        the base keys the promoted knobs re-derive
        (``BackendSearchSurface.overlay_promoted_default``)."""
        merged = dict(self.autotune_reference_config().config)
        self.search_surface.overlay_promoted_default(self, merged, promoted)
        merged.update(promoted)
        return merged

    def _shrink_for_numel_constraints(self, config: helion.Config) -> None:
        """Shrink block_sizes in *config* in-place so every tensor numel
        constraint is satisfied.
        """
        block_sizes = config.config.get("block_sizes")
        if (
            not isinstance(block_sizes, list)
            or not block_sizes
            or not self.tensor_numel_constraints
        ):
            return
        shrink_block_sizes_for_numel_constraints(
            self.tensor_numel_constraints,
            block_sizes,
            [self.block_sizes[i].shrink_minimum for i in range(len(block_sizes))],
        )

    def shrink_block_sizes_once(self, config: helion.Config) -> helion.Config | None:
        """Return a copy of *config* with its largest block size halved.

        ``None`` once every block size sits at its minimum, or where
        normalization restores each halved block.  Used to back off a
        config Helion chose itself after the backend compiler rejected it for a
        hardware limit Helion cannot model (scratch space, shared memory,
        register pressure).
        """
        block_sizes = config.config.get("block_sizes")
        if not isinstance(block_sizes, list) or not block_sizes:
            return None
        # Blocks whose halving normalization undoes (a backend's least tile
        # for the config's other keys): the next widest is tried instead.
        restored: set[int] = set()
        while True:
            best_idx = widest_halvable(
                (i, value, self.block_sizes[i].shrink_minimum)
                for i, value in enumerate(block_sizes)
                if isinstance(value, int) and i not in restored
            )
            if best_idx is None:
                return None
            shrunk = [*block_sizes]
            shrunk[best_idx] //= 2
            new_config = self._with_smaller_blocks(config, shrunk)
            if new_config is not None:
                return new_config
            restored.add(best_idx)

    def _with_smaller_blocks(
        self, config: helion.Config, block_sizes: list[object]
    ) -> helion.Config | None:
        """Return a normalized copy of *config* with *block_sizes*, or ``None``
        where normalization restores the sizes that it has."""
        smaller = helion.Config.from_dict({**config.config, "block_sizes": block_sizes})
        self.normalize(smaller, _fix_invalid=True)
        if smaller.config.get("block_sizes") == config.config.get("block_sizes"):
            return None
        return smaller

    def halve_block_sizes(self, config: helion.Config) -> helion.Config | None:
        """Return a copy of *config* with each block size halved that is above
        its minimum, or ``None`` where none is or normalization restores them."""
        block_sizes = config.config.get("block_sizes")
        if not isinstance(block_sizes, list):
            return None
        halved = [
            size // 2
            if isinstance(size, int)
            and (minimum := spec.shrink_minimum) is not None
            and size // 2 >= minimum
            else size
            for size, spec in zip(block_sizes, self.block_sizes, strict=True)
        ]
        return self._with_smaller_blocks(config, halved)

    def iter_search_dimensions(
        self, value_limit: int = 100
    ) -> Iterator[SearchDimensionInfo]:
        """Yield one :class:`SearchDimensionInfo` per tunable field.

        Public entry point for describing the search space. Scalar fragments
        report their own ``cardinality()``/``search_values()``; a
        ``BlockIdSequence`` reports the product of its per-item cardinalities.
        Fields whose sizing depends on ConfigSpec-level state rather than the
        fragment (e.g. ``pid_type``, ``num_stages``) are left to the caller.
        """
        from .block_id_sequence import BlockIdSequence

        for name, field in self._flat_fields().items():
            if isinstance(field, BlockIdSequence):
                yield SearchDimensionInfo(
                    name=name,
                    cardinality=field.cardinality(self),
                    values=None,
                    is_sequence=True,
                    num_items=len(field),
                )
            else:
                yield SearchDimensionInfo(
                    name=name,
                    cardinality=field.cardinality(),
                    values=field.search_values(value_limit),
                    is_sequence=False,
                    num_items=0,
                )

    def _own_surface_keys(self) -> frozenset[str]:
        """Surface config keys the backend may give fragments to: not the gated
        generic keys (e.g. ``xcd_remap``), whose fields Helion builds itself."""
        return self.search_surface.config_keys - _BACKEND_GATED_GENERIC_KEYS

    def _surface_key_fragments(self) -> dict[str, ConfigSpecFragment]:
        """Fragments the backend returns for its own surface's config keys.

        The generic table already holds every ``tunable_fragments`` entry; a
        surface's own ``fields()`` table gets these added, replacing its
        fragment for the same key so the search and ``normalize``'s defaults
        agree."""
        own_keys = self._own_surface_keys()
        return {
            key: fragment
            for key, fragment in self.backend_tunable_fragments.items()
            if key in own_keys
        }

    @property
    def cute_register_lane_rows(self) -> bool:
        """Whether a row may stay in registers on vector lanes: no two memory
        accesses of the kernel can need an order across threads.  The arguments of
        a binding may show that by the elements they share, except where an
        unversioned AOT bundle may hold its code (``unversioned_aot_code``)."""
        return self.cute_accesses_need_no_order or (
            self.cute_accesses_of_views_need_no_order and not self.unversioned_aot_code
        )

    @property
    def unversioned_aot_code(self) -> bool:
        """Whether an unversioned AOT bundle may hold the binding's code: by
        the kernel's default cache (``unversioned_aot_bundle``) or by a cache
        that took the binding later (``unversioned_aot_owner``).  Such a
        bundle launches the code for inputs at any base residue, so a
        lowering that reads an input at an address the binding proved
        aligned, where the configs loaded at any address before, stays out
        of it.  For code generation only: the second flag can turn on under
        a search (``unversioned_aot_owner``)."""
        return self.unversioned_aot_bundle or self.unversioned_aot_owner

    def searches_reduction_splits(self) -> bool:
        """Whether the search offers splits of ``reduction_splits``: the
        kernel has the row reduction it splits and the rows are worth
        splitting (``ReductionSplitSpec.searched``)."""
        return (
            self.supports_config_key("reduction_splits")
            and len(self.reduction_splits) > 0
            and all(spec.searched(self) for spec in self.reduction_splits)
        )

    def _flat_fields(
        self,
    ) -> dict[str, BlockIdSequence[Any] | ConfigSpecFragment]:
        return self._flat_fields_with_flash_family()

    def _flat_fields_with_flash_family(
        self,
        _flash_pipeline_family_override: str | None = None,
    ) -> dict[str, BlockIdSequence[Any] | ConfigSpecFragment]:
        """Return {key: field} for all tunable fields in flat_config() order.

        This is the single source of truth for field ordering.
        """
        surface_fields = self.search_surface.fields(
            self, flash_pipeline_family=_flash_pipeline_family_override
        )
        if surface_fields is not None:
            return {**surface_fields, **self._surface_key_fragments()}
        fields: dict[str, BlockIdSequence[Any] | ConfigSpecFragment] = {
            "block_sizes": self.block_sizes,
        }
        # Only add sequence keys that the backend supports
        fields.update(
            {
                name: seq
                for name, seq in [
                    ("loop_orders", self.loop_orders),
                    ("flatten_loops", self.flatten_loops),
                    ("l2_groupings", self.l2_groupings),
                    ("reduction_loops", self.reduction_loops),
                    ("range_unroll_factors", self.range_unroll_factors),
                    ("range_warp_specializes", self.range_warp_specialize),
                    ("range_num_stages", self.range_num_stages),
                    ("range_multi_buffers", self.range_multi_buffers),
                    ("range_flattens", self.range_flattens),
                    ("static_ranges", self.static_ranges),
                ]
                if self.supports_config_key(name)
            }
        )

        # Scalar fields (ConfigSpecFragment)
        is_tileir = self.backend_name == "tileir"
        if is_tileir:
            num_warps_fragment: ConfigSpecFragment = NumWarpsFragment(
                1, TILEIR_MAX_NUM_WARPS, DEFAULT_NUM_WARPS
            )
        elif self._cdna_tunables or self._legacy_gcn5:
            # These GFX9 APUs lack MFMA but still use 64-thread waves.
            num_warps_fragment = NumWarpsFragment(1, 16, DEFAULT_NUM_WARPS)
        else:
            num_warps_fragment = NumWarpsFragment(1, 32, DEFAULT_NUM_WARPS)
        num_stages_fragment = self._num_stages_fragment()

        if self.supports_config_key("num_warps"):
            fields["num_warps"] = num_warps_fragment
        if self.supports_config_key("num_stages"):
            fields["num_stages"] = num_stages_fragment
        if self.supports_config_key("indexing"):
            fields["indexing"] = self.indexing
        if self.supports_config_key("atomic_indexing"):
            fields["atomic_indexing"] = self.atomic_indexing
        if (
            self.supports_config_key("prefetch_indexing")
            and self.prefetch_indexing.length > 0
        ):
            fields["prefetch_indexing"] = self.prefetch_indexing
        if self.supports_config_key("host_tensor_descriptors") and (
            self.indexing.length > 0 or self.atomic_indexing.length > 0
        ):
            fields["host_tensor_descriptors"] = BooleanFragment()
        if self.reduction_fusion_available and self.supports_config_key(
            "reduction_fusion"
        ):
            fields["reduction_fusion"] = BooleanFragment()
        if self.transposed_dot_loads_available and self.supports_config_key(
            "transposed_dot_loads"
        ):
            fields["transposed_dot_loads"] = BooleanFragment()
        if (
            self.supports_config_key("pallas_load_buffer_count")
            and self.has_pallas_inner_loops
            and self.pallas_load_buffer_count.length > 0
        ):
            fields["pallas_load_buffer_count"] = self.pallas_load_buffer_count
        if (
            self.supports_config_key("pallas_indirect_access_mode")
            and self.pallas_indirect_access_modes
        ):
            fields["pallas_indirect_access_mode"] = EnumFragment(
                choices=self.pallas_indirect_access_modes
            )
        if self.supports_config_key("pid_type"):
            fields["pid_type"] = EnumFragment(self.allowed_pid_types)
        if self.cross_loop_pipeline is not None:
            fields["cross_loop_pipeline"] = self.cross_loop_pipeline
        if self.supports_config_key("xcd_remap") and self.num_xcd > 1:
            fields["xcd_remap"] = BooleanFragment()
        if self.supports_config_key("num_sm_multiplier"):
            fields["num_sm_multiplier"] = PowerOfTwoFragment(
                MIN_NUM_SM_MULTIPLIER,
                self.max_num_sm_multiplier,
                self.default_num_sm_multiplier,
            )
        if self.supports_config_key("load_eviction_policies"):
            fields["load_eviction_policies"] = self.load_eviction_policies
        if (
            self.supports_config_key("load_cache_modifiers")
            and self.load_cache_modifiers.length > 0
        ):
            fields["load_cache_modifiers"] = self.load_cache_modifiers
        if (
            self.supports_config_key("store_cache_modifiers")
            and self.store_cache_modifiers.length > 0
        ):
            fields["store_cache_modifiers"] = self.store_cache_modifiers
        # ``cross_loop_dsmem`` is a hand override the search never proposes:
        # a transport is the author's structural choice, and an entry a rule
        # rejects refuses the config.
        if (
            self.supports_config_key("cross_loop_transport")
            and self.cross_loop_transport.length > 0
        ):
            fields["cross_loop_transport"] = self.cross_loop_transport
        if self.supports_config_key("num_threads"):
            fields["num_threads"] = self.num_threads
        if is_tileir:
            fields["num_ctas"] = self.backend_tunable_fragments["num_ctas"]
            fields["occupancy"] = self.backend_tunable_fragments["occupancy"]
        else:
            fields.update(self.backend_tunable_fragments)
        if self.has_pallas_inner_loops:
            choices = AUTOTUNED_PALLAS_LOOP_TYPES
            if (
                self.pallas_indirect_dma_requires_fori
                and self.pallas_indirect_access_modes == ("dma",)
            ):
                choices = ("fori_loop",)
            elif self.has_symbolic_or_data_dependent_bounds:
                # Exclude "unroll" (uses Python range(), can't handle traced
                # bounds) and put "fori_loop" first: it handles both DMA-aligned
                # and unaligned inner blocks, while "emit_pipeline" fails on
                # unaligned dims.
                # TODO(thcmbs): Also exclude "emit_pipeline" when has_pallas_dma_unaligned
                # is set, to avoid wasted autotuning effort. See PR #1969 review discussion.
                choices = ("fori_loop", "emit_pipeline")
                if self.grid_block_ids:
                    # Owner hl.grid + jagged bounds may be compactable. The full
                    # detector remains authoritative, so residual mismatches are
                    # autotuner-skippable InvalidConfig candidates.
                    choices = (*choices, "unroll")
                    fields["pallas_worklist_grouping"] = EnumFragment(
                        choices=VALID_PALLAS_WORKLIST_GROUPINGS
                    )
                    if self.supports_config_key("pallas_worklist_bucket_rows"):
                        fields["pallas_worklist_bucket_rows"] = EnumFragment(
                            choices=AUTOTUNED_PALLAS_WORKLIST_BUCKET_ROWS
                        )
                    if (
                        self.supports_config_key("pallas_worklist_buffer_count")
                        and self.pallas_worklist_buffer_count.length > 0
                    ):
                        fields["pallas_worklist_buffer_count"] = (
                            self.pallas_worklist_buffer_count
                        )
            fields["pallas_loop_type"] = EnumFragment(choices=choices)
            if self.supports_config_key("pallas_emit_pipeline_group_size"):
                fields["pallas_emit_pipeline_group_size"] = PowerOfTwoFragment(1, 16, 1)
            if self.supports_config_key("pallas_use_low_level_scheduler"):
                fields["pallas_use_low_level_scheduler"] = BooleanFragment()
            if self.supports_config_key("pallas_pre_broadcast"):
                fields["pallas_pre_broadcast"] = BooleanFragment()
            if (
                self.supports_config_key("pallas_fold_dot_lhs_cast")
                and self.pallas_fold_dot_lhs_cast_search_enabled
            ):
                fields["pallas_fold_dot_lhs_cast"] = BooleanFragment()
        # Only include maxnreg on CUDA devices (not supported on AMD and Intel GPU)
        if self.supports_config_key("maxnreg") and supports_maxnreg():
            fields["maxnreg"] = EnumFragment(AUTOTUNED_MAXNREG)
        if self.epilogue_subtile_autotune_choices is not None:
            fields["epilogue_subtile"] = EnumFragment(
                choices=self.epilogue_subtile_autotune_choices
            )
        if self.supports_config_key("flatten_dot_stores") and self.has_dot_stores:
            fields["flatten_dot_stores"] = BooleanFragment()
        if self.supports_config_key("reduction_splits") and self.reduction_splits:
            fields["reduction_splits"] = self.reduction_splits
        fields.update(self.search_surface.extra_fields(self))
        # Add tunable parameters
        fields.update(self.user_defined_tunables)
        return fields

    def structural_fingerprint(
        self, *, advanced_controls_files: list[str] | None = None
    ) -> tuple[tuple[str | int, ...], ...]:
        """Return a hashable structural description of this ConfigSpec's search space.

        Captures field names, sequence lengths, per-item block_ids lengths
        (for PermutationFragment), ListOf inner lengths, and optional ACF slot
        presence.  Two ConfigSpecs with the same fingerprint can safely exchange
        FlatConfig values.
        """
        result: list[tuple[str | int, ...]] = [
            (key, *field.fingerprint()) for key, field in self._flat_fields().items()
        ]
        full_extent_slots = tuple(
            int(item.allow_full_extent) for item in self.reduction_loops
        )
        if any(full_extent_slots):
            # Old flat full-size tokens represented persistent reductions. Do
            # not reinterpret a cached legacy token as an explicit full loop.
            # Version the capability, not the bound extent: autotune_multi must
            # accept the same kernel at power-of-two and neighboring shapes.
            result.append(
                (
                    "reduction_loop_full_extent_encoding_v2",
                    *full_extent_slots,
                )
            )
        acf_fragment = self._advanced_controls_file_fragment(advanced_controls_files)
        if acf_fragment is not None:
            result.append(
                (
                    "advanced_controls_file",
                    *cast("tuple[str, ...]", acf_fragment.choices),
                )
            )
        return tuple(result)

    def structural_fingerprint_hash(
        self, *, advanced_controls_files: list[str] | None = None
    ) -> str:
        """Return a hex-digest SHA-256 hash of the structural fingerprint."""
        return hashlib.sha256(
            repr(
                self.structural_fingerprint(
                    advanced_controls_files=advanced_controls_files
                )
            ).encode("utf-8")
        ).hexdigest()

    def cache_fingerprint_hash(
        self, *, advanced_controls_files: list[str] | None = None
    ) -> str:
        """Return the ConfigSpec identity used by persistent autotune caches.

        Compiler-owned defaults and seeds affect which configs are tried first,
        but are intentionally absent from :meth:`structural_fingerprint`: two
        shapes with different promoted seeds can still share the same flat
        layout during multi-shape autotuning.  Persistent cache reuse is
        different: a result selected under an old compiler seed policy must not
        bypass a newly promoted policy, so include the ordered compiler configs
        in that identity.

        Target lowering policy also affects generated code even when its
        promoted seed is unchanged, so include its stable identity.  Generic
        targets with no compiler default, seed, or user-declared built-in domain
        retain the historical structural hash verbatim. Declared domains affect
        persistent reuse but not the flat layout shared across shapes.

        The seeds the compiler ranks first (``autotuner_lead_seeds``) are
        part of that seed policy: ``HeuristicSearch`` times them before the
        other seeds, so the ordered list is included where it is not empty.
        A spec without lead seeds keeps the key it had.
        """
        structural_hash = self.structural_fingerprint_hash(
            advanced_controls_files=advanced_controls_files
        )
        legacy_hash = self._cache_fingerprint_from_structural_hash(structural_hash)
        policy = coverage_policy(self.compiler_coverage_groups)
        result = (
            legacy_hash
            if policy is None
            else hashlib.sha256(repr((legacy_hash, policy)).encode("utf-8")).hexdigest()
        )
        if self.compiler_seed_overflow_requested and self.compiler_seed_configs:
            result = hashlib.sha256(
                repr((result, "compiler_seed_overflow:v1")).encode("utf-8")
            ).hexdigest()
        if self.autotuner_lead_seeds:
            lead_seeds = tuple(
                _canonical_config(config) for config in self.autotuner_lead_seeds
            )
            result = hashlib.sha256(
                repr((result, "autotuner_lead_seeds:v1", lead_seeds)).encode("utf-8")
            ).hexdigest()
        return result

    def projected_cache_fingerprint_hash(
        self, *, advanced_controls_files: list[str] | None = None
    ) -> str:
        """Identity of the old layout, used only by initial warm-base decoding."""
        owned = frozenset(group.key for group in self.compiler_coverage_groups)
        fingerprint = tuple(
            row
            for row in self.structural_fingerprint(
                advanced_controls_files=advanced_controls_files
            )
            if row[0] not in owned
        )
        structural_hash = hashlib.sha256(repr(fingerprint).encode("utf-8")).hexdigest()
        return self._cache_fingerprint_from_structural_hash(
            structural_hash, excluded_tunables=owned
        )

    def _cache_fingerprint_from_structural_hash(
        self,
        structural_hash: str,
        *,
        excluded_tunables: frozenset[str] = frozenset(),
    ) -> str:
        declared_domains = tuple(
            (
                name,
                type(fragment).__module__,
                type(fragment).__qualname__,
                _fragment_domain_fields(fragment),
            )
            for name, fragment in sorted(self.user_defined_tunables.items())
            if name not in excluded_tunables
            # Enum domains already participate in structural_fingerprint();
            # BooleanFragment has no variable domain. Preserve their old keys.
            and isinstance(fragment, (BaseIntegerFragment, NumThreadsFragment))
        )
        if declared_domains:
            # The projected warm-base layout still decodes these user slots.
            # Both persistent keys must distinguish their declared domains.
            structural_hash = hashlib.sha256(
                repr(
                    (structural_hash, "user_tunable_domains:v1", declared_domains)
                ).encode("utf-8")
            ).hexdigest()
        target_policy_identity = self.search_surface.fingerprint_extra(self)
        if (
            self.compiler_default_config is None
            and not self.compiler_seed_configs
            and target_policy_identity is None
        ):
            return structural_hash

        compiler_config_identity = (
            _canonical_config(self.compiler_default_config),
            tuple(_canonical_config(config) for config in self.compiler_seed_configs),
        )
        return hashlib.sha256(
            repr(
                (
                    structural_hash,
                    compiler_config_identity,
                    target_policy_identity,
                )
            ).encode("utf-8")
        ).hexdigest()

    def _advanced_controls_file_fragment(
        self, advanced_controls_files: list[str] | None
    ) -> EnumFragment | None:
        # Empty list means no autotuning with ACFs.
        if not advanced_controls_files:
            return None
        files = advanced_controls_files
        # When non-empty list is provided then ensure default -O3 is considered.
        if "" not in files:
            files = [*files, ""]
        return EnumFragment(tuple(files))

    def _fields_for_family(
        self, flash_pipeline_family: str | None
    ) -> dict[str, BlockIdSequence[Any] | ConfigSpecFragment]:
        # ``_flat_fields`` stays the polymorphic entry point (``UserConfigSpec``
        # overrides it and tests patch it); a pinned family bypasses it.
        if flash_pipeline_family is None:
            return self._flat_fields()
        return self._flat_fields_with_flash_family(flash_pipeline_family)

    def flat_key_layout(
        self,
        *,
        advanced_controls_files: list[str] | None = None,
        flash_pipeline_family: str | None = None,
    ) -> list[tuple[str, int, bool]]:
        """Return (key_name, num_flat_entries, is_sequence) for each field.

        is_sequence is True for BlockIdSequence keys whose list values
        are spread across individual flat slots.  ``flash_pipeline_family``
        pins the flash family whose fields the layout describes.
        """
        fields = self._fields_for_family(flash_pipeline_family)
        result = [(key, *field._flat_key_info()) for key, field in fields.items()]
        if self._advanced_controls_file_fragment(advanced_controls_files) is not None:
            result.append(("advanced_controls_file", 1, False))
        return result

    def _flat_key_layout_with_flash_family(
        self,
        *,
        advanced_controls_files: list[str] | None,
        flash_pipeline_family: str,
    ) -> list[tuple[str, int, bool]]:
        return self.flat_key_layout(
            advanced_controls_files=advanced_controls_files,
            flash_pipeline_family=flash_pipeline_family,
        )

    def flat_config(
        self,
        fn: Callable[[ConfigSpecFragment], object],
        *,
        advanced_controls_files: list[str] | None = None,
        flash_pipeline_family: str | None = None,
    ) -> helion.Config:
        """Map a flattened version of the config using the given function."""
        return self._flat_config_from_fields(
            fn,
            self._fields_for_family(flash_pipeline_family),
            advanced_controls_files=advanced_controls_files,
        )

    def _flat_config_with_flash_family(
        self,
        fn: Callable[[ConfigSpecFragment], object],
        *,
        advanced_controls_files: list[str] | None,
        flash_pipeline_family: str,
    ) -> helion.Config:
        return self.flat_config(
            fn,
            advanced_controls_files=advanced_controls_files,
            flash_pipeline_family=flash_pipeline_family,
        )

    def _flat_config_from_fields(
        self,
        fn: Callable[[ConfigSpecFragment], object],
        fields: Mapping[str, BlockIdSequence[Any] | ConfigSpecFragment],
        *,
        advanced_controls_files: list[str] | None,
        _fix_invalid: bool = True,
    ) -> helion.Config:
        config: dict[str, Any] = {}
        for key, field in fields.items():
            config[key] = field._flat_config(self, fn)

        self.search_surface.prepare_flat_config(self, config)

        for name in (
            "loop_orders",
            "num_threads",
            "flatten_loops",
            "reduction_loops",
            "l2_groupings",
            "range_unroll_factors",
            "range_warp_specializes",
            "range_num_stages",
            "range_multi_buffers",
            "range_flattens",
            "static_ranges",
            "cross_loop_dsmem",
            "load_eviction_policies",
            "load_cache_modifiers",
            "store_cache_modifiers",
            "cross_loop_transport",
            "indexing",
            "atomic_indexing",
            "prefetch_indexing",
            "pallas_load_buffer_count",
            "pallas_worklist_buffer_count",
        ):
            if not config.get(name):
                config.pop(name, None)
        acf_fragment = self._advanced_controls_file_fragment(advanced_controls_files)
        if acf_fragment is not None:
            config["advanced_controls_file"] = fn(acf_fragment)
        self.normalize(config, _fix_invalid=_fix_invalid)
        return helion.Config(**config)


class LoopOrderSpec(_BlockIdItem):
    def _fragment(self, base: ConfigSpec) -> PermutationFragment:
        return PermutationFragment(len(self.block_ids))

    def _normalize(self, name: str, value: object) -> list[int]:
        if type(value) is not list:
            if not isinstance(value, tuple):
                raise InvalidConfig(f"{name} must be a list, got {value!r}")
            value = [*value]
        length = len(self.block_ids)
        if len(value) != length:
            raise InvalidConfig(f"{name} must be length {length}, got {len(value)}")
        # Indices only (an int, a bool, a numpy integer): an entry of another
        # type is not hashable (a list), or equals an index without being
        # one (1.0).
        try:
            indices = [operator.index(index) for index in value]
        except TypeError:
            indices = []
        if {*indices} != {*range(length)}:
            raise InvalidConfig(f"{name} must be permutation, got {value!r}")
        # The plain ints, which code generation indexes and compares with.
        return indices

    def _fill_missing(self) -> list[int]:
        """Provide a value when not provided by the user."""
        return [*range(len(self.block_ids))]


class L2GroupingSpec(_PowerOfTwoBlockIdItem):
    def _fragment(self, base: ConfigSpec) -> PowerOfTwoFragment:
        return PowerOfTwoFragment(1, 64, 1)

    def _fill_missing(self) -> int:
        return 1


def generic_block_size_default(total_ndim: int, reduction_numel: int) -> int:
    """The default size of each of ``total_ndim`` block sizes beside reduction
    loops whose padded extents multiply to ``reduction_numel``."""
    if total_ndim <= 2 and reduction_numel <= 128:
        return 32
    if total_ndim >= 3 and reduction_numel > 1:
        # With 3+ tiled dimensions and a non-trivial reduction/full-slice
        # dimension, the total tensor numel (default^total_ndim *
        # reduction_numel) grows quickly and can cause Triton JIT
        # compilation to hang or exceed shared memory limits.
        # Compute a default that keeps total numel <= 32768 (safe for
        # 64KB shared memory with 2-byte elements like bf16).
        target = 32768
        per_dim = int((target / reduction_numel) ** (1.0 / total_ndim))
        return max(1, 1 << (per_dim.bit_length() - 1)) if per_dim >= 1 else 1
    if reduction_numel <= 256:
        return 16
    return 1


class BlockSizeSpec(_PowerOfTwoBlockIdItem):
    def __init__(
        self,
        *,
        block_id: int,
        size_hint: int,
        min_size: int = 1,
        max_size: int | None = None,
        bounded_by_block_id: int | None = None,
        data_dependent: bool = False,
    ) -> None:
        super().__init__([block_id])
        self.size_hint = size_hint

        # TODO(shunting): it's a bit conservative since not every block is split
        # for different ranks.
        bounded_hint = size_hint
        if dist.is_initialized():
            world_size = dist.get_world_size()
            bounded_hint = bounded_hint // world_size

        bounded_hint = max(bounded_hint, 1)
        self.min_size: int = min_size
        self.autotuner_min: int = min_size
        # The least block of the default config, which may sit above the
        # search's ``min_size``: a backend that searches a matmul's blocks
        # below ``min_dot_size`` keeps that as the default's floor
        # (``update_default_floor``).
        self.default_floor: int = 1
        # Largest power-of-two block that fits inside the dimension. allow_overshoot
        # may raise max_size above this for matmul dims, but the default block size
        # stays clamped to dim_max_size (see _fragment).
        self.dim_max_size: int = (
            next_power_of_2(bounded_hint) if max_size is None else max_size
        )
        self._max_size: int = self.dim_max_size
        self._max_size_revision: int = 0
        # A search surface may pin the default (non-autotuned) block size while
        # widening the autotuner's range (see ``_fragment``).
        self.default_size: int | None = None
        # The ceiling the kernel declared (``hl.register_block_size`` bounds,
        # ``update_max`` from an MMA shape analysis), independent of the
        # dimension's extent; ``None`` when only the extent caps the search
        # (``update_hint``). Fused surfaces whose tiles overshoot the
        # dimension (ragged flash rows) check their pins against this.
        self.declared_max_size: int | None = None
        # The (min, max) range ``hl.register_block_size`` gave this block size,
        # or None: a search repair that may leave the compiler's own ceilings
        # (an auxiliary kernel's validated tile) still keeps a user's range.
        self.registered_bounds: tuple[int, int] | None = None
        # The one size that the kernel registered, ``hl.register_block_size(32, 32)``
        # (``ConfigSpec._hold_registered_sizes``). ``None`` for a range, and for a block
        # of a matmul, whose search takes larger tiles (``enforce_dot_requirements``).
        self.only_size: int | None = None
        # Outer block_id whose tile extent caps this block's size in normalize().
        self.bounded_by_block_id: int | None = bounded_by_block_id
        # The one block size a fused lowering's envelope admits
        # (``pin_structurally``): the search sees a single point and a
        # provided config's other value is normalized onto it (see
        # ``_normalize``). ``None`` where no surface pinned this block.
        self.structural_pin: int | None = None
        self.structural_pin_reason: str = ""
        # Whether normalizing another value onto the pin warns: not where the
        # compiler's own seeds, written for the unpinned block, are among
        # the configs that name one (``pin_structurally``).
        self.structural_pin_warns: bool = True
        self._structural_pin_warned: set[int] = set()
        # The search floors before and after ``ConfigSpec.raise_grid_block_minimums``
        # raised this block's, ``None`` where it did not
        # (``drop_occupancy_floor``).
        self.occupancy_floor: tuple[int, int] | None = None
        # The longest tile of any config, a provided one included (``cap``);
        # ``None`` where only the search has a ceiling.
        self.cap_size: int | None = None
        self.data_dependent: bool = data_dependent
        # Set by a lowering whose tile overshoots an extent of one (the
        # tcgen05 GEMM's zero-filled MMA tile over a single row): the
        # dimension takes the configured block instead of 1
        # (``LoopSpecBlockSizeSource.from_config``), as every dimension of a
        # backend whose tiles may exceed their extents does.
        self.pads_unit_extent: bool = False
        if self.max_size < self.min_size:
            self.max_size = self.min_size
        assert self.min_size <= self.max_size

    def __repr__(self) -> str:
        fields: list[str] = []
        for field, default in (
            ("block_id", None),
            ("size_hint", None),
            ("min_size", 1),
            ("max_size", next_power_of_2(self.size_hint)),
            ("bounded_by_block_id", None),
        ):
            value = getattr(self, field)
            if value != default:
                fields.append(f"{field}={value!r}")
        return f"BlockSizeSpec({', '.join(fields)})"

    def _normalize(self, name: str, value: object) -> int | None:
        result = super()._normalize(name, value)
        if not isinstance(result, int):
            return result
        pin = self.structural_pin
        if pin is not None and result != pin:
            # A decorator / saved config written for another backend (the
            # examples pin Triton-shaped 64x64 tiles) must not silently pick
            # the scalar lowering: the fused family is the only one the
            # surface offers, so the value is normalized onto its envelope.
            if result not in self._structural_pin_warned:
                self._structural_pin_warned.add(result)
                log.log(
                    logging.WARNING if self.structural_pin_warns else logging.DEBUG,
                    "%s=%d in the provided config is normalized onto %d: "
                    "%s pins this block size",
                    name,
                    result,
                    pin,
                    self.structural_pin_reason,
                )
            return pin
        if result < self.min_size:
            result = self.min_size
        if self.cap_size is not None:
            result = min(result, self.cap_size)
        return result

    def drop_occupancy_floor(self) -> None:
        """Restore the search floor ``ConfigSpec.raise_grid_block_minimums``
        raised, unless another surface has raised it since."""
        if (
            self.occupancy_floor is not None
            and self.autotuner_min == self.occupancy_floor[1]
        ):
            self.autotuner_min = self.occupancy_floor[0]

    def pin_structurally(self, value: int, *, reason: str, warn: bool = True) -> None:
        """Pin this block size to the one value a fused lowering admits.

        The autotuner's range collapses to ``value`` and ``_normalize`` maps
        any other provided value onto it (with a logged warning naming the
        key and ``reason``), so a config pinned by a decorator or loaded from
        a cache written for another backend still reaches the fused family.
        With ``warn`` false the message is logged for debugging only: for a
        pin that the compiler's seeds of the kernel are not written for,
        whose every seed would warn.
        """
        self.autotuner_min = value
        self.max_size = value
        self.structural_pin = value
        self.structural_pin_reason = reason
        self.structural_pin_warns = warn

    @property
    def shrink_minimum(self) -> int | None:
        """The smallest size shrinking may give this block, the one that the kernel
        registered for it if it has one, or ``None`` when it is structurally pinned:
        normalization restores the pinned size, so shrinking makes no progress."""
        if self.structural_pin is not None:
            return None
        return max(self.min_size, self.only_size or 1)

    def update_min(self, value: int) -> None:
        self.min_size = assert_integer_power_of_two(max(value, self.min_size))
        if self.max_size < self.min_size:
            self.max_size = self.min_size

    def update_default_floor(self, value: int) -> None:
        """Keep the default config's block at least *value*, and the search's
        ceiling with it, as ``update_min`` would, without lowering the
        search's floor (``Backend.min_dot_search_size``)."""
        self.default_floor = assert_integer_power_of_two(max(value, self.default_floor))
        if self.max_size < self.default_floor:
            self.max_size = self.default_floor

    @property
    def max_size(self) -> int:
        return self._max_size

    @max_size.setter
    def max_size(self, value: int) -> None:
        # Record even an equal assignment: an independent consumer or explicit
        # user bound may impose the same ceiling as an earlier compiler cap.
        self._max_size = value
        self._max_size_revision += 1

    @property
    def max_size_revision(self) -> int:
        """Mutation token for a compiler-owned ceiling that may later widen."""
        return self._max_size_revision

    def update_max(self, value: int) -> None:
        clamped = max(value, 1)
        self.max_size = assert_integer_power_of_two(min(clamped, self.max_size))
        self.declared_max_size = (
            clamped
            if self.declared_max_size is None
            else min(self.declared_max_size, clamped)
        )

    def cap(self, value: int) -> None:
        """Hold the block size of every config to *value*, a power of two.

        ``update_max`` bounds the search alone, and a provided config may name a
        longer tile.  This is for a block whose loop the compiler ran in ranges of
        *value*: a longer tile would reach into the next range, so it is lowered to
        the range.
        """
        self.update_max(value)
        value = assert_integer_power_of_two(value)
        self.cap_size = value if self.cap_size is None else min(self.cap_size, value)

    def allow_overshoot(self, ceiling: int) -> None:
        """Raise the autotuner search ceiling above the dimension size.

        Used for matmul tile dimensions: a block larger than a small dimension
        (with the extra rows/cols masked off) can map to a more efficient MMA
        tile and run faster. Only the search ceiling grows; the default block
        size stays clamped to the dimension (see _fragment). Dimensions bounded
        by an outer tile extent are left untouched.
        """
        if self.bounded_by_block_id is not None:
            return
        self.max_size = max(self.max_size, next_power_of_2(max(ceiling, 1)))

    def update_hint(self, value: int) -> None:
        """Resolve the dimension's extent: it caps ``max_size`` but is not a
        declared ceiling (see ``declared_max_size``)."""
        self.size_hint = value
        self.max_size = min(self.max_size, next_power_of_2(max(value, 1)))

    def _fragment(self, base: ConfigSpec) -> BlockSizeFragment:
        reduction_numel = _product(
            [next_power_of_2(spec.size_hint) for spec in base.reduction_loops]
        )
        return self._fragment_with_default(
            base,
            base.search_surface.block_size_default(
                base,
                self,
                generic_block_size_default(len(base.block_sizes), reduction_numel),
            ),
        )

    def _fragment_with_default(
        self, base: ConfigSpec, default: int
    ) -> BlockSizeFragment:
        """The fragment around ``default``, the size the search surface gives
        the block, which this fits to the block's bounds."""
        low = min(max(self.min_size, self.autotuner_min), self.max_size)
        # Clamp the default within the dimension so allow_overshoot only widens
        # the autotuner *search*, never the default (non-autotuned) block size.
        # Needed for matmul dims smaller than the heuristic default (e.g. M<16),
        # where the default would otherwise overshoot to a masked tile.
        default = min(default, self.dim_max_size)
        if self.default_size is not None:
            default = self.default_size
        if any(
            self.block_id in group for group in base.cute_pointwise_region_grid_groups
        ):
            # Widen independent pointwise searches without changing the old
            # effective default, which the fragment clamps to its soft floor.
            # Shared axes and hard layout/alignment minima remain unchanged.
            default = max(min(default, self.max_size), low)
            low = min(self.min_size, self.max_size)
        return BlockSizeFragment(
            low,
            self.max_size,
            default,
            default_floor=self.default_floor,
        )


class NumThreadsSpec(_PowerOfTwoBlockIdItem):
    def __init__(self, *, block_id: int, size_hint: int) -> None:
        super().__init__([block_id])
        self.size_hint = size_hint

    def _normalize(self, name: str, value: object) -> int | None:
        # 0 is a valid sentinel meaning "use block_size as thread count"
        if value == 0:
            return 0
        # CuTe SIMT reductions can use any whole number of warps. Keep these
        # values available to explicit seeds even though the random search
        # fragment remains power-of-two for a compact search space.
        if type(value) is int and 32 <= value <= 1024 and value % 32 == 0:
            return value
        return super()._normalize(name, value)

    def _fragment(self, base: ConfigSpec) -> NumThreadsFragment | EnumFragment:
        if base.search_surface.pins_thread_knobs(base, self.block_id):
            return EnumFragment((0,))
        max_threads = min(max(self.size_hint, 1), 1024)
        default = next_power_of_2(max_threads)
        low = base.search_surface.min_search_threads(base, self.block_id)
        if low > 1 and low <= default:
            assert_integer_power_of_two(low)
            all_choices: tuple[object, ...] = (
                0,
                *(1 << e for e in range(default.bit_length())),
            )
            search_choices: tuple[object, ...] = (
                0,
                *(1 << e for e in range(low.bit_length() - 1, default.bit_length())),
            )
            return EnumFragment(all_choices, search_choices=search_choices)
        return NumThreadsFragment(default)

    def _fill_missing(self) -> int:
        return 0


class FlattenLoopSpec(_BlockIdItem):
    # Set by ``ConfigSpec.pin_flatten_loop`` for a loop with an op along one
    # of its tile dims (``pin_unflattened_loops``), which a flattened tile
    # cannot express: the slot stays, so the config shape does not depend on
    # the analysis, but its value is pinned to False.
    pinned: bool = False

    def _fragment(self, base: ConfigSpec) -> BooleanFragment | EnumFragment:
        if self.pinned:
            return EnumFragment((False,))
        return BooleanFragment()

    def _normalize(self, name: str, value: object) -> bool:
        if not isinstance(value, bool):
            raise InvalidConfig(f"{name} must be a boolean, got {value!r}") from None
        return value and not self.pinned

    def _fill_missing(self) -> bool:
        return False


class ReductionLoopSpec(_PowerOfTwoBlockIdItem):
    # Set by ``ConfigSpec.mark_override_persistent_reductions`` for a rollable
    # dim whose entry Settings.autotune_config_overrides sets to None, where
    # the backend can keep it persistent.  The default config holds None for
    # it, and no thread budget rolls a None it holds into chunks
    # (``ConfigSpec.normalize``, the CuTe thread repair,
    # ``TileStrategyDispatch``); a chunk a config gives it loops as before.
    # Unlike ``persistent_reason``, it leaves the slot rollable to the search
    # space, the seeds and the knobs.
    override_persistent: bool = False
    # A host-derived extent that is not recoverable from the cache
    # key can outgrow a layout sized from a single example.
    runtime_extent: bool = False

    def __init__(
        self,
        *,
        block_id: int,
        size_hint: int,
        allow_non_power_of_two: bool = False,
        allow_full_extent: bool = False,
        persistent_reason: str | None = None,
    ) -> None:
        super().__init__([block_id])
        self.size_hint = size_hint
        self.allow_non_power_of_two = allow_non_power_of_two
        self.allow_full_extent = allow_full_extent
        # Why the dim stays persistent, for one that keeps its slot without a
        # loop: an effectful replay, a store or an atomic along the dim that no
        # loop can run, a loop that may compute other values in a kernel whose
        # narrower row rolls (``DeviceIR.rows_beside_wider_ones``), or a dim
        # older versions offered a loop
        # (``DeviceIR.register_rollable_reductions``).  The slot stays, so
        # the configs they saved line up with this version's by position,
        # but its value is pinned to None and the search space leaves it out.
        self.persistent_reason = persistent_reason

    @property
    def pinned(self) -> bool:
        """Whether the slot is pinned to None (``persistent_reason``)."""
        return self.persistent_reason is not None

    def _full_extent_chunk(self) -> int | None:
        # A padded single iteration can preserve vector packets where an exact
        # non-power-of-two chunk leaves too few elements per thread. Keep it
        # distinct from persistent None, just like an exact full-width chunk.
        if (
            self.persistent_reason is None
            and self.allow_full_extent
            and self.size_hint >= 8
        ):
            return next_power_of_2(self.size_hint)
        return None

    def _limits(self, base: ConfigSpec) -> tuple[int | None, int | None]:
        """Persistent thread threshold and rolled chunk limit for this axis."""
        return base.search_surface.reduction_loop_limits(
            base,
            self.block_id,
            base.reduction_loop_force_threshold,
            base.max_reduction_loop,
        )

    def _flat_fragment(self, base: ConfigSpec) -> BlockSizeFragment:
        # Shared by both directions:
        # - unflatten: flat integer -> Config value via _flat_config()
        # - flatten: Config value -> flat integer via _encode_flat_value()
        low = 8  # TODO(jansel): is smaller needed?
        high = next_power_of_2(max(low, self.size_hint))
        if self.persistent_reason is not None:
            # Keep the saved-config slot but remove unsafe chunks from search.
            return BlockSizeFragment(high, high, high)
        default = min(high, 4096)
        # Cap default at the backend's max reduction loop so that
        # large reductions default to looped rather than persistent.
        force_threshold, max_chunk = self._limits(base)
        if max_chunk is not None:
            if force_threshold is not None and self.size_hint > force_threshold:
                default = prev_power_of_2(default, max_chunk)
        if high == self._full_extent_chunk():
            # The full padded chunk now denotes an explicit rolled loop.
            # Reserve the next power of two for None, retaining the old default
            # whenever that default selected a persistent reduction.
            old_high = high
            high *= 2
            if default == old_high:
                default = high
        if self.override_persistent:
            # The override's None is the default too.
            default = high
        return BlockSizeFragment(low, high, default)

    def _fragment(self, base: ConfigSpec) -> BlockSizeFragment:
        # cardinality() reaches items through _fragment; this item's fragment is
        # the flat one, so expose it under both names.
        return self._flat_fragment(base)

    def _flat_config(
        self, base: ConfigSpec, fn: Callable[[ConfigSpecFragment], object]
    ) -> int | None:
        fragment = self._flat_fragment(base)
        low = fragment.low
        high = fragment.high
        value = fn(fragment)
        assert isinstance(value, int)
        if not (low <= value <= high):
            raise InvalidConfig(
                f"Invalid value for reduction loop {low} <= {value} <= {high}"
            )
        if value >= self.size_hint and not (
            value == self._full_extent_chunk()
            or (
                self.allow_non_power_of_two
                and value == self.size_hint
                and value & (value - 1) != 0
            )
        ):
            return None  # max size becomes persistent reduction
        return value

    def _encode_flat_value(self, base: ConfigSpec, value: object) -> object:
        # Encode None ("persistent reduction") so the inverse ``_flat_config``
        # decodes it back to None. The fragment's ``high`` is >= size_hint,
        # and strictly greater when the full extent is an explicit loop.
        # The fragment *default* is
        # capped at max_reduction_loop and can fall below size_hint, which would
        # round-trip None into a slow looped config (e.g. size_hint=32000 ->
        # default 4096 -> reduction_loops=[4096]).
        # The backend may repair search/cache/seed budgets before decoding.
        if self.persistent_reason is not None:
            return self._flat_fragment(base).high
        value = base.search_surface.explicit_reduction_chunk(base, self, value)
        if value is None:
            return self._flat_fragment(base).high
        return value

    def _normalize(self, name: str, value: object) -> int | None:
        if value is None:
            return None
        if (
            self.allow_non_power_of_two
            and type(value) is int
            and value >= 8
            and value <= self.size_hint
            and self.size_hint % value == 0
            and value & (value - 1) != 0
        ):
            # Exact non-power-of-two divisors avoid padding model widths such
            # as 3584 and 7168. They are seeded explicitly; the continuous
            # search fragment remains power-of-two for a compact search space.
            normalized = value
        else:
            normalized = super()._normalize(name, value)
        if self.persistent_reason is not None:
            log.warning(
                "%s=%s uses a persistent reduction instead: %s",
                name,
                normalized,
                self.persistent_reason,
            )
            return None
        # A looped chunk of 1 is degenerate: "hold the whole axis" is encoded as
        # ``None`` (persistent), not 1, and ``LoopedReductionStrategy`` rejects a
        # block size <= 1.  The autotuner search never proposes < 8 (its fragment
        # ``low`` is 8), but the reduction seed's byte budget can collapse the chunk
        # to 1 on a reduction co-resident with a wide feature.  Floor a stray 1 up to
        # that same search floor of 8; for a small extent the ``>= size_hint`` rule
        # below then collapses it to persistent ``None``, and 1 is the only
        # power-of-two chunk that can hit this (so legal chunks 2, 4, 8, ... are
        # left byte-identical).
        if isinstance(normalized, int) and normalized < 2:
            normalized = 8
        # A looped reduction whose chunk equals or exceeds the reduction
        # extent has only one iteration — it is semantically identical to a
        # persistent reduction, but the looped codegen path occasionally
        # produces subtly different results on the CuTe backend (e.g. when a
        # multi-pass kernel like layer_norm reuses the loaded inputs across
        # two reductions).  Collapsing to ``None`` here matches the
        # ``_flat_config`` behaviour and keeps the persistent/loop choice in
        # sync regardless of how the value was generated. CuTe can opt into
        # a distinct explicit full-loop encoding; None remains persistent.
        # This distinction does not waive multi-pass cache correctness checks.
        if (
            isinstance(normalized, int)
            and normalized >= self.size_hint
            and normalized & (normalized - 1) == 0
            and normalized != self._full_extent_chunk()
        ):
            return None
        return normalized

    def _fill_missing(self) -> None:
        return None


_CUTE_VECTOR_WIDTH_CHOICES: tuple[int, ...] = (1, 2, 4, 8, 16)
_CUTE_LANE_LAYOUT_CHOICES: tuple[str, ...] = ("blocked", "strided")
_CUTE_REDUCTION_RELOAD_CHOICES: tuple[str, ...] = (
    "auto",
    "register",
    "gmem",
    "register_prefetch",
    "smem",
    "smem_prefetch",
)
# Manual unroll of the row lane loop of a sunk vector nest (``cute_vloop_sink``).
_CUTE_LANE_UNROLL_CHOICES: tuple[int, ...] = (1, 2, 4, 8, 16)


# The largest ``reduction_splits`` entry: the launch grid's second axis.
MAX_REDUCTION_SPLITS = 32768
# The search offers splits up to this many, of at least
# ``MIN_SEARCHED_REDUCTION_SPLIT_ELEMENTS`` elements of the row per requested
# split and at most ``MAX_SEARCHED_REDUCTION_SPLIT_PROGRAMS`` requested
# splits per compute unit (rounded up to a power of two over the rows); the
# programs a split launches cut the row into equal power-of-two or
# whole-loop chunks, so the last one may hold fewer elements.
MAX_SEARCHED_REDUCTION_SPLITS = 4096
MIN_SEARCHED_REDUCTION_SPLIT_ELEMENTS = 256
MAX_SEARCHED_REDUCTION_SPLIT_PROGRAMS = 8
# The search offers splits only of rows that the kernel's loads read at least
# this many bytes of.  A split adds host work to every call (the workspace's
# allocation and the PyTorch reduction of the partials, about 5.5 us on an
# MI350 host) that the ROCm autotuner does not see, since it ranks short
# kernels by graph replay.  Called eagerly, a kernel whose unsplit program
# reads a shorter row runs faster than that host work allows: on MI350 an
# unsplit fp32 sum of [1, 131072] took 10.2 us a call, split 15.9 us, while
# a row of 2 MiB ([1, 524288] fp32) broke even (16.6 us unsplit, 15.6 us
# split) and longer rows gained.
MIN_SEARCHED_REDUCTION_SPLIT_ROW_BYTES = 1 << 21


class ReductionSplitSpec(_PowerOfTwoBlockIdItem):
    """The number of programs ``reduction_splits`` splits a row reduction
    across, for the reduction dim it can split (``Config.reduction_splits``);
    ``rows`` is the size hint of the rows the root loop tiles, ``length``
    the row's length and ``row_bytes`` what the kernel's loads read of one
    row. 1, the default, does not split it.  Every kernel with the row
    reduction's structure has the field, whatever its extents and dtypes, so
    that its search space has the same structure at every shape
    (``structural_fingerprint``, which ``autotune_multi`` compares); a
    binding whose extents or dtypes the split cannot take (not
    ``splittable``) ignores the option, a config may set any split for the
    others, and the search offers splits only where :meth:`searched` holds,
    else 1 alone."""

    def __init__(
        self,
        block_ids: list[int],
        rows: int,
        length: int,
        row_bytes: int,
        splittable: bool,
    ) -> None:
        super().__init__(block_ids)
        self.rows = rows
        self.length = length
        self.row_bytes = row_bytes
        self.splittable = splittable

    def _search_high(self, base: ConfigSpec) -> int:
        by_length = (
            prev_power_of_2(self.length) // MIN_SEARCHED_REDUCTION_SPLIT_ELEMENTS
        )
        programs = MAX_SEARCHED_REDUCTION_SPLIT_PROGRAMS * base.num_sm
        by_programs = next_power_of_2(-(-programs // max(self.rows, 1)))
        return min(by_length, by_programs, MAX_SEARCHED_REDUCTION_SPLITS)

    def searched(self, base: ConfigSpec) -> bool:
        """Whether the search covers this split: rows of at least
        ``MIN_SEARCHED_REDUCTION_SPLIT_ROW_BYTES``, and room for two
        programs per row within the bounds of :meth:`_search_high`."""
        return (
            self.splittable
            and self.row_bytes >= MIN_SEARCHED_REDUCTION_SPLIT_ROW_BYTES
            and self._search_high(base) >= 2
        )

    def _fragment(self, base: ConfigSpec) -> PowerOfTwoFragment:
        high = self._search_high(base) if self.searched(base) else 1
        return PowerOfTwoFragment(1, high, 1)

    def _normalize(self, name: str, value: object) -> int | None:
        split = super()._normalize(name, value)
        if split is None or split > MAX_REDUCTION_SPLITS:
            raise InvalidConfig(
                f"{name} must be a power of two from 1 to {MAX_REDUCTION_SPLITS}, "
                f"got {value!r}"
            )
        return split

    def _fill_missing(self) -> int:
        return 1


def _as_sequence(value: object) -> list[object]:
    """A config entry as a list: scalars name a single block, ``None`` is empty."""
    if value is None:
        return []
    if isinstance(value, (list, tuple)):
        return list(value)
    return [value]


class CuteReductionReloadSpec(_BlockIdItem):
    """Where a multi-sweep reduction keeps the values it re-reads.

    Rolled or persistent LayerNorm/RMSNorm-style kernels sweep the same input
    several times (reduce, then consume).  ``"register"`` caches the earliest
    sweep's loads in a per-thread register fragment (fastest when the
    per-thread slice is small; spills to local memory when it is not), and
    the values that sweep computes from them with pure inline asm (the
    Philox chain of a word0 ``hl.rand`` draw) or a transcendental (``exp``,
    ``exp2``, ``log``, ``log2``, ``tanh``, ``erf``), which the later sweeps
    then read instead of recomputing.  ``"gmem"`` re-loads from global memory
    on later sweeps (the row is usually still resident in L2, and no
    registers are burned) and recomputes those values.  ``"auto"`` (default)
    keeps the legacy size heuristic in ``fuse_two_pass_loads`` and carries
    the inline asm values, not the transcendentals.  The optional
    ``"register_prefetch"`` mode carries what ``"register"`` does and also
    prefetches one proven read-only consumer packet across a one-trip
    reduction.

    ``"smem"`` stages the slice of the row that a CTA sweeps in shared
    memory (``stage_sweep_packets``): ``cp.async`` copies the first sweep's
    packets there from global memory, all of a thread's copies in flight
    before its first use, and every sweep reads the stage, so the row is
    read from global memory once and no register holds it across the
    sweeps.  ``"smem_prefetch"`` also loads the later sweeps' other
    read-only packets (a normalization's weight) into registers while the
    copies are in flight.  Both recompute what ``"gmem"`` recomputes, and a
    sweep group the pass cannot stage (packets that are no whole 16-byte
    units, a slice past what the block's shared memory holds beside the
    most the body's other allocations may take, a tensor the kernel may
    write) runs as under ``"gmem"``.

    The resident reduction schedules (``cute_reduction_schedule``
    ``"resident"`` and ``"pipelined"``) sweep a row's features once more than
    they have sums that depend on each other, and hold the floating-point
    values that a later sweep reads in register fragments whatever the mode,
    but for ``"gmem"`` and the staged modes, which these schedules run as
    ``"gmem"`` (they have no sweeps to stage; a mask or an integer is computed
    again in every mode, its load included):
    each sweep then computes the values of the earlier ones that it reads
    again, on the row's loads, which come from the stage under
    ``"pipelined"``, as far as the shared memory holds the row, and from global
    memory otherwise.  Three rows keep their
    registers under ``"gmem"`` as well: a row of the deferred serial row
    schedule, a row whose later sweep reads a value computed from a carry,
    and a row whose reloading sweeps fail a proof that the holding ones pass
    (a row group runs a row's own statements again for each of its rows,
    which it proves for statements that load nothing and compute an integer
    or a boolean or assign a floating-point literal: a group that would run
    an FP16 value of the row again keeps its registers).

    The mode also places what every row reads alike (RMSNorm's weight) under
    ``cute_reduction_repeated_loads`` ``"block"``; without it each row loads
    it again.  ``"register"`` loads it once per block into a register fragment.
    ``"pipelined"`` stages it once, for all rows of the block, under
    ``"auto"`` and ``"gmem"``, if it fits beside the rows; else each row loads
    it.  ``"resident"``, which stages nothing, takes
    ``"auto"`` for ``"register"`` and loads it for each row under ``"gmem"``.
    """

    def __init__(self, *, block_id: int) -> None:
        super().__init__([block_id])

    def _fragment(self, base: ConfigSpec) -> EnumFragment:
        return EnumFragment(choices=_CUTE_REDUCTION_RELOAD_CHOICES)

    def _normalize(self, name: str, value: object) -> str:
        if value not in _CUTE_REDUCTION_RELOAD_CHOICES:
            raise InvalidConfig(
                f"{name} must be one of {_CUTE_REDUCTION_RELOAD_CHOICES}, got {value!r}"
            )
        return str(value)

    def _fill_missing(self) -> str:
        return "auto"


class CuteLaneLayoutSpec(_BlockIdItem):
    """Per-block per-thread element assignment for CuTe lane loops.

    ``"blocked"``: thread ``t`` owns ``EPT`` contiguous elements
    (``base = offset + t*EPT + lane*V``).  Consecutive threads in a warp
    touch addresses ``EPT*elem_size`` bytes apart, so a warp's loads/stores
    of one lane iter span many cache lines (poor per-instruction
    coalescing; only acceptable when the lane loop has a single iteration,
    where both layouts coincide).

    ``"strided"``: thread ``t`` owns V-wide chunks strided by the thread
    count (``base = offset + (lane*NT + t)*V``).  Consecutive threads touch
    consecutive V-chunks, so each warp instruction is fully coalesced.
    """

    def __init__(
        self,
        *,
        block_id: int,
    ) -> None:
        super().__init__([block_id])

    def _fragment(self, base: ConfigSpec) -> EnumFragment:
        if base.search_surface.pins_thread_knobs(base, self.block_id):
            return EnumFragment(("blocked",))
        return EnumFragment(choices=_CUTE_LANE_LAYOUT_CHOICES)

    def _normalize(self, name: str, value: object) -> str:
        if value not in _CUTE_LANE_LAYOUT_CHOICES:
            raise InvalidConfig(
                f"{name} must be one of {_CUTE_LANE_LAYOUT_CHOICES}, got {value!r}"
            )
        return str(value)

    def _fill_missing(self) -> str:
        return "blocked"


class VectorWidthSpec(_BlockIdItem):
    """Per-reduction-block vector load width (the ``cute_vector_widths`` key).

    V=1 disables vectorization (scalar loads). On CuTe, V=2/4/8/16 emits
    ``cute.arch.load(..., ir.VectorType.get([V], elem_dtype.mlir_type))``
    for the inner reduction load. SM100+ also admits 32-byte vectors.
    A persistent reduction row whose threads each hold a multiple of V
    elements keeps that many V-wide packets per thread, ``threads * V``
    elements apart (one packet when V covers the thread's slice).
    """

    def __init__(
        self,
        *,
        block_id: int,
        size_hint: int,
    ) -> None:
        super().__init__([block_id])
        self.size_hint = size_hint

    def _fragment(self, base: ConfigSpec) -> EnumFragment:
        if base.search_surface.pins_thread_knobs(base, self.block_id):
            return EnumFragment((1,))
        return EnumFragment(choices=_CUTE_VECTOR_WIDTH_CHOICES)

    def _normalize(self, name: str, value: object) -> int:
        if not isinstance(value, int):
            raise InvalidConfig(f"{name} must be an integer, got {value!r}")
        if value not in _CUTE_VECTOR_WIDTH_CHOICES:
            raise InvalidConfig(
                f"{name} must be one of {_CUTE_VECTOR_WIDTH_CHOICES}, got {value!r}"
            )
        return value

    def _fill_missing(self) -> int:
        return 1


# Older name; CuTe code still uses it. Not public API (helion.backend_api
# exports VectorWidthSpec).
CuteVectorWidthSpec = VectorWidthSpec


class _OptionalIntSpec(_BlockIdItem):
    def _normalize(self, name: str, value: object) -> int:
        if not isinstance(value, int):
            raise InvalidConfig(f"{name} must be an integer, got {value!r}")
        return value

    def _fill_missing(self) -> int:
        """Provide a value when not provided by the user."""
        return 0


class _OptionalBoolSpec(_BlockIdItem):
    def _fragment(self, base: ConfigSpec) -> EnumFragment:
        return EnumFragment((None, False, True))

    def _normalize(self, name: str, value: object) -> bool | None:
        if value is not None and not isinstance(value, bool):
            raise InvalidConfig(f"{name} must be a boolean or None, got {value!r}")
        return value

    def _fill_missing(self) -> None:
        """Provide a value when not provided by the user."""
        return None


class RangeUnrollFactorSpec(_OptionalIntSpec):
    def _fragment(self, base: ConfigSpec) -> IntegerFragment:
        return IntegerFragment(0, 4, 0)


class RangeWarpSpecializeSpec(_OptionalBoolSpec):
    # Set by ``lower_to_device_ir`` (``intra_loop_raw_reread_block_ids``) for
    # a loop whose region stores and then re-reads the same storage (also in a
    # later iteration), or with ``Backend.intra_loop_barriers_order_reads``
    # reads or stores and then overwrites it: Triton's warp specialization
    # splits such a body across partitions and the barrier between the two
    # accesses no longer orders them.  The slot stays, so the config shape
    # does not depend on the analysis, but its value is pinned to None.
    pinned: bool = False

    def _fragment(self, base: ConfigSpec) -> EnumFragment:
        if self.pinned:
            return EnumFragment((None,))
        return super()._fragment(base)

    def _normalize(self, name: str, value: object) -> bool | None:
        value = super()._normalize(name, value)
        return None if self.pinned else value


class RangeNumStagesSpec(_OptionalIntSpec):
    # The source and traced storage checks pin a loop that reads and writes
    # possibly overlapping argument storage (triton#8259). The slot
    # stays, so the config shape does not depend on the alias analysis, but
    # its value is pinned to 0 (no per-loop ``num_stages``).
    pinned: bool = False
    # Extra pins from traced aliases were absent from the syntax check that
    # omitted slots in old configs. The value at that position is still read.
    present_in_legacy_configs: bool = False

    def _fragment(self, base: ConfigSpec) -> IntegerFragment:
        if self.pinned:
            return IntegerFragment(0, 0, 0)
        return IntegerFragment(0, 4, 0)

    def _normalize(self, name: str, value: object) -> int:
        value = super()._normalize(name, value)
        return 0 if self.pinned else value

    def _omitted_from_legacy_configs(self) -> bool:
        # The workaround used to remove a pinned loop's slot outright.
        return self.pinned and not self.present_in_legacy_configs


class RangeMultiBufferSpec(_OptionalBoolSpec):
    pass


class RangeFlattenSpec(_OptionalBoolSpec):
    pass


class _BoolSpec(_BlockIdItem):
    def _fragment(self, base: ConfigSpec) -> BooleanFragment:
        return BooleanFragment()

    def _normalize(self, name: str, value: object) -> bool:
        if not isinstance(value, bool):
            raise InvalidConfig(f"{name} must be a boolean, got {value!r}")
        return value

    def _fill_missing(self) -> bool:
        """Provide a value when not provided by the user."""
        return False


class StaticRangeSpec(_BoolSpec):
    pass


class CrossLoopTmemPrefetchSpec(_BlockIdItem):
    """A candidate K loop (``Backend.tmem_prefetch_candidates``): how many of its
    last steps' weight tiles stream into tensor memory (0, False or None: none).
    Codegen takes exactly that many: a count past the loop's steps or the tensor
    memory the CTA has beside its accumulators is an invalid config.  True, the
    pre-count form, still loads (saved configs keep working) as a deprecated alias
    for as many as fit, with a FutureWarning; no shipped config states it and the
    search never proposes the key (a hand-set override)."""

    def _normalize(self, name: str, value: object) -> int | bool:
        if value is None or value is False:
            return 0
        if value is True:
            warnings.warn(
                f"{name}=True is deprecated: state the tile count (as many as fit "
                "is the tail_buffers count in the generated code)",
                FutureWarning,
                stacklevel=2,
            )
            return True
        if not isinstance(value, int) or value < 0:
            raise InvalidConfig(f"{name} must be a tile count (>= 0), got {value!r}")
        return value

    def _fill_missing(self) -> int:
        return 0


def _product(seq: Sequence[int]) -> int:
    """Return the product of the elements in the sequence."""
    return functools.reduce(operator.mul, seq, 1)


# The backend-specific key tables are derived from the registered backends'
# search surfaces (``Backend.config_spec_extension``): a backend declares its
# keys once, on its surface.  They are computed on first use and recomputed
# when the registry changes (``registry_generation``), so a backend registered
# after this module imported contributes its keys too.  In-package code calls
# the accessors; the module attributes ``BACKEND_SPECIFIC_KEYS`` /
# ``VALID_KEYS`` / ``DEBUG_KEYS`` resolve to the current tables through
# ``__getattr__`` for callers that import them by name.
_KEY_TABLES: tuple[int, frozenset[str], frozenset[str], frozenset[str]] | None = None


def _key_tables() -> tuple[frozenset[str], frozenset[str], frozenset[str]]:
    global _KEY_TABLES
    generation = registry_generation()
    cached = _KEY_TABLES
    if cached is None or cached[0] != generation:
        surfaces = all_search_surfaces()
        backend_specific = (
            BACKEND_TUNABLE_KEYS
            | _BACKEND_GATED_GENERIC_KEYS
            | frozenset().union(
                *(surface.config_keys | surface.debug_keys for surface in surfaces)
            )
        )
        cached = (
            generation,
            backend_specific,
            GENERIC_KEYS | backend_specific,
            frozenset().union(*(surface.debug_keys for surface in surfaces)),
        )
        _KEY_TABLES = cached
    return cached[1], cached[2], cached[3]


def backend_specific_keys() -> frozenset[str]:
    """All config keys whose support depends on the backend.  The base Backend
    class rejects these by default; each backend's search surface opts in
    (``Backend.supports_config_key``: own-surface keys, or keys no backend
    declares)."""
    return _key_tables()[0]


def valid_keys() -> frozenset[str]:
    """Every config key some registered backend accepts: the generic keys and
    :func:`backend_specific_keys`."""
    return _key_tables()[1]


def debug_keys() -> frozenset[str]:
    """Diagnostic keys: accepted by ``normalize``, never searched or
    fingerprinted."""
    return _key_tables()[2]


def __getattr__(name: str) -> frozenset[str]:
    if name == "BACKEND_SPECIFIC_KEYS":
        return backend_specific_keys()
    if name == "VALID_KEYS":
        return valid_keys()
    if name == "DEBUG_KEYS":
        return debug_keys()
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
