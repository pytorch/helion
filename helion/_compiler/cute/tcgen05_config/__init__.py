"""tcgen05 GEMM config state of the CuTe backend: facts, surface, repair, seeds, SMEM.

``CuteTcgen05Config`` is the per-``ConfigSpec`` state record the autotuner
hooks read (``helion.autotuner.config_spec``): the bind-time proof fields
(``__init__``) and two ``config_spec`` views.  Every operation is a module
function over the state object in one of the role modules, called as
``<module>.<fn>(state, ...)``; the per-CTA SMEM capacity and budgets are the
device probes of ``..target_facts``:

* ``facts``    - ``register_*`` of the analyses' proofs, block / tile / launch readers
* ``smem``     - SMEM pricing: stage limits and byte models (through ``pipeline_smem.SmemArena``)
* ``surface``  - fragments, flat fields, search toggles
* ``repair``   - ``fix_search_config`` and the strict validators
* ``seeds``    - the families' seed configs
* ``knobs``    - key tables and seed-widening fragment helpers (a leaf)

Module-level names of the former single module are re-exported from here.

Role: knob table and planner facts (section 6 of ``../README.md``).
"""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING
from typing import Literal

from ..tcgen05_constants import TCGEN05_MEMBER_MAJOR_CONFIG_KEY

if TYPE_CHECKING:
    from collections.abc import Mapping

    from ....autotuner.config_spec import BlockSizeSpec
    from ....autotuner.config_spec import ConfigSpec
    from ....runtime.config import PidTypeLiteral
    from ....runtime.settings import SplitKReduction
    from ..cache_hint_forms import GroupedTmaPolicySlot
    from ..dense_gemm import DenseGemmFacts
    from ..epilogue_fanout import PairedFanoutPlan
    from ..fragment_epilogue import Tcgen05EpilogueDecline
    from ..grouped_prefix_adaptive_n import GroupedPrefixAdaptiveNProfile
    from ..materialized_pdl import MaterializedOperandPdl
    from ..one_cta_pipeline import Tcgen05OneCtaPipelineFacts
    from ..pipeline_smem import Tcgen05PipelineSmemFacts
    from ..radix_store import RadixStoreLayout
    from ..stage_aligned_operands import _StagedCopy
    from ..tcgen05.tile_factor import Tcgen05TileFactor
    from ..tcgen05_constants import Tcgen05RowvecAuxFacts
    from ..tcgen05_schedule_facts import Tcgen05FullTileScheduleFacts


import torch

from .knobs import _TWO_CTA_PERSISTENT_PID_VETO
from .knobs import CUTE_TCGEN05_CODEGEN_PROOF_CONFIG_KEYS
from .knobs import CUTE_TCGEN05_DIAGNOSTIC_CONFIG_KEYS
from .knobs import CUTE_TCGEN05_GROUPED_CONFIG_KEYS
from .knobs import CUTE_TCGEN05_OPTION_KEYS
from .knobs import CUTE_TCGEN05_STRATEGY_CONFIG_KEYS
from .knobs import CUTE_TCGEN05_TUNABLE_KEYS
from .knobs import TCGEN05_C_STAGES_CHOICES
from .knobs import TCGEN05_C_STAGES_SEARCH_CHOICES
from .knobs import TCGEN05_GROUPED_DYNAMIC_AB4_STAGE
from .knobs import TCGEN05_GROUPED_DYNAMIC_RESERVED_SMEM_BYTES
from .knobs import TCGEN05_GROUPED_DYNAMIC_STAGE_TUPLES
from .knobs import TCGEN05_GROUPED_WORKLIST_NM_BESIDE_MISMATCH
from .knobs import TCGEN05_GROUPED_WORKLIST_NM_FOOTPRINT_MISMATCH
from .knobs import TCGEN05_GROUPED_WORKLIST_NM_INDEX_REACH_MISMATCH
from .knobs import TCGEN05_GROUPED_WORKLIST_NM_MASKED_STORE_MISMATCH
from .knobs import TCGEN05_GROUPED_WORKLIST_NM_SHAPE_MISMATCH
from .knobs import TCGEN05_GROUPED_WORKLIST_NM_STATIC_SHAPES_MISMATCH
from .knobs import TCGEN05_L2_SWIZZLE_SEARCH_SIZES
from .knobs import TCGEN05_NUM_EPI_WARPS_SEARCH_CHOICES
from .knobs import Tcgen05AbStagesThreeSearchConstraints
from .knobs import Tcgen05ClusterM2SearchConstraints
from .knobs import Tcgen05GroupedWorklistSmemFacts
from .knobs import _compiler_seed_values
from .knobs import _CompilerSeedIntegerFragment
from .knobs import _enum_fragment_with_seed_values
from .knobs import _integer_fragment_with_seed_values
from .knobs import _SeedValue
from .knobs import _tcgen05_mma_impl_allowed
from .knobs import _tile_in_fragments
from .knobs import parse_tcgen05_grouped_static_problem_signature

log = logging.getLogger(__name__)


def names_tcgen05_option(config: Mapping[str, object]) -> bool:
    """Whether ``config`` sets a knob of the tcgen05 pipeline
    (``CUTE_TCGEN05_OPTION_KEYS``)."""
    return any(key in CUTE_TCGEN05_OPTION_KEYS for key in config)


class CuteTcgen05Config:
    """CuTe-owned tcgen05 ConfigSpec state and normalization hooks."""

    def __init__(self, config_spec: ConfigSpec) -> None:
        self.config_spec = config_spec
        self.search_enabled: bool = False
        # The one product that an MMA can run is FP32, and tcgen05 cannot store
        # what the kernel computes from it. It has no tcgen05 fields, but still
        # runs as a universal MMA in the launch of a tcgen05 tile
        # (``cute_mma._tcgen05_launch_available``).
        self.fp32_product_without_tcgen05_store: bool = False
        # Whether every device loop starts at 0 in steps of one, and none has an ``if``.
        # The TMA pipeline drops the start of a loop inside a tile, and has no persistent
        # schedule under an ``if`` (KNOWN_GAPS.md, cute-tcgen05-gemm-misaddresses-offset-roots
        # and cute-persistent-tcgen05-contraction-under-an-if).  Products in other loops
        # that had another lowering keep it: those with an fp32 A by columns, as in
        # x[k, m].T @ w[k, n] (``search_plan.tcgen05_tf32_layout_supported``), and those
        # of a host view beside a padded copy
        # (``input_view_layout.pointer_preserving_views``).
        self.plain_loops: bool = False
        # Set by the scaled-contraction rewrite: the root stores a rounded
        # eight-column gate, so the lane-paired block-scaled store is a choice.
        self.gated_lane_pairs_available: bool = False
        # Set by the scaled-contraction rewrite and by ``expose_scaled_dot``:
        # the kernel has one root and no statement with an effect that the
        # contraction does not own (``block_scaled_mma.batch_offered``), so a
        # contraction under a leading batch index is offered the batched
        # forms.
        # ``batched_block_scaled_grid`` is zero without it.
        self.batched_scaled_offered: bool = False
        # Set by ``expose_scaled_dot``: the root's block-scaled contraction is
        # a whole-K E4M3 / E8M0 ``hl.dot_scaled`` under a leading batch index,
        # so the batched direct consumer's vocabulary is the MXFP8 one.
        self.batched_mxfp8_available: bool = False
        # Also set there: that contraction reads its right operand along the
        # leading matrix axis. (One CTA a tile or two contract it; the starts
        # leave out the paired 128 by 256 tile, which was measured on the
        # K-contiguous operand alone: ``batched_dot_seeds``.)
        self.batched_mxfp8_leading_rhs: bool = False
        # Also set there: the K block of that contraction's operand mask
        # (``block_scaled_k_prefix``), which the K tiles divide; 0 without one.
        self.batched_mxfp8_k_block: int = 0
        # Also set there: a store of that contraction has one index, a flat
        # destination (rows behind a device offset, ``block_scaled_row_base``).
        self.batched_mxfp8_flat_store: bool = False
        # Set by ``expose_scaled_dot``: the gated values of one window where
        # the root quantizes its gate again (``block_scaled_window_program``),
        # a dense result with one plane of codes; else zero.
        self.gate_window: int = 0
        # Set by ``expose_scaled_dot`` (2-D whole-K ``hl.dot_scaled``) or by
        # ``expose_scaled_contractions`` (2-D explicit scaled sum on paired-tile
        # shapes): opens 2-D direct consumer knobs (two-stage overlapped
        # accumulators, TMA output, L2 M-group swizzle, deeper direct stages).
        self.direct_2d_scaled_offered: bool = False
        # Set by ``expose_scaled_dot`` for a 2-D whole-K ``hl.dot_scaled``:
        # ``"nvfp4"``, ``"mxfp4"``, or ``"mxfp8"``; None otherwise.
        self.direct_2d_dot_format: str | None = None
        # Set when a 2-D block-scaled kernel computes two contractions sharing
        # one ``(A, scale_a)`` operand (dual-B shared-A pipeline).
        self.direct_2d_dual_b: bool = False
        # ``register_search_surface`` has planned the search: from then on
        # ``search_enabled`` and ``matmul_block_ids`` name the GEMM it took,
        # and a batched fp32 dot it did not take gets no operand analysis
        # (``cute_mma._batched_tf32_tma_operands``).
        self.search_planned: bool = False
        self.matmul_block_ids: tuple[int, int, int] | None = None
        # A members loop (``cute_mma._mma_member_chains``) stacks this many
        # members' B tiles into one MMA: its B stage and its epilogue tile are
        # ``member_count`` times the tile N wide (``smem.stacked_bn``).
        self.member_count: int = 1
        # its B operands' majorness: an N-major member share per CTA is
        # whole 64-column swizzle atoms
        self.member_b_k_major: bool = True
        # Too many members for one MMA (``cute_mma.tcgen05_member_major``):
        # each tile is one member's, so the stage and the epilogue tile are
        # a plain GEMM's.
        self.member_major: bool = False
        # Members that stack into one MMA and may run member-major tiles
        # instead (``cute_mma.tcgen05_member_major_offered``): the
        # ``tcgen05_member_major`` knob picks the form.  The SMEM, TMEM and
        # tile caps stay the stacked form's, which bound a member-major
        # tile's (one member's B stage and epilogue tile are narrower).
        self.member_major_offered: bool = False
        # The kernel's one plain GEMM (or the chains of its one members loop)
        # runs swapped, C^T = B^T A^T: its few rows of A on the MMA's N side
        # and B's columns on its M side (``cute_mma.tcgen05_swap_ab_preferred``,
        # decided at bind from the static M). The analysis then hands every
        # caller the swapped view of those nodes, named here
        # (``_MmaOperandAnalysis.swapped_view``), and this spec's matmul facts
        # (block ids, extents) are that view's.
        self.swap_ab_nodes: frozenset[str] = frozenset()

        # Separate device launches may own independent native contractions.
        # They share pipeline knobs, but never a single matrix-axis projection.
        self.materialized_matmul_block_ids: tuple[tuple[int, int, int], ...] = ()
        # The launch (root) index each triple above belongs to.  Materialized
        # fission plans place one GEMM per region, so the indices are simply
        # ``0, 1, ...``; barrier phases may interleave plain SIMT launches
        # between the GEMM phases, and the per-region pipeline knobs index by
        # position in ``materialized_matmul_block_ids``, not by launch.
        self._materialized_matmul_region_indices: tuple[int, ...] = ()
        self.materialized_matmul_shapes: tuple[tuple[int, int, int], ...] = ()
        self.materialized_pipeline_facts: tuple[
            Tcgen05PipelineSmemFacts | None, ...
        ] = ()
        self.materialized_pair_budget_facts: tuple[
            Tcgen05PipelineSmemFacts | None, ...
        ] = ()
        # Whether each GEMM launch's accumulator stores may take the TMA store
        # (a TensorMap over every row-major destination), beside
        # ``materialized_matmul_shapes``: the roots of a merged launch take
        # the region edge store together or not at all
        # (``smem.merged_region_routes_agree``).
        self.materialized_output_tma_legal: tuple[bool, ...] = ()
        # The dtype and extent of each N-broadcast row (a bias row) each GEMM
        # launch's store chains load, in chain order: its partial-output body
        # stages a row in shared memory, typed, only where the extent is
        # whole 128-bit copies, which a merged launch's roots have to share.
        self.materialized_row_operands: tuple[
            tuple[tuple[torch.dtype, int | None], ...], ...
        ] = ()
        # Each GEMM launch's dense-GEMM facts (``prove_dense_gemm_facts`` of
        # its own native GEMM, ``analyze_region_native_gemm``), beside
        # ``materialized_matmul_shapes``: the aligned-N family of a launch
        # of independent roots (``_dense_aligned_n_plan``'s ``region``).
        self.materialized_dense_gemm_facts: tuple[DenseGemmFacts | None, ...] = ()
        # The position (in ``materialized_matmul_block_ids``) of the GEMM
        # launch ``materialized_fission_codegen`` is rendering, else None:
        # the facts its codegen reads of "the" GEMM are that launch's.
        self.render_region: int | None = None
        # ``facts.region_aligned_n_widths``, computed once.
        self.region_aligned_n_widths_cache: tuple[int, ...] | None = None
        # ``facts.region_one_cta_aligned_n_widths``, computed once.
        self.region_one_cta_aligned_n_widths_cache: tuple[int, ...] | None = None
        # An ordered ``hl.barrier()`` chain of GEMM launches: its whole-kernel
        # ``pid_type`` is ``flat`` (the ordered launches), and
        # ``tcgen05_region_pid_types`` may run GEMM launches as static
        # persistent pipelines, two-CTA or, on the narrow tiles no CTA pair
        # runs, one-CTA (``_stage_config`` projects each launch's pid type,
        # persistence model and cluster shape).
        self.region_pid_type_search_enabled: bool = False
        # The chain's GEMM launches are either independent roots (no barrier)
        # or an all-GEMM ``hl.barrier()`` chain whose inter-phase dependencies
        # are proved (``region_phase_deps``): ``tcgen05_merge_roots`` may run
        # them as one persistent launch (``merged_roots``).
        self.region_merge_search_enabled: bool = False
        # Proved ``(producer_region, consumer_region, dep_part)`` edges for an
        # all-GEMM ``hl.barrier()`` chain (empty for independent roots):
        # consumer ``s`` waits for producer ``d`` before K-part ``dep_part``
        # (``0`` for non-K-parts or part 0; ``p > 0`` when parts ``0..p-1`` do
        # not alias any tensor written by ``d``).
        self.region_phase_deps: tuple[tuple[int, int, int], ...] = ()
        # The batch of each GEMM launch of a materialized chain (1 for a
        # matrix, 0 when it is not static), beside
        # ``materialized_matmul_shapes``.
        self.materialized_matmul_batches: tuple[int, ...] = ()
        self.materialized_matmul_has_leading_passthrough: tuple[bool, ...] = ()
        # Sequential K-parts facts per GEMM launch of a materialized/ordered
        # chain (``tcgen05/k_parts.py``): part count (>1 for a K-parts root),
        # per-part K extents (for exact per-part K-block costing in ``seeds``),
        # and summed total K extent (for longest-K-first ordering in
        # ``merged_roots`` and ``seeds``).
        self.materialized_matmul_k_parts: tuple[int, ...] = ()
        self.materialized_matmul_k_part_sizes: tuple[tuple[int, ...], ...] = ()
        self.materialized_matmul_k_totals: tuple[int, ...] = ()
        # The planner's ceiling of each M / N block of independent GEMM roots
        # that ``enable_phase_mma_search`` let overshoot its extent for the
        # persistent region pipeline; a flat launch keeps it.
        self.region_overshoot_ceilings: dict[int, int] = {}
        # DeviceIR may later replace missing MatmulFact extents with runtime
        # hints. Keep the preflight plan's compile-time provenance for CuTe.
        self.matmul_compile_time_static_extents: (
            tuple[int | None, int | None, int | None] | None
        ) = None
        # Static tile sizes of matmul (m, n, k) axes pinned by ``block_size=``
        # (``FixedBlockSizeSource``), where no tunable ``BlockSizeSpec`` exists
        # in ``config_spec.block_sizes``. ``None`` for tunable axes.
        self.matmul_fixed_block_sizes: tuple[int | None, int | None, int | None] = (
            None,
            None,
            None,
        )
        self.matmul_input_dtype: torch.dtype | None = None
        # What the epilogue of the product reads beside its tile, which it stores once
        # (``search_surface._cute_tcgen05_epilogue_operands``).
        self.epilogue_operands: Literal["none", "vectors", "other"] = "other"
        # From one row of A, and of B, to the next (``CuteTcgen05SearchPlan``).
        self.operand_row_bytes: tuple[int | None, int | None] = (None, None)
        # The widest step of a K loop over one head (``CuteTcgen05SearchPlan``), and the
        # ``max_size`` and ``default_size`` of its block for the default config, where a
        # search has wider ones (``widen_steps_of_heads``).
        self.widest_step = 0
        self.narrow_steps: tuple[int, int | None] | None = None
        # Whether one CTA's persistent program may take tiles that do not divide M, N or
        # K of the product (``facts.one_cta_clips``).
        self.one_cta_clips = False
        # True when RHS is K-major and codegen admits TMA B loading
        # (both operands aligned directly or by a copy, or col-major A
        # using cp.async with TMA B).
        self.matmul_rhs_k_major_tma_b: bool = False
        self.matmul_has_leading_passthrough: bool = False
        self.matmul_rhs_is_grouped: bool = False
        # Product of the leading passthrough (batch) extents: the work-tile
        # multiplier of every (m, n) tile grid.
        self.matmul_leading_work_multiplier: int = 1
        # Whether that product is known: False for a batched GEMM whose
        # leading extent is not static (the multiplier is then 1, one
        # batch's tiles).
        self.matmul_leading_extent_static: bool = True
        self.matmul_explicit_epi_tile_compatible: bool | None = None
        self.aux_kernel_detected: bool = False
        self.exact_shape_aux_kernel_detected: bool = False
        self.non_broadcast_aux_kernel_detected: bool = False
        # The device program's only side effect is one tile store
        # (``split_k_exchange.host_function_has_plain_store_body``): the
        # precondition of ``tcgen05_split_k``, whose last-arriver check
        # guards that store alone. Set at bind; a spec that never went
        # through bind keeps the knob off.
        self.split_k_plain_body: bool = False
        # Split-K runs whole tiles or the flat-edge TMA path: the
        # ``cute_flat_edge_tma`` setting, recorded at bind.
        self.split_k_flat_edge_tma: bool = True
        # Batched GEMMs run partial tiles (an M or N edge, a K tail) on the
        # flat-edge TMA path only (``cute_mma._ragged_batched_tcgen05_config``,
        # the batched aligned-N plan): the ``cute_flat_edge_tma`` setting,
        # recorded at bind.
        self.flat_edge_tma: bool = True
        # The ``split_k_reduction`` setting, recorded at bind: "none" keeps
        # ``tcgen05_split_k`` off the search, the seeds and the defaults, and
        # the repair refuses it; "output" offers the cluster split's 16-bit
        # exchange (``tcgen05_split_k_exchange``).
        self.split_k_reduction: SplitKReduction = "accumulator"
        # The device program runs an ``hl.atomic_*`` (``DeviceIR.has_atomic_ops``):
        # codegen refuses it beside the CtaGroup.TWO pair's shared tiles
        # (``reject_atomics_beside_warp_roles``). Set at bind.
        self.kernel_has_atomics: bool = False
        # Dual-accumulator stacked-B (``tcgen05/dual_b.py``): 2 when the
        # kernel's K-loop carries two contractions sharing A lowered into one
        # ``2 * block_n``-wide tcgen05 UMMA; 1 otherwise.
        self.dual_b_count: int = 1
        # A pair A0 @ B, A1 @ B shares B.T in the stacked orientation.
        # Its program grid is (N, M) unless swap-AB cancels the transpose.
        self.dual_b_shared_rhs: bool = False
        self.dual_b_has_preact: bool = False
        self.dual_b_preact_dtype_bytes: int = 0
        self.dual_b_interleaved_only: bool = False
        self.dual_b_allowed_stores: tuple[object, ...] | None = None
        # Sequential K-loop accumulation (``tcgen05/k_parts.py``): number of
        # sequential K-loops fused into one tcgen05 accumulator (>1 when active).
        self.k_parts_count: int = 1
        # Unified operand-A / operand-B pointwise & dequant prologue facts
        # (``tcgen05/operand_prologue.py``).
        self.prologue_active: bool = False
        self.multi_root_kernel: bool = False
        self.prologue_side: str | None = None
        self.prologue_raw_mode: str = "inplace"
        self.precopies: tuple[_StagedCopy, ...] = ()
        self.prologue_raw_itemsize: int = 2
        self.prologue_is_packed_int4: bool = False
        self.prologue_is_mn_major: bool = False
        self.prologue_is_batched: bool = False
        self.prologue_can_coop_n2: bool = False
        self.prologue_fixed_k: bool = False
        self.prologue_paired_k: bool = False
        self.prologue_paired_half_k: int = 0
        self.contraction_under_device_if: bool = False
        self.product_in_a_loop: bool = False
        self.prologue_min_bn: int = 8
        self.prologue_side_2d_modes: tuple[str, ...] = ()
        self.prologue_side_2d_itemsizes: tuple[int, ...] = ()
        self.prologue_side_2d_sides: tuple[str, ...] = ()
        self.prologue_has_group_vecs: bool = False
        self.prologue_has_side_store: bool = False
        self.prologue_primary_tma_aligned: bool = True
        self.prologue_tma_store_available: bool = True
        self.prologue_has_k_vecs: bool = False
        self.a_prologue_k_vec_count: int = 0
        # Side K-reduction facts (``tcgen05/side_k_reduction.py``).
        self.a_side_k_reduction: bool = False
        self.a_side_k_reduction_with_prologue: bool = False
        self.a_side_k_reduction_term_count: int = 0
        self.a_side_k_reduction_post_count: int = 0
        # Every analyzed store chain loads an auxiliary operand
        # (``aux_tensor.host_function_tcgen05_aux_loads_on_every_store``): the
        # proof that ``pre_acc_wait`` renders on the plain (non-fanout)
        # epilogue, where the store lowering refuses the placement at an
        # aux-free store.
        self.aux_loads_on_every_store: bool = False
        # Row-vector aux rows of the analyzed stores (``aux_tensor``): the SMEM
        # model of the ``pre_acc_wait`` row stages the seeds request.
        self.rowvec_aux_facts: Tcgen05RowvecAuxFacts | None = None
        self.has_reduction_sink: bool = False
        self.has_col_reduction_sink: bool = False
        self.row_reduction_aux_rides_required: bool = False
        self.staged_epilogue: bool = False
        self.col_reduction_sink_count: int = 0
        # IR-level tile-factor widening descriptor (``tcgen05/tile_factor.py``).
        self.tile_factor: Tcgen05TileFactor | None = None
        # True when the kernel feeds a matmul an operand sourced from a load
        # whose dtype is not a tcgen05-native MMA dtype (e.g. an int16 tensor
        # cast to bf16, ``w.to(bfloat16)``). Such an operand cannot be TMA-staged
        # for the SMEM tcgen05 MMA, so the dot lowers through the non-tcgen05
        # fallback and the FFI/flat-role direct-entry seed must stay ineligible.
        self.matmul_has_non_tcgen05_operand: bool = False
        # False when a matmul A/B operand or the output store's destination
        # fails the TensorMap alignment proof the tcgen05 TMA pipeline needs
        # (e.g. a tensor whose base pointer or outer byte stride is not a
        # 16-byte multiple, or an N-major output). Codegen then keeps the
        # scalar SMEM producers or the SIMT store body, so the TMA-only
        # flat-role / FFI direct-entry seed must stay ineligible. Decided in
        # the compiler-facts phase by
        # ``CuteTcgen05ClusterM2FfiHeuristic.register_facts``.
        self.matmul_operands_tma_provable: bool = True
        # ``host_function_outputs_end_in_packets``.
        self.outputs_end_in_packets: bool = True
        # Every MMA's A is an unaligned operand the flat one-CTA kernel's
        # epilogue warps copy with ``cp.async`` beside a TMA-legal B
        # (``host_function_cp_async_a_layouts``).
        self.cp_async_a_provable: bool = False
        # The shallowest k-block those A's copies take (the deepest of their
        # layouts' ``Tcgen05CpAsyncALayout.min_block_k``).
        self.cp_async_a_min_block_k: int = 16
        # The search plan capped N at 64 for a batched GEMM one 64-row tile
        # tall (``search_plan.tcgen05_one_row_tile_batched_narrow_n``); the
        # default takes the 64-wide tile too.
        self.one_row_tile_narrow_n: bool = False
        # Every MMA's A and B pass the TensorMap proof, whatever its output
        # (``host_function_matmul_operands_tma_provable(outputs=False)``).
        self.matmul_inputs_tma_provable: bool = True
        # The staging pass left such an A in place for the producer
        # (``stage_aligned_operands._cp_async_lhs_names``) where it would
        # otherwise have padded it: only then does a config off the
        # producer's envelope lose the staged copy's TMA pipeline.
        self.cp_async_a_unstaged: bool = False
        # False when an exact-shape rank-2 or rank-3 auxiliary operand of the
        # analyzed store chains fails the aux TMA proof (a 16-byte base and outer
        # strides, a contiguous last axis: ``cute_mma``
        # ``_tcgen05_tma_aux_tensor_is_legal``). The epilogue also accepts
        # a single aligned column-major matrix when its type and layout
        # match the output (``facts.column_major_epi_tma``).
        self.exact_aux_tma_provable: bool = True
        self.column_major_aux_dtype: torch.dtype | None = None
        self.exact_aux_tma_failure_is_rank2_bool_only: bool = False
        # Every MMA store's destination is exactly the GEMM's (M, N)
        # (``host_function_matmul_output_matches_extents``): the persistent
        # one-CTA N-edge tiles were measured on exact-shape outputs only.
        self.matmul_output_matches_extents: bool = True
        # Whether every MMA store writes its tile in place
        # (``host_function_matmul_stores_tiles``). Computed only for a kernel
        # with an operand prologue.
        self.matmul_stores_tiles: bool = True
        # The element size every matmul store writes, and whether every
        # destination is a fresh rank-2 allocation with contiguous rows
        # (``host_function_matmul_output_staging``): the staged store packs
        # such a destination's tile for one bulk copy.
        self.matmul_output_staging: tuple[int, bool] | None = None
        self.cluster_m_search_choices: tuple[int, ...] | None = None
        self.cluster_m2_search_constraints: Tcgen05ClusterM2SearchConstraints | None = (
            None
        )
        self.ab_stages_three_search_constraints: (
            Tcgen05AbStagesThreeSearchConstraints | None
        ) = None
        self.grouped_worklist_smem_facts: Tcgen05GroupedWorklistSmemFacts | None = None
        self.grouped_device_worklist_supported: bool = False
        self.grouped_tma_policy_sites: tuple[GroupedTmaPolicySlot | None, ...] = ()
        # A device-table N,M worklist with one weight matrix for every group,
        # over an even count of output column tiles: its CTA pairs can run
        # two to a 4-CTA cluster that launches
        # with the pair as its fallback (``tcgen05_cluster_n=2`` with
        # ``tcgen05_fallback_cluster``;
        # ``repair.grouped_worklist_fallback_cluster_admitted``).
        self.grouped_column_lanes_supported: bool = False
        # False when this bind's worklist (the device's or the host's)
        # cannot have its TensorMaps: an operand fails the TensorMap proof
        # (``matmul_inputs_tma_provable``), or the worklist's store
        # destination has a layout no TensorMap store addresses
        # (``Tcgen05GroupedWorklistAnalysis.store_tma_addressable``). The
        # planner refuses every worklist config of such a bind, so the
        # worklist heuristic offers it no seed and promotes no default
        # (``CuteTcgen05GroupedWorklistHeuristic``).
        self.grouped_device_worklist_tma_provable: bool = True
        # False when the worklist's root loop holds an effect that is not
        # the worklist's own
        # (``Tcgen05GroupedWorklistAnalysis.owns_every_write``): a statement
        # of the kernel's beside the contraction. Such a bind keeps the
        # worklist configs it had: its N,M rings stop at
        # ``TCGEN05_GROUPED_WORKLIST_NM_BESIDE_MAX_AB_STAGES``, and the
        # guarded-output proofs and the flat warp fields below stay off. True
        # until an analysis says otherwise: a spec normalized without one has
        # no worklist to judge, and codegen judges the kernel it compiles.
        self.grouped_worklist_owns_every_write: bool = True
        # False for the worklist of a kernel without static shapes. The
        # Inductor lowering binds such a kernel at placeholder strides and
        # may render its code for a graph that keeps a stride symbolic, the
        # destination's among them, while the worklist's store needs
        # contiguous columns and rows a multiple of 16 bytes apart. The
        # bind cannot see that (the lowering names the symbolic strides at
        # the render); with static shapes no such render exists. Such a
        # bind keeps the worklist configs it had, as one with a statement
        # beside the worklist does.
        self.grouped_worklist_traced_strides_hold: bool = True
        # False when a tensor of the kernel is not proven to lie within the
        # reach of its row indices
        # (``Tcgen05GroupedWorklistAnalysis.index_reach_proven``): one known
        # to lie out of it, a size or stride that the bind holds as a
        # symbol; every kernel without static shapes; and a bind that is
        # not held: under either index type, host code that is written in
        # more than the constructs that the key holds, and under 64-bit row
        # indices every bind. Such a bind keeps the
        # worklist plan it had (its seeds as they were listed, its default)
        # and is offered nothing that is added to it, as with the four facts
        # above.
        self.grouped_worklist_index_reach_proven: bool = True
        # True for a worklist over a table of records whose store has the
        # mask of its loads
        # (``Tcgen05GroupedWorklistAnalysis.stores_unloaded_rows``): it
        # stores zero into the rows between the rows that a record loads and
        # its extent, which the source does not store. Such a bind keeps the
        # N,M rings it had, as with the facts above. False until an analysis
        # says otherwise, as theirs are True.
        self.grouped_worklist_stores_unloaded_rows: bool = False
        # False when the worklist heuristic's families hold candidates for
        # the bind and rank none of them: each is past its per-CTA footprint
        # (the device group tables of some thousands of groups leave the
        # families no ring). The bind's default is promoted from the seed
        # that leads that ranking, so such a bind keeps the default it has
        # without the worklist; the seeds of the other builders, which fit,
        # stay listed for its searches.
        self.grouped_worklist_seed_ranked: bool = True
        # True for a bind every grouped schedule of which is refused where
        # it is compiled, for what is known against its output
        # (``cute_mma._grouped_sink_can_be_read``): its seeds stay listed,
        # and its default is the one it has without the worklist, which
        # compiles.
        self.grouped_worklist_default_refused: bool = False
        # True where that took the place of a worklist that the heuristic
        # would have promoted (``should_promote``): the launches of such a
        # bind are held to the reach of its row indices
        # (``cute_mma.launch_index_reach``). A bind for which no worklist
        # would have been promoted is not (the heuristics off, or a K
        # extent that the worklist's fact holds as no number): what
        # decides is the promotion, not the static-shapes setting, and a
        # kernel without static shapes whose worklist would have been
        # promoted is held as one with them is.
        self.grouped_worklist_default_displaced: bool = False
        self.grouped_device_rhs_n_major: bool = False
        # The same weights (the transposed view of stored ones) at a bind
        # that is offered the M,N device worklist on them
        # (``cute_mma._mn_major_b_worklist_offered``): its M,N seeds, and
        # the repair of a sampled M,N worklist.
        self.grouped_device_mn_major_b_offered: bool = False
        self.grouped_source128_search_enabled: bool = False
        self.grouped_ab_k_fusion_supported: bool = False
        self.grouped_d_shift_supported: bool = False
        self.grouped_a_gather_required: bool = False
        self.grouped_a_prologue_required: bool = False
        self.grouped_epilogue: bool = False
        self.grouped_epilogue_has_aux: bool = False
        self.grouped_scatter_add: bool = False
        self.grouped_dual_b: bool = False
        # The single logical (M, N) carrier tile admitted for grouped worklist
        # configs on this bind (256x128 by default; narrower only when the bind
        # explicitly caps axis 0/1 via ``hl.register_block_size``).
        self.grouped_carrier_bm: int = 256
        self.grouped_carrier_bn: int = 128
        # The shift as a search proposal: compiler seeds that carry it and
        # the knob as a search coordinate (``grouped_d_shift.d_shift_searched``).
        # ``grouped_d_shift_supported`` alone admits a config that names it.
        self.grouped_d_shift_search_enabled: bool = False
        # The worklist reads its weights through a view of their rows
        # (``Tcgen05GroupedWorklistAnalysis.operand_row_view``): no config of
        # it takes the bounded output shift, whatever the proof above says.
        self.grouped_operand_row_view: bool = False
        # The same proof on a caller's output behind the launch alias guard:
        # an M,N worklist may then read its inputs through their immutable
        # descriptors (full-allocation A). The bounded D shift itself stays
        # with the fresh-output proof above.
        self.grouped_guarded_d_shift_supported: bool = False
        # The device worklist places its rows through a table
        # (``grouped_row_placement``): only its M,N orientation renders.
        self.grouped_row_placement: bool = False
        # The device worklist stores a program of its accumulator, which its
        # epilogue lanes compute and store themselves (``worklist_program``):
        # it has no output ring.
        self.grouped_worklist_program: bool = False
        # The tiles in which a lane holds what each output of that program
        # reads, as (N,M orientation, physical column tile) pairs
        # (``worklist_program_tiles``).  The program's seeds are of these
        # tiles, and a search sample of another one is moved onto one a seed
        # has (``repair._fix_grouped_program_tile_search_config``).
        self.grouped_worklist_program_tiles: frozenset[tuple[bool, int]] = frozenset()
        # Such a worklist (placed rows, a program) has no output descriptor
        # to shift. Under the pure worklist proof (the launch guard of a
        # placed worklist's destinations and tables, a program's fresh
        # output) its M,N schedule may still keep the immutable input
        # descriptors (full allocation A).
        self.grouped_mn_full_allocation_supported: bool = False
        self.grouped_warp_mma_search_supported: bool = False
        self.grouped_balanced_workers_supported: bool = False
        self.grouped_retire_idle_supported: bool = False
        self.grouped_prefix_adaptive_n_supported: bool = False
        self.grouped_prefix_adaptive_n_search_enabled: bool = False
        self.grouped_prefix_adaptive_n_profile: GroupedPrefixAdaptiveNProfile | None = (
            None
        )
        self.grouped_prefix_adaptive_n_profiles: dict[
            int, GroupedPrefixAdaptiveNProfile
        ] = {}
        self.grouped_device_mn_swizzle_supported: bool = False
        # The same proof held by a worklist that stores a program of its
        # accumulator, every store into storage of the kernel's own: a config
        # may name the panel its M,N tiles walk.  The panel policies stay
        # unsearched and unseeded for it.
        self.grouped_program_mn_panel_supported: bool = False
        # Every worklist a config may name a panel for: the two above, the
        # worklist whose output is a caller's, whose rows are placed or whose
        # program stores into callers' tensors, behind the launch guard, and
        # each of them on transposed weights.
        self.grouped_named_mn_panel_supported: bool = False
        # (groups, rows, columns) of the device worklist at this binding,
        # where all three are known: what the raster of a panel is bounded
        # at (``grouped_device_panel_index_domain``).  The lowering judges a
        # config's panel on the sizes it compiles; the search reads these to
        # keep its samples inside that domain, as the seeds are.
        self.grouped_panel_extents: tuple[int, int, int] | None = None
        self.grouped_full_coverage_supported: bool = False
        self.grouped_full_coverage_eligible: bool = False
        self.grouped_row_union_supported: bool = False
        self.grouped_row_union_cluster4_supported: bool = False
        self.grouped_row_union_cluster4_eligible: bool = False
        self.grouped_row_union_paired_clc_supported: bool = False
        self.grouped_row_union_paired_clc_eligible: bool = False
        self.grouped_row_union_eligible: bool = False
        self.grouped_row_union_multi_resident_supported: bool = False
        self.epilogue_fanout_plans: tuple[PairedFanoutPlan, ...] = ()
        self.epilogue_fanout_search_enabled: bool = False
        self.deep_direct_entry_validation_enabled: bool = False
        self.pipeline_smem_facts: Tcgen05PipelineSmemFacts | None = None
        self.dense_gemm_facts: DenseGemmFacts | None = None
        # Optional per-config swap (``tcgen05_swap_ab=True``) for a plain
        # rank-2 16-bit GEMM (N-major or K-major B) whose transposed orientation
        # unlocks K-major B' aligned-N CTA pairs (256x224, 256x144, ...): the
        # search evaluates both orientations alongside plain cluster_n=2 seeds.
        self.swap_ab_option_node: str | None = None
        self.swapped_dense_gemm_facts: DenseGemmFacts | None = None
        self.dense_swap_ab_eligible: bool = False
        self.one_cta_pipeline_facts: Tcgen05OneCtaPipelineFacts | None = None
        # (K block id, owned max_size revision, exact owning object) of the
        # native K128 search cap that a proved dense pipeline may widen.
        self._native_k_search_cap: tuple[int, int, BlockSizeSpec] | None = None
        # The M128 cap the dense planner placed on a dimension-limited row axis.
        self._native_m_search_cap: tuple[int, BlockSizeSpec, int | None] | None = None
        # True once the worklist heuristic has reopened that cap to the
        # 256-row pair (``surface.expose_grouped_offset_m_pair``). The pair is
        # then in reach of the bind's seeds, and never the bind's default
        # (``CuteTcgen05GroupedWorklistHeuristic.should_promote``); its
        # worklists name the type of their layout
        # (``cute_mma._worklist_names_layout_type``).
        self.grouped_offset_m_pair_reopened: bool = False
        self.grouped_scalar_offset_pair_reopened: bool = False
        # The K block widened from that cap; seeds keep its former K128 geometry.
        self._native_k_widened_block: BlockSizeSpec | None = None
        self.full_tile_schedule_facts: Tcgen05FullTileScheduleFacts | None = None
        self.full_tile_restored_pid_types: tuple[PidTypeLiteral, ...] = ()
        self.full_tile_added_pairing: bool = False
        self.n_edge_cluster_schedule_facts: Tcgen05FullTileScheduleFacts | None = None
        self.n_edge_cluster_restored_pid_types: tuple[PidTypeLiteral, ...] = ()
        # Root identities from the typed operand-materialization dependency proof.
        self.materialized_operand_pdl_roots: MaterializedOperandPdl | None = None
        self.num_epi_warps_search_choices: tuple[int, ...] | None = None
        self.num_epi_warps_validation_choices: tuple[int, ...] | None = None
        # SM count of the bound device (0 when unknown); small-grid seeds use
        # it to decide whether the standard tiling can fill the machine.
        self.device_sm_count: int = 0
        # ``Settings.persistent_reserved_sms``: SMs the persistent launches
        # leave out of their grid (``helion.runtime.get_num_sm(...,
        # reserved_sms=N)``), so a persistent grid of more tiles than the
        # SMs left runs several tiles per CTA.
        self.persistent_reserved_sms: int = 0
        # search -> (key, widths) of ``_dense_aligned_n_clipped_widths``.
        self._dense_aligned_n_clipped_cache: dict[
            bool, tuple[object, frozenset[int]]
        ] = {}
        # (key, widths) of ``_swapped_dense_aligned_n_widths``.
        self._swapped_dense_aligned_n_widths_cache: (
            tuple[object, tuple[int, ...]] | None
        ) = None
        # The register-MMA GEMM family (``cute_matmul_family="warp_mma"``):
        # admitted by the search plan (static latency-bound problem, one
        # matmul, supported layouts); its 16x8 tiles widen the M / N block
        # floors, which ``_normalize_warp_mma_family`` clamps back to the
        # recorded tcgen05 floors for tcgen05-family configs.
        self.warp_mma_admitted: bool = False
        # Whether it stays admitted once an AOT cache takes the binding, which
        # leaves it whole M tiles alone (``facts._warp_mma_problem``).
        self.warp_mma_admitted_whole_m: bool = False
        self.simt_gemv_admitted: bool = False
        # The grouped row-union kernel (``static_shapes=False``) has no
        # compile-time extents: the family is admitted on the first binding's
        # (m, n, k) hints, which codegen specializes under shape guards like
        # the row-union carrier does (``register_grouped_row_union_warp_mma``).
        self.warp_mma_grouped_extents: tuple[int, int, int] | None = None
        # False when an operand is an in-register integer cast only the
        # register-MMA family lowers (``_MmaOperandInfo.cast_dtype``): the
        # search offers ``cute_matmul_family="warp_mma"`` alone and a
        # tcgen05-family request fails closed with the reason.
        self.tcgen05_family_admitted: bool = True
        # True for a GEMM of one static row on which the search offers the
        # register-MMA family beside the tcgen05 family's zero-filled tile
        # (``CuteTcgen05SearchPlan.single_row``): one partial 16-row tile;
        # no cast operand, so it streams K through the family's ring like
        # any other GEMM of the family. A provided config that does not
        # name the family runs the tcgen05 family
        # (``repair._normalize_warp_mma_family``).
        self.single_row_gemm: bool = False
        # True for a short-M GEMM over K-contiguous weights that a bind-time
        # swap would run transposed (``cute_mma.tcgen05_swap_ab_preferred``)
        # and that stays plain for the register-MMA family's seeds, beyond
        # that family's latency-bound regime: its autotune-off default is
        # the swapped one-CTA tile as a config's ``tcgen05_swap_ab``
        # (``CuteTcgen05DefaultTileHeuristic``).
        self.swap_ab_default_preferred: bool = False
        # True when the kernel's host code is proven to change no tensor in
        # place (``CuteTcgen05SearchPlan.host_layouts_bound``); the
        # register-MMA family runs whole M tiles alone where it is not
        # (``facts._warp_mma_whole_m``).
        self.host_layouts_bound: bool = False
        # True when the kernel is a materialized-fission bundle (several
        # launches with their own dependent-launch protocol): ``cute_pdl``
        # is not searched for it.
        self.fission_bundle: bool = False
        # Preferred ``(block_sizes_index, size)`` overrides for a hoisted 1-D
        # row-statistics producer launch (``row_stats_fission``): 1 row/CTA and
        # (for tiled Stage 0) a wide K reduction tile instead of the 16x16 default.
        self.row_stats_stage_block_sizes: tuple[tuple[int, int], ...] = ()
        # When Stage 0 collapsed into a full-row ``ReductionLoopGraphInfo``,
        # store ``(rl_len, rl_idx, nt_len, nt_idx, threads, vw_len, vw_idx,
        # vec, red_loop)`` so seeds size only Stage 0's exact reduction slot
        # without clobbering other reduction loops.
        self.row_stats_reduction_seed: (
            tuple[int, int, int, int, int, int, int, int, int | None] | None
        ) = None
        self.tcgen05_min_search_m: int = 64
        # A small matrix (``search_plan``'s ``is_small_matrix``), of which a provided
        # config keeps its tiles.
        self.matmul_is_small: bool = False
        self.tcgen05_min_search_n: int = 8
        # A 16-bit output-edge GEMM (ragged M or N, K whole) admitted to the
        # persistent and CtaGroup.TWO schedules; persistent cluster_m=1 runs
        # whole tiles, N-edge tiles on the partial-output TMA store
        # (``one_cta_n_edge_partial_output``), or a small grid's 64-row
        # N-edge tiles on the predicated SIMT store
        # (``one_cta_small_grid_n_edge_shape``), so its other partial-tile
        # samples are flattened.
        self.output_edge_persistent_admitted: bool = False
        # The widest power-of-two N tile dividing N of a 16-bit K-tail GEMM
        # admitted to the persistent one-CTA schedule over N tiles narrower
        # than the search's widest (``search_plan``'s
        # ``allow_k_tail_persistent_pid_types``): its persistent one-CTA
        # samples are narrowed to it.
        self.k_tail_persistent_n: int | None = None
        # A batched GEMM's N of one on its zero-filled tile (``search_plan``'s
        # ``batched_unit_n``): the seeds and the default take its flat tile
        # (``seeds.batched_unit_n_seed_configs``).
        self.batched_unit_n: bool = False
        # A 16-bit N of one to four columns whose zero-filled 8-column tile
        # (``search_plan``'s ``small_n_zero_fills``) the planner admits to the
        # persistent one-CTA schedule (``allow_small_n_persistent_pid_types``;
        # ``facts.small_n_persistent_zero_fill_tile``).
        self.small_n_persistent_zero_fill: bool = False
        # A batched 16-bit GEMM whose matrices run on the 128-row CTA pairs
        # over an M edge, an N edge or a K tail
        # (``search_plan.batched_pair128_matrix``): the paired pipeline
        # searches and seeds them.
        self.batched_pair128_matrix: bool = False
        # Ragged 16-bit batched GEMM (whole N >= 64, M edge and/or K tail > 64)
        # admitted to the 1-CTA role-local persistent pipeline (bm=128).
        self.batched_one_cta_ragged_persistent: bool = False
        # An unbatched plain 16-bit GEMM with N = 64 whose M ends in a partial
        # 128-row CTA pair tile (e.g. a transposed decode projection
        # 8256x64x4096 or 8200x64x4096): the paired pipeline seeds and samples
        # its 128-row pairs (TMA clips the M edge).
        self.unbatched_pair128_m_edge: bool = False
        # Pre-cap K ceiling saved when ``unbatched_pair128_m_edge`` fired, so
        # the flat surface can be restored if the bound base-pointer TMA proof
        # declines TMA alignment (e.g. a zero-offset misaligned pointer).
        self.unbatched_pair128_m_edge_flat_max_k: int | None = None
        # The hierarchical (view/permute) destination layout that the MMA's
        # epilogue stores through and its element size (``radix_store``: a
        # head split fused into a matmul's store, or a head merge into a
        # bmm's). The 128-row CTA pairs' epilogue subtiles do not render one,
        # nor does a tile that crosses its runs (``RadixStoreLayout.renders``).
        self.matmul_radix_store: tuple[RadixStoreLayout, int] | None = None
        # Block id of the leading passthrough (batch) axis, when any.
        self.matmul_leading_block_id: int | None = None
        # Why the thread-local epilogue planner declined the code after the
        # contraction (``fragment_epilogue.Tcgen05EpilogueDecline``): the
        # first reason for the kernel's region, found at bind, and the first
        # reason of the latest config whose plan was refused with one.  The
        # latter is only ever overwritten: a config that compiles afterwards,
        # or is refused without a reason, leaves the earlier reason in place.
        # The errors that refuse a tcgen05 config on such a kernel quote them.
        self.epilogue_decline: Tcgen05EpilogueDecline | None = None
        self.epilogue_plan_decline: Tcgen05EpilogueDecline | None = None

    @property
    def is_i4_tmem_compact(self) -> bool:
        """Whether the active prologue uses the bf16 K-major packed-int4
        compact_tma TMEM-A path."""
        return (
            self.prologue_raw_mode == "compact_tma"
            and self.prologue_is_packed_int4
            and not self.prologue_is_mn_major
            and not self.prologue_side_2d_modes
            and self.matmul_input_dtype is torch.bfloat16
            and not self.prologue_has_k_vecs
        )

    def note_epilogue_decline(self, decline: Tcgen05EpilogueDecline) -> None:
        """Keep the first reason the epilogue planner declined this kernel."""
        if self.epilogue_decline is None:
            self.epilogue_decline = decline
            log.info("tcgen05 thread-local epilogue declined: %s", decline)

    def epilogue_decline_note(self, config: Mapping[str, object] | None = None) -> str:
        """What an error refusing a tcgen05 config adds about the epilogue.

        Empty for a tcgen05 kernel, for a kernel the planner did not decline
        and, with ``config``, for a config that sets no tcgen05 knob.
        """
        if (
            self.search_enabled
            or self.epilogue_decline is None
            or (config is not None and not names_tcgen05_option(config))
        ):
            return ""
        return (
            " (the thread-local epilogue planner declined this kernel: "
            f"{self.epilogue_decline})"
        )

    @property
    def swap_ab(self) -> bool:
        """Whether the kernel's one plain GEMM or members loop runs swapped
        (``swap_ab_nodes``)."""
        return bool(self.swap_ab_nodes)

    def member_major_tiles(self, config: Mapping[str, object]) -> bool:
        """Whether ``config`` runs this members loop on member-major tiles:
        its members do not stack into one MMA (``member_major``), or they
        may and the ``tcgen05_member_major`` knob asks for it
        (``member_major_offered``)."""
        return self.member_major or (
            self.member_major_offered
            and config.get(TCGEN05_MEMBER_MAJOR_CONFIG_KEY) is True
        )

    @property
    def allowed_pid_types(self) -> tuple[PidTypeLiteral, ...]:
        return self.config_spec.allowed_pid_types

    @allowed_pid_types.setter
    def allowed_pid_types(self, value: tuple[PidTypeLiteral, ...]) -> None:
        self.config_spec.allowed_pid_types = value

    @property
    def materialized_matmul_region_indices(self) -> tuple[int, ...]:
        """Launch index of each ``materialized_matmul_block_ids`` triple."""
        if self._materialized_matmul_region_indices:
            return self._materialized_matmul_region_indices
        return tuple(range(len(self.materialized_matmul_block_ids)))

    @materialized_matmul_region_indices.setter
    def materialized_matmul_region_indices(self, value: tuple[int, ...]) -> None:
        self._materialized_matmul_region_indices = tuple(value)

    def region_is_k_parts(self, region: int) -> bool:
        """Whether materialized/ordered GEMM launch ``region`` accumulates
        multiple sequential K-parts."""
        return (
            region < len(self.materialized_matmul_k_parts)
            and self.materialized_matmul_k_parts[region] > 1
        )

    @property
    def has_worklist_only_grouped_feature(self) -> bool:
        """True when this bind uses a grouped worklist feature (dual-B,
        gathered-A, pointwise A-prologue, or pointwise epilogue/scatter-add)
        whose non-worklist lowering is absent or orders of magnitude slower."""
        return (
            self.grouped_a_gather_required
            or self.grouped_a_prologue_required
            or self.grouped_dual_b
            or self.grouped_epilogue
        )


__all__ = [
    "CUTE_TCGEN05_CODEGEN_PROOF_CONFIG_KEYS",
    "CUTE_TCGEN05_DIAGNOSTIC_CONFIG_KEYS",
    "CUTE_TCGEN05_GROUPED_CONFIG_KEYS",
    "CUTE_TCGEN05_STRATEGY_CONFIG_KEYS",
    "CUTE_TCGEN05_TUNABLE_KEYS",
    "TCGEN05_C_STAGES_CHOICES",
    "TCGEN05_C_STAGES_SEARCH_CHOICES",
    "TCGEN05_GROUPED_DYNAMIC_AB4_STAGE",
    "TCGEN05_GROUPED_DYNAMIC_RESERVED_SMEM_BYTES",
    "TCGEN05_GROUPED_DYNAMIC_STAGE_TUPLES",
    "TCGEN05_GROUPED_WORKLIST_NM_BESIDE_MISMATCH",
    "TCGEN05_GROUPED_WORKLIST_NM_FOOTPRINT_MISMATCH",
    "TCGEN05_GROUPED_WORKLIST_NM_INDEX_REACH_MISMATCH",
    "TCGEN05_GROUPED_WORKLIST_NM_MASKED_STORE_MISMATCH",
    "TCGEN05_GROUPED_WORKLIST_NM_SHAPE_MISMATCH",
    "TCGEN05_GROUPED_WORKLIST_NM_STATIC_SHAPES_MISMATCH",
    "TCGEN05_L2_SWIZZLE_SEARCH_SIZES",
    "TCGEN05_NUM_EPI_WARPS_SEARCH_CHOICES",
    "_TWO_CTA_PERSISTENT_PID_VETO",
    "CuteTcgen05Config",
    "Tcgen05AbStagesThreeSearchConstraints",
    "Tcgen05ClusterM2SearchConstraints",
    "Tcgen05GroupedWorklistSmemFacts",
    "_CompilerSeedIntegerFragment",
    "_SeedValue",
    "_compiler_seed_values",
    "_enum_fragment_with_seed_values",
    "_integer_fragment_with_seed_values",
    "_tcgen05_mma_impl_allowed",
    "_tile_in_fragments",
    "parse_tcgen05_grouped_static_problem_signature",
]
