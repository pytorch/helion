"""Typed CuTe backend state: the objects behind the core ``backend_state`` slots.

Role: state.  Core compile objects carry one opaque ``backend_state`` slot
each, filled by the ``Backend.new_*_state`` hooks; this module defines what
the CuTe backend puts there and the namespaces the per-device-function state
is grouped into:

* ``CuteEnvState``: per ``CompileEnvironment`` (facts that live across the
  compile phases: the materialized-fission plan, resolved wrapper plans, the
  proven TMA inputs, ...).
* ``CuteCodegenState``: per ``GenerateAST`` pass (wrapper plans of the pass,
  the synthetic ``hl.arange`` thread axes, the branch path).
* ``CuteTcgen05State`` / ``CuteFlashState`` / ``CuteLaneState`` /
  ``CuteRootPlans``: the namespaces of ``CuteDeviceFunctionState``
  (``device_state.py``), one per emitter family: the tcgen05 GEMM pipeline,
  the attention bodies, lane loops / thread axes / the launch shape, and the
  whole-root plan slots the ``PlannedRootEmitter`` registry reads.  The
  lane-loop contexts themselves are core state
  (``DeviceFunction.lane_contexts``, ``lane_loop_context.py``).

This module is a leaf: it imports nothing from the emitters (``cute_mma``,
``backend``, the launcher import the state) and names plan types only under
``TYPE_CHECKING``.  CuTe code reads the env and codegen state through the
typed accessors ``cute_env_state`` / ``cute_codegen_state`` and the device
state through ``DeviceFunction.cute_state``; the core objects carry no flat
``cute_*`` names.  The core defaults of the ``Backend.new_*_state`` hooks
return ``None``: only a CuTe compile carries these objects, and
``CuteBackend.new_device_state`` seeds the device state from the config.
"""

from __future__ import annotations

import contextlib
import dataclasses
import threading
from typing import TYPE_CHECKING
from typing import NamedTuple
from typing import cast

from .tcgen05_constants import TCGEN05_SPLIT_K_CONFIG_KEY
from .tcgen05_constants import tcgen05_cluster_split_k

if TYPE_CHECKING:
    import ast
    from collections.abc import Iterator
    from collections.abc import Mapping
    from typing import Any
    from typing import Hashable
    import weakref

    import sympy
    import torch
    from torch.fx.node import Node

    from ... import exc
    from ...runtime.config import Config
    from ...runtime.kernel import BoundKernel
    from ..compile_environment import CompileEnvironment
    from ..generate_ast import GenerateAST
    from ..source_location import SourceLocation
    from ..tile_strategy import DeviceGridState
    from ..tile_strategy import DeviceLoopState
    from .attention_plan import AttentionScorePlan
    from .bf16_kv_attention import Bf16KvAttentionMatch
    from .bf16_kv_attention import Bf16KvAttentionPlan
    from .block_scaled_mma import NativeBlockScaledPlan
    from .carried_fold_lowering import CarriedFoldPlan
    from .chunk_prepare import CuteChunkPreparePlan
    from .chunk_recurrence import CuteChunkRecurrencePlan
    from .collective_matmul import CollectiveMmaSite
    from .completed_matmul_sum import CompletedMatmulSum
    from .cooperative_row_normalization import NormalizedRow
    from .cooperative_row_normalization import PublishedPairs
    from .cute_epilogue import Tcgen05GroupedTailEpilogueMatch
    from .cute_flash_bwd import AttentionBwdMatch
    from .cute_flash_gated import GatedAttentionMatch
    from .cute_flash_gated import GatedAttentionPlan
    from .cute_mma import _Tcgen05AuxPipelinePlan
    from .cute_mma import _Tcgen05SchedPipelinePlan
    from .cute_mma_dag import MmaDagPlan
    from .cute_register_subblocks import RegisterSubblockPlan
    from .cute_simt_gemv import CuteSimtGemvMatch
    from .cute_warp_mma_gemm import CuteWarpMmaGemmMatch
    from .dependent_phases import DependentPhasePlan
    from .dependent_sweep_fission import DependentSweepFissionPlan
    from .device_state import CuteDeviceFunctionState
    from .device_state import CuteTcgen05MatmulPlan
    from .device_state import CuteTcgen05StoreValue
    from .device_state import CuteVloopLoadFact
    from .device_state import CuteVloopStoreFact
    from .device_state import CuteVloopWrapperFact
    from .device_state import Tcgen05AbStartupPrefill
    from .device_state import Tcgen05EpiAuxLookahead
    from .device_state import Tcgen05EpiRowPrefetch
    from .direct_affine_candidate import DirectAffineCandidate
    from .direct_affine_plan import DirectAffinePlan
    from .early_indexed_input import Prelude
    from .epilogue_fanout import FanoutSharedRing
    from .epilogue_fanout import FanoutStore
    from .fixed_token_rank1_recurrence import CuteFixedTokenRank1Plan
    from .flex_bwd_match import FlexBwdMatch
    from .flex_match import FlexMatch
    from .fragment_epilogue import Tcgen05EpilogueDecline
    from .fragment_epilogue import Tcgen05FragmentEpiloguePlan
    from .gdn_recurrence import CuteGdnRecurrencePlan
    from .host_partial_sums import PartialSumStatement
    from .host_remainder_fills import RemainderFill
    from .host_zero_fills import ZeroFill
    from .idle_blocks import IdleTest
    from .iota_utils import FreeArangeLanes
    from .loop_lengths import BarrierControl
    from .loop_lengths import DivergentCalls
    from .materialized_fission import MaterializedFissionPlan
    from .nvfp4_attention_sm120 import Nvfp4AttentionMatch
    from .nvfp4_attention_sm120 import Nvfp4AttentionPlan
    from .packet_scans import PacketScan
    from .packet_scans import PacketScanRow
    from .parallel_row_sum import RowSumAnchor
    from .pdl_defer_wait import DeferredWait
    from .register_region import RegisterRegionPlan
    from .resident_reductions import ResidentReductionLayout
    from .resident_sequence import SequenceRegion
    from .resident_while import ResidentWhileMemo
    from .selection.radix_selection import RadixSelectionPlan
    from .selection.topk import CuteTopKPlan
    from .simt_gemm import SimtGemmSite
    from .single_token_rank1_recurrence import CuteSingleTokenRank1Plan
    from .split_single_token_rank1_recurrence import CuteSplitSingleTokenRank1Plan
    from .tcgen05.dual_b import DualBMatch
    from .tcgen05.epilogue_dag import Tcgen05StagedEpilogue
    from .tcgen05.merged_phase_sync import MergedPhaseSyncPlan
    from .tcgen05.row_reduction import Tcgen05RowReductionRide
    from .tcgen05.row_reduction import Tcgen05RowReductionSink
    from .tcgen05.row_scatter import Tcgen05RowScatterSink
    from .tcgen05.side_k_reduction import SideKReductionEpilogueHandles
    from .warp_row_unroll import WarpRowUnroll


# ---------------------------------------------------------------------------
# Per CompileEnvironment / per GenerateAST
# ---------------------------------------------------------------------------


CUTE_MASK_COLUMN_VALUES = "cute_mask_column_values"


@dataclasses.dataclass(frozen=True)
class CuteSearchFacts:
    """Facts collected from the completed IR for both search and code generation."""

    has_scalar_fragment_assertion: bool


@dataclasses.dataclass
class CuteEnvState:
    """``CompileEnvironment.backend_state`` of the CuTe backend."""

    # None until asked; (None,) if no seed rendered for this binding.
    unsearched_seed: tuple[Config | None] | None = None
    # For an untuned gather, whether two of its threads may meet at one element
    # (``CutePointwiseMinBlocksHeuristic``). None for any other kernel.
    gather_lanes_may_meet: bool | None = None
    # The tiles whose size the trace took as a number, as in ``t.block_size > 64``.
    tiles_held_by_tracing: frozenset[int] = frozenset()
    # Whether an untuned pointwise kernel may run with any of its seeds, without a check
    # of its results, so that a model picks one (``unsearched_pointwise_default``), and
    # whether its first seed is the default (``CutePointwiseVecHeuristic``).
    pointwise_tiles_are_free: bool = False
    pointwise_tile_is_default: bool = False
    # An unsigned pointer-table word is consumed numerically in this bind.
    uses_unsigned_member_values: bool = False
    # A member or virtual integer stack can change previously live indices.
    protect_numeric_coordinates: bool = False

    # The proved SM120 NVFP4-KV attention (``nvfp4_attention_sm120``), set by the expose pass.
    nvfp4_attention_match: Nvfp4AttentionMatch | None = None
    # The proved BF16-KV pool attention (``bf16_kv_attention``), set by the expose pass.
    bf16_kv_attention_match: Bf16KvAttentionMatch | None = None
    # The unaligned matmul operands that PyTorch copies to aligned rows, and not
    # the staging copy kernel (``stage_aligned_operands``).
    torch_copied_operands: frozenset[str] = frozenset()
    # Whether the number of SMs decided which operands the host copies
    # (``stage_aligned_operands``). The key of the bound kernel holds it then.
    stages_by_num_sm: bool = False
    # The whole kernel is an MMA dataflow program over a runtime extent that
    # only its owner lowers (``ir_passes.key_runtime_owner_pass``), decided
    # before the binding's key is read.
    runtime_owner_only: bool = False
    # The first seed of ``CuteCollectiveMatmulHeuristic``, which becomes the
    # default if its tiles reach every SM (``should_promote``).
    collective_seed: Config | None = None

    resolved_wrapper_plans: list[dict[str, object]] = dataclasses.field(
        default_factory=list
    )
    # Dynamic reduction extents whose CuTe persistent thread layout was
    # sized from the size hint; the bound kernel keys their power-of-2
    # bucket once code generation has used one.
    hint_sized_reduction_extents: set[sympy.Expr] = dataclasses.field(
        default_factory=set
    )
    # None before planning a computed row, True while trying its
    # variable-length lane walk, False on the guarded fixed-layout retry.
    runtime_reduction_lanes: bool | None = None
    # The descriptors of the hint-sized reduction extents of the configs that
    # the binding's search has compiled (``runtime_hooks.register_compiled``;
    # ``CuteBackend.autotune`` empties it), for the search that ends without
    # a config (``runtime_hooks.register_outgrown_reduction_extents``).
    searched_reduction_extents: list[Hashable] = dataclasses.field(default_factory=list)
    # Whether the binding's search that runs, or ran last, is over several inputs
    # (``runtime_hooks.begin_search``).  It launches the seeds of the first input
    # on all of them, so it has none of a reduction of integers, which are known to
    # be right only for an input that matches.
    joint_search: bool = False
    # The online softmax rewrite made a guarded center loop-invariant.
    # Scale the difference only after subtracting that center.
    guarded_online_softmax: bool = False
    fission_plan: MaterializedFissionPlan | None = None
    # The two roots that replace a loop whose slice store needs a reduction
    # of the slice (``dependent_sweep_fission``), planned at bind time.
    dependent_sweep_fission: DependentSweepFissionPlan | None = None
    dependent_phase_plan: DependentPhasePlan | None = None
    active_merged_phase_sync: MergedPhaseSyncPlan | None = None
    # How many operands ``stage_aligned_operands`` re-lays out on the host in
    # every call (launches ahead of the kernel's own: the module's copy
    # kernel, or PyTorch's).
    host_staging_copies: int = 0
    half_atomic_output_promotions: dict[str, torch.dtype] = dataclasses.field(
        default_factory=dict
    )
    # Unit-M shared-weight batch collapses applied by
    # ``collapse_unit_m_shared_weight_batch_pass``: maps the original root
    # ``block_ids`` tuple to ``(b_pos, m_pos)`` so ``hl.tile`` codegen drops
    # ``b_pos`` and uses its extent as the collapsed M extent.
    unit_m_batch_collapse: dict[tuple[int, ...], tuple[int, int]] = dataclasses.field(
        default_factory=dict
    )
    # The first construct of the host code, as the trace left it, that is
    # not on the list of what the key holds, None where there is none
    # (``host_values.unheld_host_value``), asked once before the first pass
    # rewrites that code (``ir_passes.judge_host_values_pass``).
    unlisted_host_code: str | None = "unjudged"
    # What the index reach proof may not rest on in this bind, None where
    # there is nothing: the construct above, or what the caller of the
    # bind's call brings (``host_values.key_the_caller``), asked by
    # ``ir_passes.key_host_values_pass`` once the graphs are lowered. Until then
    # no bind is proven.
    unheld_host_value: str | None = "unjudged"
    caller_held_without_host_code: bool = False
    prologue_view_held: bool = False
    # Clear a provisional hold at the end of search-surface construction
    # when no grouped weight view uses the proof and it has no other consumer.
    pending_row_view_hold: bool = False
    # Exact values proven against their argument's input-specialization
    # extractor, for the same launch/search check as held tensor metadata.
    keyed_plain_ints: tuple[tuple[int, str, int], ...] = ()
    # Extra scalar facts can supply an ordinary owned-output worklist
    # search without making the bind's generic and view routes held.
    scalar_worklist_eligible: bool = False
    scalar_worklist_constants: tuple[tuple[int, object, bool], ...] = ()
    # The bound kernel that this environment is made for, kept weakly, and
    # whether the torch modes of its caller run no Python of their own
    # inside a torch call and none is a fake tensor mode
    # (``tensor_utils.call_modes_held``), read where the bind begins
    # (``host_values.remember_the_bind``, from ``CuteBackend.on_bind``): the
    # index reach proof asks both of the bind (``host_values.key_the_caller``).
    # None and False for an environment that no bind of a call made.
    bound_kernel: weakref.ReferenceType[BoundKernel[Any]] | None = None
    caller_modes_held: bool = False
    # The physical tiles whose lanes can run the program of a grouped
    # worklist (``worklist_program_tiles``), or the bind's reason that none
    # does, by the text of the program's nodes: found once a binding
    # (``cute_mma._rank3_rhs_program_store_info``) and read by its renders,
    # whose graphs are copies of the binding's.
    worklist_program_tiles: dict[object, object] = dataclasses.field(
        default_factory=dict
    )
    # Loops ``expose_scaled_contractions`` rewrote; read after
    # ``prepare_graph_lowerings`` (``cute/ir_passes.py``).
    scaled_contraction_count: int = 0
    # ``expose_dot_scaled_scales`` rewired a scale; with
    # ``scaled_contraction_count`` it decides whether the codegen-active block
    # set is recomputed after graph CSE (``cute/ir_passes.py``).
    dot_scaled_scales_exposed: bool = False
    # Internal stage compilers may inherit a proved TensorMap-aligned view
    # of an owning kernel input. A GEMM over an optional padded copy
    # borrows this proof only until its wrapper emits the copy.
    # Ordinary input tensors still require their runtime cache-key proof.
    proven_tma_inputs: set[torch.Tensor] = dataclasses.field(default_factory=set)
    # A copied row can check its pointer and strides at launch, but those
    # checks do not establish the dtype of a wrapper allocation or its views.
    variable_dtype_storages: frozenset[torch.UntypedStorage] = frozenset()
    # An uncertain leading extent can change fill coverage without
    # changing any stride or the alignment of a row.
    variable_extents: frozenset[torch.Tensor] = frozenset()
    # Set by ``generate_ast`` while it regenerates a kernel whose
    # register-tile lane nesting the split-time lowering rejected
    # (``cute/register_tile_admission.py``); the persistent reduction
    # strategy then keeps its rolled lane nesting.
    register_tile_disabled: bool = False
    # Whether the current pass laid a reduction out for ``cute_vloop_sink``
    # (``_plan_vloop_sink_reduction_execution``): codegen's refusal of that
    # layout (``VloopSinkLayoutRefused``) regenerates the kernel without it,
    # ``generate_ast`` (materialized fission, for a stage) setting
    # ``vloop_sink_reduction_layout_disabled`` meanwhile.
    vloop_sink_reduction_layout_planned: bool = False
    vloop_sink_reduction_layout_disabled: bool = False
    # How often an access got what only one of a tensor that the kernel never writes
    # gets (``memory_ops.note_proven_packet``), and whether none may get it: a kernel
    # that is refused after such a note is generated once more without
    # (``CuteRegeneration.run``).
    proven_packets_noted: int = 0
    proven_packets_disabled: bool = False
    # The threads along the axes that a root loop needs barriers for, though a later
    # loop claims them, by the loop's place in the kernel: set by ``generate_ast``
    # while it regenerates the kernel (``idle_threads.LaterThreadAxes``).
    later_thread_axes: dict[int, dict[int, int]] = dataclasses.field(
        default_factory=dict
    )
    # The root loops that were refused with these barriers, and go without them.
    later_barriers_refused: frozenset[int] = frozenset()
    # Whether the top-1s are stored into every column that their stores name, or into
    # one each (``topk_store_mask.top_1s_fill_their_columns``): one answer for the
    # kernel, None until the first of them asks.  A kernel that is refused with the
    # columns filled is generated once more without (``CuteRegeneration.run``).
    top_1s_fill_their_columns: bool | None = None
    # The masks of ``loop_lengths.elements_beside_dims`` that the stores, loads and loops of
    # each root loop got in this pass, by the loop's place in the kernel, and the root loops
    # that go without these masks, as they were refused with them.
    masks_beside_dims: dict[int, set[str]] = dataclasses.field(default_factory=dict)
    masks_beside_dims_refused: frozenset[int] = frozenset()
    # Roots whose products over whole tiles stay in the scalar loop: set by
    # ``generate_ast`` while it regenerates a kernel in which the operand copies
    # of the tensor cores did not fit (``WholeTileProductsTooLarge``).
    scalar_whole_tile_roots: frozenset[int] = frozenset()
    # The rows that a kernel scans keep the lanes of ``scan_ops``: set by
    # ``generate_ast`` while it regenerates a kernel that the lowering refused with
    # such a row in packets (``PacketScanRefused``).
    packet_scans_disabled: bool = False
    # The loops over a thread's lanes (``scan_ops._around_in_the_lanes``) that a scan
    # turned behind a reader of a stored row, which had taken them to run upward: set by
    # ``generate_ast`` while it regenerates such a kernel (``LanesTurned``).
    turned_lane_loops: frozenset[tuple[int, int]] = frozenset()
    # Views whose live layout was not proved while emitting this kernel.
    physical_view_sites: frozenset[SourceLocation] = frozenset()
    # Roots whose scans could only be ordered against some of the
    # writes through other arguments. Keep their original accesses.
    unplaced_scan_views: frozenset[int] = frozenset()
    # ``resident_while_plan``'s memo for the traced graphs, which live as
    # long as the environment (``cute/resident_while.py``).
    resident_while_plans: ResidentWhileMemo = dataclasses.field(default_factory=dict)

    @property
    def owner_replaces_fragments(self) -> bool:
        """Whether a whole-root owner lowers every config of this binding
        over a runtime extent, so that no computed-fragment root runs and no
        fragment fact (the exact input metadata) keys the binding: a proved
        BF16-KV attention of runtime length (``plan_bf16_kv_attention``), or
        an MMA dataflow program only its owner lowers
        (``runtime_owner_only``)."""
        attention = self.bf16_kv_attention_match
        return (attention is not None and attention.lq is None) or (
            self.runtime_owner_only
        )


@dataclasses.dataclass
class CuteCodegenState:
    """``GenerateAST.backend_state`` of the CuTe backend."""

    # Materialize this precondition only for a generic gather that actually
    # replays a source address under the corresponding native device range.
    gather_device_range_guards: dict[
        int, tuple[ast.AST | None, dict[str, int | None]]
    ] = dataclasses.field(default_factory=dict)
    # Standalone rereads and the launch arguments that can overwrite them.
    reread_writers: dict[torch.Tensor, set[torch.Tensor]] = dataclasses.field(
        default_factory=dict
    )
    # Position of each source load whose gather may need to save the row.
    gather_sites: dict[torch.fx.Node, tuple[list[ast.AST], tuple[ast.AST, ...]]] = (
        dataclasses.field(default_factory=dict)
    )
    # The storage byte behind a boolean load or dtype view.
    bool_storage_bytes: dict[torch.fx.Node, str] = dataclasses.field(
        default_factory=dict
    )
    # The lane loops that a sort, a top-k or a scan of a stored row takes to run upward
    # (``scan_ops._lanes_find_the_loaded_row``): the owner, the variable and the key.
    ascending_lanes: list[
        tuple[DeviceGridState | DeviceLoopState, str, tuple[int, int]]
    ] = dataclasses.field(default_factory=list)
    # The errors of row copies that nothing orders with a store to another tensor
    # (``scan_ops._stores_before_reread``), raised at the end of their root.
    unordered_row_copies: list[exc.BackendUnsupported] = dataclasses.field(
        default_factory=list
    )
    # Original offset and bounds of a source read replayed by a pointer-table copy.
    table_load_coordinates: dict[torch.fx.Node, tuple[str, str | None]] = (
        dataclasses.field(default_factory=dict)
    )
    # Captured columns of each source or pointwise operand of a table-copy mask.
    table_mask_values: dict[tuple[torch.fx.Node, int, int], str] = dataclasses.field(
        default_factory=dict
    )
    # What is known at compile time of the (begin, end, step) of each range
    # of a nested ND loop, None for a runtime operand, by the loop's region
    # instance and the range's offset variable: what decides, once the body
    # is rendered, whether a counter that no gather widened can run its
    # range (``_check_unwidened_range``).
    known_device_ranges: dict[
        int, dict[str, tuple[int | None, int | None, int | None]]
    ] = dataclasses.field(default_factory=dict)
    wrapper_plans: list[dict[str, object]] = dataclasses.field(default_factory=list)
    # Whether the top-1s of these graphs, those of one launch behind an
    # ``hl.barrier()``, may be stored into every column that their stores name, None until
    # the first question (``topk_store_mask.top_1s_fill_their_columns``).
    top_1s_may_fill_their_columns: bool | None = None
    # The storages that the kernel only loads from, None until the first question
    # (``memory_ops._cute_only_loaded``).
    storages_never_written: frozenset[torch.UntypedStorage] | None = None
    # The TMA-load warps' bulk L2 prefetches (``cute_mma._build_tma_l2_prefetch``),
    # emptied when the host wrapper does not bake the tensor layouts
    # (``CuteBackend.finalize_host_statements``).
    tma_l2_prefetches: list[ast.If] = dataclasses.field(default_factory=list)
    # The loops that threads run a different number of times, the branches that the tiles
    # of a CTA take differently, and those of both that one more barrier can hang
    # (``loop_lengths.py``).
    divergent_calls: DivergentCalls | None = None
    # A separate proof for conditional waits in code that has no input guards.
    barrier_control: BarrierControl | None = None
    # ``loop_lengths._roots_that_hold``.
    roots_that_hold: frozenset[int] | None = None
    # The carried folds planned for the device loops (``carried_fold_lowering``):
    # by the name their markers carry the fold's state in, by the nodes of
    # their loops' reductions and updates, and by the loops' instances.
    carried_folds: dict[str, CarriedFoldPlan] = dataclasses.field(default_factory=dict)
    carried_fold_nodes: dict[Node, CarriedFoldPlan] = dataclasses.field(
        default_factory=dict
    )
    carried_fold_loops: dict[int, CarriedFoldPlan] = dataclasses.field(
        default_factory=dict
    )
    uses_matmul: bool = False
    # Count declarations, not False-to-True transitions: an unrelated
    # matmul path must not inherit a register chain's shape-bake exemption.
    matmul_declaration_count: int = 0
    # Synthetic per-thread axes allocated for free/unbound ``hl.arange``
    # index dims that are not bound to any tile/reduction/grid axis. Maps a
    # stable key for each range position to the launch
    # thread axis it occupies. ``synthetic_arange_axis_sizes`` records the
    # extent of each allocated synthetic axis so the launch-dim recovery can
    # grow the thread block to cover those lanes.
    synthetic_arange_axes: dict[tuple[object, ...], int] = dataclasses.field(
        default_factory=dict
    )
    synthetic_arange_axis_sizes: dict[int, int] = dataclasses.field(
        default_factory=dict
    )
    # For each root loop, by its place in the kernel, the thread axes for which its body
    # and those of the loops in it have barriers (``idle_threads.note_barriers``).
    barrier_axes: dict[int, frozenset[int]] = dataclasses.field(default_factory=dict)
    # The root loops whose own body is among these.  Not a register tile that stays as it
    # is, with a reduction or because its barriers are refused
    # (``DeviceGridState.wrap_body``).
    barrier_roots: set[int] = dataclasses.field(default_factory=set)
    # Positional lane classes of the free ``hl.arange`` dims, the synthetic
    # axis keys for the positions they describe (``cute/iota_utils.py``).
    free_arange_lanes: FreeArangeLanes | None = None
    # ``(load/store node, synthetic axis key) -> index position``: one
    # synthetic lane may address only one index dim of a given access.
    synthetic_arange_access_positions: dict[tuple[Node, object], int] = (
        dataclasses.field(default_factory=dict)
    )
    # ``iota node -> reduction block`` for a range on the lanes of the
    # reduction dim of its padded size (``cute_padded_range_reduction_block``);
    # a load or store over it masks the lanes past its length.
    padded_range_blocks: dict[Node, int] = dataclasses.field(default_factory=dict)
    # Tensor index dim -> (block, explicit bound). A synthetic range
    # and a range outside a rolled loop have no active block mask.
    range_coordinates: dict[tuple[Node, int], tuple[int | None, str | None]] = (
        dataclasses.field(default_factory=dict)
    )
    # Stack of ``(if_node_id, branch_side)`` entries describing the
    # mutually-exclusive control-flow branch the current codegen is inside.
    # ``branch_side`` is 0 for the ``if`` body and 1 for the ``else`` body of
    # a given dynamic ``_if``. Two free ``hl.arange`` dims that live in
    # mutually-exclusive branches (their paths diverge at a common ``_if``)
    # may reuse the same synthetic thread axis since only one branch ever
    # runs per program instance.
    branch_path: list[tuple[int, int]] = dataclasses.field(default_factory=list)
    # The branch path captured when each synthetic arange axis was allocated,
    # so a later arange in a mutually-exclusive branch can reuse it.
    synthetic_arange_axis_branch_paths: dict[int, list[list[tuple[int, int]]]] = (
        dataclasses.field(default_factory=dict)
    )
    # The branch path under which a strategy (e.g. a reduction) claimed a
    # thread axis. A free ``hl.arange`` in a branch mutually-exclusive with
    # every recorded user of a strategy axis may reuse that axis instead of
    # claiming a fresh one (which would silently widen the launch block and
    # turn the strategy's single-axis shared-memory reduction into a
    # cross-axis race). Mirrors ``synthetic_arange_axis_branch_paths``.
    strategy_axis_branch_paths: dict[int, list[list[tuple[int, int]]]] = (
        dataclasses.field(default_factory=dict)
    )
    # Free ``hl.arange`` dims whose (joint) thread count would exceed the
    # 1024-thread budget are chunked onto a sequential lane loop instead of
    # claiming a fresh thread axis. Maps the per-arange ``key`` to the
    # resolved per-thread coordinate expression so a load and store over the
    # same arange share one lane loop.
    synthetic_arange_lane_exprs: dict[tuple[object, ...], str] = dataclasses.field(
        default_factory=dict
    )
    # Per root loop: the thread extent of each launch axis the root's own
    # statements (index setup, body, lane loops) read.  A launch narrower
    # than one of them drops that root's threads; a root's axis no
    # statement reads needs one thread (``_launcher_block_arg``).
    root_read_axis_sizes: list[dict[int, int]] = dataclasses.field(default_factory=list)
    # The host remainder fills the device body took over
    # (``append_device_remainder_fills``); their host statements are dropped
    # when the host wrapper is finalized.
    remainder_fills: list[RemainderFill] = dataclasses.field(default_factory=list)
    # The host zero fills whose tensor the kernel writes completely by a
    # lowering's own statements (``grouped_uncovered_rows``: the worklist
    # stores the covered rows and zeroes the others), recorded where those
    # statements are emitted; the fills become ``empty`` when the host
    # wrapper is finalized.
    kernel_zero_fills: list[ZeroFill] = dataclasses.field(default_factory=list)
    # The host statements whose ``sum(0)`` calls the kernel computes
    # (``host_partial_sums.reserve_device_partial_sums``) and the device
    # statements that do it, appended once the body is otherwise complete.
    partial_sums: list[PartialSumStatement] = dataclasses.field(default_factory=list)
    partial_sum_epilogue: tuple[str, ...] = ()
    # ``resident_while_plan``'s memo for this pass's graph copies, which die
    # with the pass (``cute/resident_while.py``).
    resident_while_plans: ResidentWhileMemo = dataclasses.field(default_factory=dict)
    # Whether the kernel's device code holds a float of one byte (fp8, the
    # packed fp4 pair or an e8m0 scale), so that an integer's conversion to a
    # float adds 0.0; None until the first such conversion asks
    # (``handler_ops.integer_to_float_expr``).
    holds_8bit_floats: bool | None = None

    def declare_matmul(self) -> None:
        """A matmul lowering declared itself: ``uses_matmul`` and one more
        declaration.  Declarations are counted, not False-to-True transitions:
        an unrelated matmul path must not inherit a register chain's
        shape-bake exemption (``host_metadata.can_bake_tensor_shapes``)."""
        self.uses_matmul = True
        self.matmul_declaration_count += 1


# One device function of a kernel, as
# ``hoist_warp_reduce.refuse_reductions_left_in_a_kernel`` reads it: the
# refusals that its loops of their own stand in for, and whether its
# statements keep a cross-thread reduce in a loop over its lanes.
LaneReduces = tuple[tuple[str, ...], bool]


class _Rendering(threading.local):
    """The device functions of the kernel that this thread is rendering: one
    list a collector in progress (``collect_lane_reduces``), the innermost
    last.  They are the render's and not the environment's: a render of
    the binding in another thread, or a later one in this thread, has
    lists of its own.  (A context variable would not do: a thread that is
    started with its caller's context shares the lists such a variable
    holds.)"""

    lists: tuple[list[LaneReduces], ...] = ()


_rendering = _Rendering()


@contextlib.contextmanager
def collect_lane_reduces() -> Iterator[list[LaneReduces]]:
    """Collect the device functions rendered inside the block in a list of
    its own.  Whoever opens the block hands the list on when what was
    rendered becomes part of the kernel's module (``CuteRegeneration.scope``
    for a ``generate_ast`` call that returns, ``generate_bounded_cache`` for
    a variant it attaches), and drops it otherwise."""
    functions: list[LaneReduces] = []
    around = _rendering.lists
    _rendering.lists = (*around, functions)
    try:
        yield functions
    finally:
        _rendering.lists = around


def lane_reduce_lists() -> tuple[list[LaneReduces], ...]:
    """The lists of the collectors in progress, the innermost last."""
    return _rendering.lists


def rendered_lane_reduces() -> list[LaneReduces]:
    """The device functions rendered so far of the kernel being rendered,
    in the kernel's order: what the collectors in progress hold."""
    return [function for functions in _rendering.lists for function in functions]


def cute_codegen_state(codegen: GenerateAST) -> CuteCodegenState:
    """The CuTe state of ``codegen`` (``codegen.backend_state``, typed)."""
    return cast("CuteCodegenState", codegen.backend_state)


def cute_env_state(env: CompileEnvironment) -> CuteEnvState:
    """The CuTe state of ``env`` (``env.backend_state``, typed)."""
    return cast("CuteEnvState", env.backend_state)


def new_env_state() -> CuteEnvState:
    """``CuteBackend.new_env_state``."""
    return CuteEnvState()


def new_codegen_state() -> CuteCodegenState:
    """``CuteBackend.new_codegen_state``."""
    return CuteCodegenState()


def new_unseeded_device_state() -> CuteDeviceFunctionState:
    """A bare ``CuteDeviceFunctionState`` (no config read); ``new_device_state``
    seeds it."""
    from .device_state import CuteDeviceFunctionState

    return CuteDeviceFunctionState()


def new_device_state(config: Config) -> CuteDeviceFunctionState:
    """``CuteBackend.new_device_state``: the per-``DeviceFunction`` state,
    seeded from ``config``.

    ``tcgen05_split_k``: the flat grid holds ``split_k`` CTAs per output tile
    (``block_idx // split_k`` is the tile's program id); the tcgen05 pipeline
    marks the config applied or the launch codegen rejects it
    (``DeviceFunction.codegen_function_call``).  A split on the CtaGroup.TWO
    4-CTA cluster (``tcgen05_cluster_split_k``) keeps one program id per
    output tile: its splits are the cluster's CTA pairs, which the persistent
    scheduler places.  So does a split on a persistent pid type: its splits
    are units of the persistent scheduler (``CuteTcgen05MatmulPlan.
    persistent_split_k``).
    """
    state = new_unseeded_device_state()
    split_k = config.get(TCGEN05_SPLIT_K_CONFIG_KEY, 1)
    if (
        isinstance(split_k, int)
        and split_k > 1
        and tcgen05_cluster_split_k(config) == 1
        and config.get("pid_type", "flat") == "flat"
    ):
        state.tcgen05.program_id_divisor = split_k
        state.lanes.launch_grid_multiplier = split_k
    return state


# ---------------------------------------------------------------------------
# The namespaces of CuteDeviceFunctionState
# ---------------------------------------------------------------------------


@dataclasses.dataclass(frozen=True)
class Tcgen05GroupedPreRowsSpec:
    """Scheduler-warp SMEM row-index pre-staging contract for grouped
    ``cp.async.cg`` A-producers."""

    rows_ptr: str
    source_name: str
    index_name: str
    keep_name: str
    warp_idx_var: str
    lane_idx_var: str
    raddr_var: str
    nbytes_var: str
    cta_rows: int
    source_m_tile: int
    cluster_m: int
    sched_stage_count: int
    x_rows: int
    index_div: int
    has_keep: bool
    keep_bound: int
    num_a_warps: int
    warp_begin: int


@dataclasses.dataclass
class CuteTcgen05State:
    """The tcgen05 GEMM pipeline's per-kernel state (``cute_state.tcgen05``)."""

    store_values: dict[str, CuteTcgen05StoreValue] = dataclasses.field(
        default_factory=dict
    )
    grouped_tail_proofs: dict[Node, Tcgen05GroupedTailEpilogueMatch] = (
        dataclasses.field(default_factory=dict)
    )
    # A same-graph fanout shares one accumulator pipeline transaction.
    # The first store waits; the final store releases/advances only after
    # every output has read TMEM. Each TMA store gets separate descriptors.
    # A members loop's stores share one C ring (the first member store's
    # ``(sD layout, sD)``), keyed like ``emitted_store_nodes``.
    member_c_rings: dict[int, tuple[str, str]] = dataclasses.field(default_factory=dict)
    emitted_store_nodes: dict[int, set[Node | None]] = dataclasses.field(
        default_factory=dict
    )
    # Bytes of the row stages that the stores of one accumulator have
    # allocated in the one CTA its tile renders as (keyed like
    # ``emitted_store_nodes``; ``CuteTcgen05StoreValue.demoted_cta_smem_left``
    # is what they are held against).
    demoted_row_stage_bytes: dict[int, int] = dataclasses.field(default_factory=dict)
    pending_paired_stores: dict[Node, list[FanoutStore]] = dataclasses.field(
        default_factory=dict
    )
    # The epilogues that wait for the last store of their loop.
    pending_store_loops: dict[int, list[ast.AST]] = dataclasses.field(
        default_factory=dict
    )
    fanout_shared_rings: dict[Node, FanoutSharedRing] = dataclasses.field(
        default_factory=dict
    )
    # FX matmul / hl.dot / addmm nodes lowered through tcgen05. The store
    # path uses this to recognize fused epilogue chains that must use the
    # tcgen05 store splice instead of falling through to SIMT store codegen.
    matmul_fx_nodes: set[Node] = dataclasses.field(default_factory=set)
    # A members loop's first chain -> its pipeline's result variable, which
    # the later chains' store values alias (``cute_mma._mma_member_chains``).
    member_owner_results: dict[Node, str] = dataclasses.field(default_factory=dict)
    # A member-major members loop's member index: the pid variable of the
    # persistent scheduler's leading axis (``CuteBackend.leading_virtual_pid_axis``).
    member_index_var: str | None = None
    # Pointwise ops on a tcgen05 epilogue chain whose block-id re-binding
    # check waits for the store's epilogue classifier
    # (``cute_reshape.check_pointwise_rebound_block_ids``).
    deferred_rebound_pointwise_nodes: list[Node] = dataclasses.field(
        default_factory=list
    )
    # ``build_inner_outputs_index_from_graphs`` of the codegen graphs,
    # built once for those checks (the graphs are fixed per codegen).
    rebound_inner_outputs_index: dict[int, tuple[Node | None, ...]] | None = None
    # tcgen05 matmul anchor -> registered result var. Fused epilogue walks
    # from a store value back to the anchor and reuses the store value
    # registered under this result var, even when user-visible names were
    # renamed through casts or epilogue nodes.
    matmul_fx_node_result_vars: dict[Node, str] = dataclasses.field(
        default_factory=dict
    )
    # Row-vector operands the epilogue role prefetches one tile ahead
    # (``Tcgen05EpiRowPrefetch``).
    epi_row_prefetches: list[Tcgen05EpiRowPrefetch] = dataclasses.field(
        default_factory=list
    )
    # The next tile's partition of the epilogue-issued aux ring, which the
    # epilogue role's scheduler lookahead binds (``Tcgen05EpiAuxLookahead``).
    epi_aux_lookahead: Tcgen05EpiAuxLookahead | None = None
    # The work tile one step ahead of the epilogue role's, which the role's
    # scheduler lookahead (``scheduler_pids``) binds when the store stages the
    # CTA's last tile in the drained A ring (``cute_mma``'s
    # ``tcgen05_last_tile_staging``); "" when no store does.
    epi_last_tile_next_work: str = ""
    # The barrier behind a K loop that all warps share, which a store that
    # orders itself after the loop takes out again
    # (``store_epilogue._loop_barrier_to_drop``).
    loop_barrier: ast.stmt | None = None
    fragment_epilogue_plan: Tcgen05FragmentEpiloguePlan | None = None
    # Rejected proofs are stable for this per-config codegen state. Keep
    # the tile shape in the key so callers cannot accidentally reuse a
    # verdict if this helper is ever exercised with multiple shapes.
    rejected_fragment_epilogue_plans: set[tuple[Node, int, int, int]] = (
        dataclasses.field(default_factory=set)
    )
    # The first reason a plan above was refused: what the config's error says.
    fragment_epilogue_decline: Tcgen05EpilogueDecline | None = None
    # The row-reduction sinks (``tcgen05.row_reduction``) of each registered
    # matmul, in graph order, the sink of each store and owned node, and the
    # sink stores whose accumulator walk was emitted.
    row_reduction_sinks: dict[Node, tuple[Tcgen05RowReductionSink, ...]] = (
        dataclasses.field(default_factory=dict)
    )
    row_reduction_sink_of: dict[Node, Tcgen05RowReductionSink] = dataclasses.field(
        default_factory=dict
    )
    emitted_row_reduction_stores: set[Node] = dataclasses.field(default_factory=set)
    # Each sink's ride on a tile store (by the sink's store), and the sinks
    # riding each tile store, in graph order.
    row_reduction_rides: dict[Node, Tcgen05RowReductionRide] = dataclasses.field(
        default_factory=dict
    )
    row_reduction_riders: dict[Node, list[Tcgen05RowReductionSink]] = dataclasses.field(
        default_factory=dict
    )
    # The row-scatter sinks (``tcgen05.row_scatter``) of each registered matmul,
    # in graph order, the sink of each store and owned node, and the sink stores
    # whose accumulator walk was emitted.
    row_scatter_sinks: dict[Node, tuple[Tcgen05RowScatterSink, ...]] = (
        dataclasses.field(default_factory=dict)
    )
    row_scatter_sink_of: dict[Node, Tcgen05RowScatterSink] = dataclasses.field(
        default_factory=dict
    )
    emitted_row_scatter_stores: set[Node] = dataclasses.field(default_factory=set)
    # Per-tile SMEM exchange buffer sized by
    # ``tcgen05_col_reduction_exchange_bytes(bn, col_sink_count)`` (4 warps * bn
    # floats per column sink), plus cluster sync barriers/phase for 2-CTA
    # (bm=256) column reductions.
    col_reduction_exchange_var: str | None = None
    col_reduction_exchange_capacity: int = 0
    col_reduction_ready_mbar_var: str | None = None
    col_reduction_done_mbar_var: str | None = None
    col_reduction_phase_var: str | None = None
    # Unified staged/sub-group TMEM epilogues (``tcgen05.epilogue_dag``):
    # keyed by matmul anchor and by every store/owned node, plus emitted stores.
    staged_epilogues: dict[Node, Tcgen05StagedEpilogue | None] = dataclasses.field(
        default_factory=dict
    )
    staged_epilogue_of: dict[Node, Tcgen05StagedEpilogue] = dataclasses.field(
        default_factory=dict
    )
    emitted_staged_stores: set[Node] = dataclasses.field(default_factory=set)
    matmul_plan: CuteTcgen05MatmulPlan | None = None
    # The FX graph of the K loop whose product registered ``matmul_plan``.
    matmul_plan_graph: torch.fx.Graph | None = None
    # Variable-name containers allocated in cute_mma and consumed by
    # program_id / memory_ops role builders.
    sched_pipeline_plan: _Tcgen05SchedPipelinePlan | None = None
    aux_pipeline_plan: _Tcgen05AuxPipelinePlan | None = None
    ab_startup_prefill: Tcgen05AbStartupPrefill | None = None
    # Name of the CLC throttle named barrier once the TMA-load role has
    # emitted its per-tile credit (``cute_mma``); the scheduler-warp body
    # (``program_id``) syncs on it before every CLC query only then, so a
    # producer path without the credit never leaves the scheduler waiting.
    clc_throttle_barrier: str | None = None
    # Direct Tile-0 hardware multicast CLC fast path (``PipelineClcFetchAsync``
    # + ``issue_clc_query(..., multicast=True)``): consumer roles start Tile 0
    # directly from ``block_idx()`` and decode Tile 1+ from their local
    # multicast CLC response slots with ``elect_one()`` warp-leader release.
    clc_direct_multicast: bool = False
    # Under ``clc_direct_multicast`` with ``cute_pdl=True`` and default
    # ``cute_pdl_release="auto"``, the TMA-load role releases dependents once
    # right after its ``while`` loop exits (once CLC cancellation has drained
    # the launch queue), instead of at entry where the dependent grid races
    # ``try_cancel``.
    pdl_clc_after_tma_release: bool = False
    # The materialized-operand dependency wait was emitted inside the
    # initial AB prefetch (independent operand first); the role-local
    # prelude must not wait again ahead of those loads.
    pdl_wait_in_prefetch: bool = False
    # ``cute_pdl`` on a tcgen05 kernel: the launch carries ``use_pdl`` and
    # the generic entry wait (``passes.pdl.pdl_applies``) heads
    # the body, ahead of every prologue read.
    pdl_entry_wait: bool = False
    # One-shot clustered tcgen05 kernels: the cluster ``pipeline_init_arrive``
    # statement after which ``program_id`` re-emits the TMA-load warp's
    # role block (see ``cute_mma`` ``tcgen05_hoist_tma_role``).
    tma_role_hoist_anchor: ast.stmt | None = None
    # The operand L2 prefetch of a one-tile CTA that an epilogue warp issues
    # in place of the hoisted TMA-load role (``cute_mma``
    # ``tcgen05_side_l2_prefetch_warp``): the statement, which reads the
    # tile's offsets, that warp's index, and the test under which the warp
    # runs it (the dependency is pending). ``program_id`` renders it under
    # tile coordinates of the warp's own in a block
    # (``side_operand_l2_prefetch_block``, set once the role-local TMA-load
    # block is built) that it places behind the tensor-memory allocation
    # barrier (``side_operand_l2_prefetch_anchor``).
    side_operand_l2_prefetch: tuple[ast.stmt, int, str] | None = None
    side_operand_l2_prefetch_block: ast.stmt | None = None
    side_operand_l2_prefetch_anchor: ast.stmt | None = None
    # Row-union kernels whose TMA-load role is hoisted: the cluster
    # ``pipeline_init_wait`` the role executes once in its prelude, after
    # its scheduler setup and ahead of its persistent loop.
    tma_role_prelude_wait: str | None = None
    # ``cute_pdl`` on a persistent role-local tcgen05 kernel: the TMA-load
    # role's ``griddepcontrol_wait`` is emitted per tile right ahead of the
    # first stage (``cute_mma``), after the tile's address math, so
    # ``program_id`` leaves the role's prelude without a wait.
    tma_role_wait_per_tile: bool = False
    # One-shot TMA-load role setup (the once-per-CTA TMA partitions of
    # the whole tiled operands, ``cute_mma``) that ``program_id`` places
    # in the role's prelude ahead of its cluster join.
    tma_role_prelude_stmt_ids: set[int] = dataclasses.field(default_factory=set)
    per_tile_stmt_ids: set[int] = dataclasses.field(default_factory=set)
    post_loop_stmt_ids: set[int] = dataclasses.field(default_factory=set)
    tma_load_role_stmt_ids: set[int] = dataclasses.field(default_factory=set)
    mma_exec_role_stmt_ids: set[int] = dataclasses.field(default_factory=set)
    grouped_a_producer_role_stmt_ids: set[int] = dataclasses.field(default_factory=set)
    grouped_a_producer_role_tail_stmts: list[ast.stmt] = dataclasses.field(
        default_factory=list
    )
    grouped_pre_rows: Tcgen05GroupedPreRowsSpec | None = None
    grouped_a_coop_fwd_role_stmt_ids: set[int] = dataclasses.field(default_factory=set)
    prologue_xform_role_stmt_ids: set[int] = dataclasses.field(default_factory=set)
    prologue_coop_fwd_role_stmt_ids: set[int] = dataclasses.field(default_factory=set)
    prologue_suppressed_nodes: set[Node] = dataclasses.field(default_factory=set)
    # Verified side K-reduction handoff and suppressed root/loop nodes
    # (``tcgen05/side_k_reduction.py``).
    side_k_reduction_epilogue: SideKReductionEpilogueHandles | None = None
    side_k_reduction_absorbed_loops: set[Node] = dataclasses.field(default_factory=set)
    side_k_reduction_suppressed_root_nodes: set[Node] = dataclasses.field(
        default_factory=set
    )
    side_k_reduction_active_anchors: set[Node] = dataclasses.field(default_factory=set)
    epi_role_stmt_ids: set[int] = dataclasses.field(default_factory=set)
    epi_role_prelude_stmt_ids: set[int] = dataclasses.field(default_factory=set)
    epi_role_full_tile_stmt_ids: set[int] = dataclasses.field(default_factory=set)
    epi_role_edge_tile_stmt_ids: set[int] = dataclasses.field(default_factory=set)
    epi_role_tile_counter_var: str | None = None
    epi_role_tile_counter_increment_per_tile: bool = True
    # Root-graph FX nodes of small 2-D auxiliary row reductions lowered inline
    # inside the tcgen05 epilogue (``_AuxiliaryTensorLoadExpr.colvec_row_reduce``).
    colvec_row_reduce_suppressed_root_nodes: set[Node] = dataclasses.field(
        default_factory=set
    )
    cluster_shape: tuple[int, int, int] | None = None
    # ``tcgen05_fallback_cluster``: the fallback cluster the preferred
    # ``cluster_shape`` launches with, and the ``cutlass.Constexpr`` body
    # parameter (``True`` in the fallback body) the cluster-shape-dependent
    # statements select on (``fallback_cluster_select``).
    fallback_cluster_shape: tuple[int, int, int] | None = None
    fallback_cluster_var: str | None = None
    # The kernel parameters the fallback body receives in place of the
    # preferred body's (the A/B TMA atoms built without the multicast across
    # the cluster's N lanes): preferred name -> fallback name.
    fallback_cluster_twin_args: dict[str, str] = dataclasses.field(default_factory=dict)
    # Device tensor name -> Cutlass dtype string for the tensors whose element
    # type a kernel states itself (emitted as ``_helion_cute_compiled_dtypes``
    # and compared by ``launcher._validate_compiled_dtypes``): among them the
    # output of a direct-store kernel that omits ``tcgen05_d_tma``, the SIMT
    # GEMV tensors and the blocked int32 prefix's source and destination.
    compiled_dtypes: dict[str, str] = dataclasses.field(default_factory=dict)
    # Dual-accumulator stacked-B (``tcgen05/dual_b.py``): secondary -> primary
    # addmm FX node map and matched dual-B epilogue plans keyed by primary dot.
    dual_b_primary: dict[Node, Node] = dataclasses.field(default_factory=dict)
    dual_b_matches: dict[Node, DualBMatch] = dataclasses.field(default_factory=dict)
    # Sequential K-loop accumulation (``tcgen05/k_parts.py``): outer ``_for_loop``
    # FX nodes of earlier K-parts absorbed into the chain's final K-part pipeline,
    # and the anchor dot FX nodes whose earlier K-parts were absorbed.
    k_parts_absorbed_loops: set[Node] = dataclasses.field(default_factory=set)
    k_parts_active_anchors: set[Node] = dataclasses.field(default_factory=set)
    # Grouped dual-B shared-A worklist: primary addmm FX node -> result var,
    # kept separate from ``member_owner_results`` so ordinary two-member GEMMs
    # stay untouched.
    grouped_dual_b_owner_results: dict[Node, str] = dataclasses.field(
        default_factory=dict
    )
    # Hierarchical K-loop contraction: outer ``_for_loop`` FX node mapped to
    # ``(inner_graph_id, k_total_size)`` so codegen bypasses the outer loop
    # header and emits one flattened K loop over the hierarchical TMA layout.
    hier_k_bypassed_outer_loops: dict[Node, tuple[int, int]] = dataclasses.field(
        default_factory=dict
    )
    hier_k_bypassed_block_ids: set[int] = dataclasses.field(default_factory=set)
    block_shape: tuple[int, int, int] | None = None
    # ``min_blocks_per_mp`` the tcgen05 role launch requires (the
    # epilogue warp groups' 10+-warp block runs without a ``setmaxnreg``
    # split and needs ptxas to cap the per-thread allocation at
    # ``65536 / threads``); emitted as ``_helion_cute_min_blocks_per_mp``
    # by the device function.
    min_blocks_per_mp: int | None = None
    # Active block-id remapping for matmul operand re-materialization.
    # Maps a source block_id (e.g. the rhs operand's loop-invariant
    # contraction index) to the active contraction block_id so a
    # re-lowered operand load reads ``rhs[..., k, ...]`` per contraction
    # step instead of the loop-invariant ``rhs[..., m, ...]``.  Empty
    # except while re-materializing a matmul operand load.
    matmul_operand_block_remap: dict[int, int] = dataclasses.field(default_factory=dict)
    # Active block-id -> raw index-expression override for matmul operand
    # re-materialization.  Used by the static-MN-collapse baddbmm path: the
    # rhs free (N) axis shares a block_id with the lhs M (output) axis, so
    # the standard resolver would index the rhs at the M thread index
    # (computing only the diagonal).  Re-lowering the rhs with this override
    # makes its N axis read a serial N-loop variable instead, and suppresses
    # masking for that axis (the serial loop already covers exactly [0, C)).
    # Empty except while re-materializing such an operand load.
    matmul_operand_index_override: dict[int, str] = dataclasses.field(
        default_factory=dict
    )
    # ``tcgen05_split_k``: the flat grid carries ``divisor`` CTAs per
    # output tile, so the program-id decode reads ``block_idx // divisor``
    # and the launch grid is multiplied by it
    # (``CuteLaneState.launch_grid_multiplier``).  ``split_k_applied``
    # records that the tcgen05 pipeline honored the split; the launch
    # codegen rejects the config otherwise.
    program_id_divisor: int = 1
    split_k_applied: bool = False
    tile_factor_applied: bool = False


@dataclasses.dataclass
class CuteFlashState:
    """The attention bodies' per-kernel state (``cute_state.flash``)."""

    # Set by the backend's flash-attention detector when the fused
    # tcgen05 QK->softmax->PV path is active (HELION_CUTE_FLASH). Holds the
    # tile_n device-loop block ids. The dedicated flash codegen emits the
    # whole device body and host launch.
    block_ids: list[int] | None = None
    score_plan: AttentionScorePlan | None = None
    # Set by the flex-envelope matcher (``flex_match.py``): the
    # whole-graph-set match, probed once per device function. Every
    # device loop of the two BlockMask list walks answers ``mma_mode``
    # from it, and the flash codegen reads its operands from it.
    flex_match: FlexMatch | None = None
    flex_probed: bool = False
    # Launch block thread count for the flash path: 128 (single-warpgroup
    # Stage-3) or 256 (Stage-4 warp-spec, double-buffered-S overlap).
    threads: int = 128
    # Set by the gated (softmax-free) attention detector: the matched
    # kernel facts plus the config-selected KV tile / TMA ring depth.
    gated_match: GatedAttentionPlan | None = None
    # Config-independent gated match, probed once per device function
    # (``gated_probed`` records that the probe ran).
    gated_probe: GatedAttentionMatch | None = None
    gated_probed: bool = False
    # Set by the backward-attention detector (cute_flash_bwd.py): the
    # matched kernel facts and the inner Q-loop block ids.
    bwd_match: AttentionBwdMatch | FlexBwdMatch | None = None
    bwd_block_ids: list[int] | None = None
    # The FlexAttention backward envelope (``flex_bwd_match.py``): the
    # whole-graph-set match, probed once per device function.
    flex_bwd_match: FlexBwdMatch | None = None
    flex_bwd_probed: bool = False


@dataclasses.dataclass(frozen=True)
class UnevenTile:
    """A tile whose elements its vector lanes do not divide.  One over several axes has
    a flat ``offset``, from which each lane makes ``indices`` into the ``extents``:
    ``indices_1 = offsets_0_1 % 31`` and ``indices_0 = offsets_0_1 // 31``."""

    offset: str | None = None
    indices: tuple[str, ...] = ()
    extents: tuple[int, ...] = ()


class WarpReduction(NamedTuple):
    """What a plain ``cute.arch.warp_reduction_*(v, threads_in_group=threads)`` combines."""

    threads: int
    # The launch axes that its threads lie along, and how far apart neighbours on each are.
    strides: tuple[tuple[int, int], ...]


@dataclasses.dataclass
class CuteLaneState:
    """Lane loops, thread axes and the launch shape (``cute_state.lanes``)."""

    # If the entire body exceeds its shared-memory budget, retry with
    # rolled lanes only when a register tile contributed to the charge.
    register_tile_smem: bool = False

    # Original schedule induction variables. Rewrite their Int64 ranges only
    # after the footprint and vector-tail passes have seen the logical loop.
    wide_pid_loops: set[str] = dataclasses.field(default_factory=set)
    # Physical (axis, thread extent) for grid index/base assignments.
    # The launcher consults only names that survive final AST lowering;
    # this does not depend on blocked/strided index-expression spelling.
    grid_thread_extents: dict[str, tuple[int, int]] = dataclasses.field(
        default_factory=dict
    )
    # A warp shuffle uses its reduction axis even if no operand reads the
    # corresponding thread index (for example after a singleton expansion).
    warp_reduction_axes: set[int] = dataclasses.field(default_factory=set)
    # The same ``(axis, thread extent)`` from every grid index producer,
    # registered without the search-fact gates ``grid_thread_extents``
    # carries; read only by the structural ``LaunchShape`` fact
    # (``cute/launch_shape.py``, check mode).
    launch_thread_extents: dict[str, tuple[int, int]] = dataclasses.field(
        default_factory=dict
    )
    # The launch-shape check's record for this render (``check_launch_shape``).
    launch_shape_check: dict[str, object] | None = None
    # The CTA count of a launch the launcher sizes from a wrapper plan
    # instead of the program-id grid (the register-MMA flash backward
    # runs one CTA per ``kv_rows`` KV rows: ``total_tiles`` of its
    # plan); None when the program-id grid is the launch grid.  The
    # dependent-launch release rule (``_implicit_pdl_release``) counts
    # the launch's CTAs from it.
    launch_ctas: int | None = None
    # Persistent grid CTA count for vertical GEMM chains (``cute_mma_dag_tcgen05_vertical``).
    vertical_chain_grid_ctas: int | None = None
    # Grid V-loop wrappers (by constexpr lane variable) and sinkable scalar
    # loads (by pointer expression) for ``cute/sink_vector_loops.py``.
    vloop_sink_wrappers: dict[str, CuteVloopWrapperFact] = dataclasses.field(
        default_factory=dict
    )
    vloop_sink_loads: dict[str, CuteVloopLoadFact] = dataclasses.field(
        default_factory=dict
    )
    vloop_sink_stores: dict[str, CuteVloopStoreFact] = dataclasses.field(
        default_factory=dict
    )
    # The hoisted packets of a tile or a rolled row loaded by a predicated load,
    # which leaves zeros where the packet's guard fails
    # (``LanePacketEmitter.hoist_load`` under ``cute_guarded_lanes``): their
    # lanes take no select against the mask.  Each with the load it is where
    # that guard is known to hold, as a template over its ``{pointer}``
    # (``guarded_lanes`` renders it for a packet whose whole predicate the
    # guard of its store implies).
    zero_filled_packets: dict[str, str] = dataclasses.field(default_factory=dict)
    # The hoisted packets of a looped reduction whose lanes take no select
    # although their guard turns threads off: no consumer observes those
    # lanes (``memory_ops._cute_reduction_packet_fill_is_dead``), which hold
    # the bytes of the in-bounds anchor.  The exact division reads them as
    # it reads a masked select (``hoist_loop_invariant_recip``).
    unselected_packets: set[str] = dataclasses.field(default_factory=set)
    # The lane loops of full slices, by lane variable: the slice's block.  The
    # number in a variable's name is no block: a second loop over block 1 is
    # ``reduction_vec_lane_2``.
    full_slice_lanes: dict[str, int] = dataclasses.field(default_factory=dict)
    # The variables that tell whether a chunk of a rolled full slice lies inside
    # it (``LaneLoopContext.chunk_full_var``).
    whole_chunk_flags: set[str] = dataclasses.field(default_factory=set)
    # The tiles whose elements their vector lanes do not divide, by lane variable.
    # Such a tile stores whole packets and its last elements one by one, beside loads
    # that may stay elements (``vectorize_affine_tile_lanes``).
    uneven_tiles: dict[str, UnevenTile] = dataclasses.field(default_factory=dict)
    # Persistent-reduction lane loops walking several V-wide chunks per
    # thread, by lane variable: V.  The branch-local persistent vectorizer
    # places one packet per chunk in them.
    chunked_reduction_lanes: dict[str, int] = dataclasses.field(default_factory=dict)
    # The lane loops of masked persistent rows that unroll their lanes
    # (``CutePersistentReductionEmitter._plan_unrolled_masked_row``), by lane
    # variable: the lane's index variable.  The branch-local persistent
    # vectorizer loads their packets predicated, zeros past the row.
    unrolled_masked_row_lanes: dict[str, str] = dataclasses.field(default_factory=dict)
    # The rows that are scanned in packets, by the variable of their lane loop, and the
    # scans over them, by their result (``cute/packet_scans.py``).
    packet_scan_rows: dict[str, PacketScanRow] = dataclasses.field(default_factory=dict)
    packet_scans: dict[str, PacketScan] = dataclasses.field(default_factory=dict)
    # For each leading store, the scanned axes its pass must cover
    # and the root graph id for ScanViewsUnplaced. The pass also
    # finishes any outer lanes around the store.
    stores_before_scan: dict[ast.stmt, tuple[set[str], int]] = dataclasses.field(
        default_factory=dict
    )
    # The lane loops of persistent rows of packets that pad nothing
    # (``cute_vector_widths`` above 1, no row mask) and load along the row
    # under an ``extra_mask`` (the parts of a cat), by lane variable: the
    # lane's index variable.  Their flat accesses take packets as an unrolled
    # masked row's do, and the branch-local persistent vectorizer loads their
    # guarded packets predicated, zeros where the guard fails: a part of a cat
    # a channel does not read issues no load.
    vector_row_lanes: dict[str, str] = dataclasses.field(default_factory=dict)
    # The other lane loops of such rows, which load along the row through an index
    # (``cute_indexed_packets``): the same for the tensors that the kernel only loads.
    indexed_row_lanes: dict[str, str] = dataclasses.field(default_factory=dict)
    # The lane loops of persistent rows of packets that a load takes at the place an
    # index names (``x[idx[tile], :]``), by lane variable: the lane's index variable.
    # The packets of such a row load predicated: its bound (``idx[tile] < n``) is one
    # value for the packet.  Only for the tensors of ``picks_rows_in_packets``.
    picked_row_lanes: dict[str, str] = dataclasses.field(default_factory=dict)
    # ``cute_vloop_sink`` shaped the code ahead of the sink (it kept the
    # vectorized grid axis on thread x, or respelled a flattened tile's index
    # for it); when no V-loop is sunk after all, codegen restarts with the
    # knob off.
    vloop_sink_shaped_code: bool = False
    # The vector loops (by constexpr lane variable) with an access whose
    # address ``cute_vloop_sink`` respelled for the sink: a flattened gather
    # that is contiguous along the lane (``_cute_flat_gather_sink_pointer``).
    # The loops inside such a vector loop are the sink's to interchange, so
    # no component packet takes them (``_cute_component_store_ctx``).
    vloop_sink_shaped_lanes: set[str] = dataclasses.field(default_factory=set)
    # The sinking pass unrolled a lane loop itself (``cute_lane_unroll``);
    # otherwise the loads-first unroll of ``cute/unroll_lane_loads.py``
    # applies to the sunk lane loops once their packets are placed.
    vloop_sink_unrolled: bool = False
    # ``(subject, per-axis thread extents)`` a cross-lane reduce (a staged
    # matmul product sum or a lane-loop reduction marker) assumed for the
    # launch of an ``hl.barrier()`` kernel.  The launcher rejects a final
    # block shape that differs from them on any axis.
    multi_phase_lane_reduce_layouts: list[tuple[str, dict[int, int]]] = (
        dataclasses.field(default_factory=list)
    )
    # The launch axis and the threads of each sum over K that the threads of a
    # tile share, e.g. (0, 8) for
    #     acc = base + warp_reduction_sum(dot_acc, threads_in_group=8)
    # A launch with another width there would add other products.
    matmul_sum_threads: list[tuple[int, int]] = dataclasses.field(default_factory=list)
    # The threads that a plain ``cute.arch.warp_reduction_*`` combines
    # (``record_warp_reduction``).  Not for the plans that own their whole launch.
    warp_reductions: set[WarpReduction] = dataclasses.field(default_factory=set)
    # SIMT reduction-kernel thread-block cluster width (from the
    # ``cute_cluster_n`` config knob, applied by
    # ``PerThreadNDTileStrategy`` when a lane-looped axis is split
    # across cluster CTAs).  1 = no cluster.
    simt_cluster_n: int = 1
    # A trailing grid dim of CTAs forming one thread-block cluster per
    # program id (the ``cute_mma_dag`` cluster split of a full-slice
    # axis); 1 for an ordinary launch.
    grid_cluster_n: int = 1
    # Number of DSM cluster-reduce call sites emitted; > 0 makes the
    # device function emit one mbarrier fence + cluster arrive/wait
    # after the preamble (covering every site's mbarrier init).
    simt_cluster_reduce_sites: int = 0
    # Constexpr V-loop variables that enclose a reduction over ANOTHER block
    # (``s[tile] = x[tile, :].sum(-1)`` with a vector width on ``tile``):
    # each V lane is a different output element, so
    # ``cute/hoist_warp_reduce.py`` must not fold the lanes into one
    # accumulator before the cross-thread reduce.  The V-loop is a tile's or
    # that of a kept full-slice dim's reduction strategy
    # (``out[tile, :] = x[tile, :, :].sum(-1)`` with vector lanes on the row).
    unfoldable_vec_lanes: set[str] = dataclasses.field(default_factory=set)
    # Matmul ``dot_acc`` running sums whose K-loop carry is only exact
    # once ``hoist_lane_invariant_chunk_recurrence`` restructures it to
    # update once per tile (``cute/matmul_fallback.py``); a nest the pass
    # does not recognize is rejected rather than summed across tiles.
    chunk_recurrence_running_sums: set[str] = dataclasses.field(default_factory=set)
    # Names of matmul-fallback running-sum accumulators emitted as
    # ``acc = acc + product`` inside a constexpr V-loop.  The
    # ``hoist_warp_reduce`` pass reads this to reduce the FINAL value once
    # (instead of building a per-lane V-fold, which would double-count the
    # already-accumulated running sum).  See ``_emit_cute_matmul``.
    matmul_running_sums: set[str] = dataclasses.field(default_factory=set)
    # The dtype each direct warp reduction combines in (``warp_reduction_sum``,
    # ``warp_reduction_max`` and the generic ``warp_reduction``), by the text
    # of the value it reduces: a name, or an expression such as an argmax's
    # index candidate (``CuteBackend.reduction_expr``, where its caller
    # passes the dtype).  The call names no
    # dtype (a grouped helper's identity argument does), so
    # ``hoist_warp_reduce`` looks up the input name of a call it folds here
    # to type its V-fold; ``None`` for a text recorded with two dtypes.
    reduce_input_dtypes: dict[str, str | None] = dataclasses.field(default_factory=dict)
    # Rolled reductions over a symbolic extent expose their trip count as
    # a host-computed ``cutlass.Constexpr`` kernel parameter so the
    # two-pass load fuser can size a per-thread register cache that is
    # exact for every runtime extent.  Keyed by the roll's offset variable
    # (``roffset_N``), the loop target the AST passes see: (size-hint trip
    # count used for profitability decisions, constexpr parameter name).
    dynamic_reduction_trips: dict[str, tuple[int, str]] = dataclasses.field(
        default_factory=dict
    )
    # Cross-thread reductions over a block that a device loop's VECTORIZED
    # lane loop distributes (several packets per thread per trip).  The
    # reduce is emitted once per lane and so reduces one lane's packet;
    # ``cute/fold_lane_reductions.py`` folds the per-lane partials across
    # the unrolled lanes and runs the cross-thread combine once per trip.
    # The lane variable of each such loop, mapped to the keys of the
    # reduce calls emitted inside it (``fold_site_key``: the call with its
    # input replaced).  Two loops may emit identical calls (the grouped
    # warp reduce takes a raw thread-index expression), so the lane
    # variable is the primary key.
    lane_fold_reduce_sites: dict[str, set[str]] = dataclasses.field(
        default_factory=dict
    )
    # The same sites with the value each reduces (``fold_site_identity``),
    # which the key leaves out: ``hoist_warp_reduce`` refuses a lane loop
    # it does not fold that keeps one of them, and a reduce of another
    # block with the same key is not one.
    lane_fold_site_identities: dict[str, set[tuple[str, str]]] = dataclasses.field(
        default_factory=dict
    )
    # The sums after a device loop that read a carry which folded the lanes
    # of that loop's own blocks (``cute/lane_merged_carries.py``): each with
    # those blocks (canonical ids) and the thread-block-cluster width that
    # loop divided each by (``lane_cluster_split.loop_cluster_n``).  A thread
    # holds the sum of the lanes it ran in the loop, so the sum adds across
    # that width.  The width is the one of the carry's own loop: a loop of
    # another strategy over the same block may be split where this one is
    # not.
    lane_merged_carry_sums: dict[Node, dict[int, int]] = dataclasses.field(
        default_factory=dict
    )
    resident_reduction_layouts: dict[str, ResidentReductionLayout] = dataclasses.field(
        default_factory=dict
    )
    # A reshape can reuse source lanes and leave its synthetic loop dead.
    # Resolve this recorded alternative only after actual loop pruning.
    reshape_lane_fallbacks: dict[str, tuple[str, int, int, str]] = dataclasses.field(
        default_factory=dict
    )
    reshape_physical_fallbacks: dict[str, tuple[int, int, str]] = dataclasses.field(
        default_factory=dict
    )
    resident_sequence_regions: dict[int, SequenceRegion] = dataclasses.field(
        default_factory=dict
    )
    completed_matmul_sums: dict[Node, CompletedMatmulSum] = dataclasses.field(
        default_factory=dict
    )
    # ``hl.atomic_add`` nodes that receive the per-K-lane partial sums of a
    # scalar matmul whose K axis is split across a serial lane loop
    # (``cute/matmul_fallback.py``), mapped to the lane variables of those
    # loops.  Such an atomic varies along the loop although its index does
    # not cover the loop's block, so the atomic lowering does not record
    # it as uniform along the loop (``atomic_ops._cute_uniform_lane_vars``).
    per_lane_atomic_lane_vars: dict[Node, set[str]] = dataclasses.field(
        default_factory=dict
    )
    # Exact fp32 SIMT GEMM sites awaiting ``lower_simt_gemm``.
    simt_gemm_sites: list[SimtGemmSite] = dataclasses.field(default_factory=list)
    collective_lane_loop_suppression_vetoed: bool = False
    suppress_root_lane_loops: bool = False
    collective_mma_sites: list[CollectiveMmaSite] = dataclasses.field(
        default_factory=list
    )
    collective_mma_static_layouts: bool = False
    # Late scalar-recipe staging may compose several contractions. These
    # statements access only fresh compiler-owned shared buffers, so later
    # sites can keep proving effects against the original global accesses.
    collective_mma_emitted_stmt_ids: set[int] = dataclasses.field(default_factory=set)
    collective_mma_shared_results: set[str] = dataclasses.field(default_factory=set)
    collective_mma_pure_stmt_ids: set[int] = dataclasses.field(default_factory=set)
    # Collective operand loads registered for later codegen decisions.  FX
    # node object identities drive the regular load suppression; this is
    # scoped to one codegen pass where the FX graph and AST lists retain the
    # same objects.  Node names are only unique within one graph: the root
    # graph's first load is ``load`` like the K loop's operand load.
    collective_handled_loads: set[Node] = dataclasses.field(default_factory=set)
    collective_register_chain_lowered: bool = False
    collective_register_chain_block_dims: tuple[int, int, int] | None = None
    # Launch shape ``finalize_shared_reduce_groups`` sized the shared
    # cross-warp reductions for (None when it rewrote nothing); the
    # launcher refuses to emit a different ``block=`` for such a body.
    shared_reduce_launch_block: tuple[int, int, int] | None = None
    # A warp-local fragment consumes, but does not set, the final CTA dimensions.
    shared_fragment_uses_warps: bool = False
    # A computed matrix gather uses the x coordinate as the hardware lane.
    register_gather_x_warp: bool = False
    # Whether the root's writes leave each element to one thread
    # (``warp_gather._owned_matrix_writes``), by (lane block, row block).
    warp_gather_writes: dict[tuple[int, int], bool] = dataclasses.field(
        default_factory=dict
    )
    # Minimum x threads required by the warp-partitioned row sums in this
    # kernel. Zero means that no row-sum partition was emitted.
    warp_row_threads: int = 0
    # A complete physical warp owns a scalar row; all other warps skip it.
    has_singleton_warp_rows: bool = False
    spare_row_witness: tuple[str, str, ast.expr] | None = None
    pending_warp_row_unrolls: list[WarpRowUnroll] = dataclasses.field(
        default_factory=list
    )
    unrolled_warp_row: bool = False
    # Exact CTA shapes used to assign independent output columns to threads.
    ordered_column_dims: set[tuple[int, int, int]] = dataclasses.field(
        default_factory=set
    )
    single_row_publication_dims: set[tuple[int, int, int]] = dataclasses.field(
        default_factory=set
    )
    packed_row_publication: bool = False
    cooperative_pair_producer: PublishedPairs | None = None
    cooperative_pair_consumer: NormalizedRow | None = None
    early_indexed_input: Prelude | None = None
    parallel_row_sum_anchors: dict[str, RowSumAnchor] = dataclasses.field(
        default_factory=dict
    )
    # Row sweeps proven against an exact number of complete physical warps.
    warp_row_wave_counts: set[int] = dataclasses.field(default_factory=set)
    # The static ``block=`` the launcher call was emitted with
    # (``CuteBackend.launcher_keyword_args``, which runs ahead of the
    # kernel definition's codegen); None before that call, and for a
    # launch with an argument-sized axis.  ``_implicit_pdl_release``
    # estimates the resident CTAs per SM from it.
    launch_block: tuple[int, int, int] | None = None
    # The ptxas options that launcher call was emitted with, and whether
    # ``pipeline_inner_loads`` then issued a looped sweep's other row packets
    # ahead: ``cute_pipeline_row_packets``' register cap joins the options
    # only then (``launch_attributes.cap_pipelined_row_packets``).
    launch_ptxas_options: tuple[str, ...] = ()
    pipelined_row_packets: bool = False
    owned_root_block_dims: tuple[int, int, int] | None = None
    # A folded fragment producer shares the ordinary persistent launch.
    gathered_phase_threads: int | None = None
    gathered_phase_smem_bytes: int = 0
    # The fused body may run one CTA per (grid index, lane): the launch
    # grid is the PID strategy's grid times this factor (``tcgen05_split_k``
    # sets it to the split as well).
    launch_grid_multiplier: int = 1
    # A proved paired attention root groups adjacent items in one CTA. This
    # is distinct from split-K/fused-grid expansion and never applies to a
    # materialized multi-root phase.
    attention_item_group: int = 1
    # How that root divides its units among CTAs (``cute_mma_dag_partition``):
    # other than ``item``, the launch grid is ``min(units, SMs)`` persistent
    # CTAs rather than one CTA per unit.
    attention_partition: str = "item"
    # The proved paired attention body releases this kernel's dependents
    # from its loader's tail (where it renders ``cute_pdl_release:
    # loader_tail``), so ``passes.pdl`` places no release of its own.
    pdl_loader_tail_release: bool = False
    # The wait-mode argument ``cute_pdl_defer_wait`` gave this kernel and
    # the tensors it may write (``pdl_defer_wait.reserve``); None for a
    # kernel the knob does not shape.
    pdl_deferred_wait: DeferredWait | None = None
    # SASS-level checks the launcher runs on the compiled kernel before
    # its first launch (``helion.runtime.cute.sass_check``), declared by
    # the emitters whose instruction forms the DSL's assembler has
    # miscompiled (the mma_dag emitter's hinted ``cp.async`` packets);
    # emitted as the kernel's ``_helion_cute_sass_checks`` attribute.
    sass_checks: tuple[str, ...] = ()
    # The tests that end the blocks without work of each root loop, for the
    # finished program (``idle_blocks.insert_idle_tests``).
    idle_tests: list[IdleTest] = dataclasses.field(default_factory=list)

    def record_warp_reduction(self, threads: int, strides: Mapping[int, int]) -> None:
        """Note a plain warp reduction for the launcher: the call does not say on which
        axes its threads are (``reduction_threads.py``)."""
        if threads > 1:
            own = sorted(
                (axis, step) for axis, step in strides.items() if step < threads
            )
            self.warp_reductions.add(WarpReduction(threads, tuple(own)))


@dataclasses.dataclass
class CuteRootPlans:
    """Whole-root plan slots (``cute_state.root_plans``).

    Each slot is written by the one planner of its family
    (``CuteBackend.pre_codegen`` or a detector) and read by the family's
    ``PlannedRootEmitter`` entry; every ``PlannedRootEmitter.slot`` names a
    field of this class (checked when the registry is built).
    """

    # Scalar grid origins whose runtime value is not bounded by signed Int64.
    unbounded_uint64_axes: set[str] = dataclasses.field(default_factory=set)

    # Grouped two-phase lowering for structurally proven fixed-token,
    # split-input BF16 rank-1 recurrences.
    fixed_token_rank1_plan: CuteFixedTokenRank1Plan | None = None
    # Names-agnostic affine regions awaiting late address and ownership
    # proofs. Discovery alone never changes the ordinary lowering.
    direct_affine_candidates: tuple[DirectAffineCandidate, ...] = ()
    # Installed only after late generated-address and effect proofs succeed.
    # Its CTA shape is authoritative because the direct lowering replaces
    # the ordinary lane topology.
    direct_affine_plan: DirectAffinePlan | None = None
    topk_plan: CuteTopKPlan | None = None
    radix_selection_plan: RadixSelectionPlan | None = None
    register_region_plan: RegisterRegionPlan | None = None
    # Packed one-warp lowering for structurally proven split-input T=1
    # BF16 rank-1 recurrences.  It precedes the grouped fixed-token path.
    split_single_token_rank1_plan: CuteSplitSingleTokenRank1Plan | None = None
    # Whole-body packed lowering for a structurally proven single-token
    # BF16 rank-1 state recurrence. The plan is absent by default and is
    # additionally gated by the user-facing fast_math setting.
    single_token_rank1_plan: CuteSingleTokenRank1Plan | None = None
    # ``(needed, capacity)`` when the computed-fragment owner declined the
    # current root because its shared memory exceeds the CTA capacity; a
    # generic-lowering refusal of that root is then a config failure.
    fragment_capacity_decline: tuple[int, int] | None = None
    fragment_packed_decline: bool = False
    # The threads hold a scanned row in packets (``cute/packet_scans.py``).
    packet_scan: bool = False
    # Whole-root BT16 five-factor prepare schedule.  This is installed only
    # after the complete semantic graph and packed workspace ABI match.
    chunk_prepare_plan: CuteChunkPreparePlan | None = None
    block_scaled_plan: NativeBlockScaledPlan | None = None
    # Whole-root SM120 NVFP4-KV prefill attention (``nvfp4_attention_sm120``).
    nvfp4_attention_plan: Nvfp4AttentionPlan | None = None
    # Whole-root BF16-KV pool prefill attention (``bf16_kv_attention``).
    bf16_kv_attention_plan: Bf16KvAttentionPlan | None = None
    # Whole-root BT16 KDA recurrence/output schedule. Like the
    # prepare plan, this exists only after the complete semantic graph and
    # packed workspace ABI have matched.
    chunk_recurrence_plan: CuteChunkRecurrencePlan | None = None
    # Whole-root gated-delta-rule (gdn_fwd_h) chunk recurrence.  Installed
    # only after the semantic two-contraction graph match and the shape
    # admission limits of the SM100 tcgen05 schedule both hold.
    gdn_recurrence_plan: CuteGdnRecurrencePlan | None = None
    # Set by the register-MMA GEMM detector (``cute_matmul_family=
    # "warp_mma"``, cute_warp_mma_gemm.py): the matched plain GEMM and
    # its tile; the dedicated codegen emits the whole device body and
    # the launch runs ``32 * warps`` threads per CTA.
    warp_mma_gemm_plan: CuteWarpMmaGemmMatch | None = None
    simt_gemv_plan: CuteSimtGemvMatch | None = None
    # Set by ``plan_register_subblocks`` (``cute_register_subblocks=
    # "on"``, cute_register_subblocks.py): the flattened static
    # sub-block program of the root and its knobs; the dedicated
    # codegen renders the whole device body as one register program
    # per warp and the launch runs ``32 * warps`` threads per CTA.
    register_subblocks_plan: RegisterSubblockPlan | None = None
    # Set by ``plan_mma_dag`` (``cute_mma_dag="warp"``, cute_mma_dag.py):
    # the matched serial MMA state recurrence and its tile / warp /
    # stage selection; the dedicated codegen owns the matched root and
    # the launch runs ``32 * warps`` threads per CTA.
    mma_dag_plan: MmaDagPlan | None = None
    # The mma_dag emitters' 16-bit-typed values whose fp32 widening is
    # already at hand (name -> the exact fp32 expression: an unpacked
    # tile element, a widening side load): the pointwise lowering's
    # ``to_dtype(x, float32)`` takes it instead of a cast round trip.
    mma_dag_exact_f32: dict[str, str] = dataclasses.field(default_factory=dict)


ROOT_PLAN_SLOTS: frozenset[str] = frozenset(
    field.name for field in dataclasses.fields(CuteRootPlans)
)
