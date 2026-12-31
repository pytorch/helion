"""Special-purpose emitter: the tcgen05 persistent tile scheduler's program ids.

``Tcgen05PersistentProgramIDs`` owns the persistent CTA/cluster loop of a
tcgen05 GEMM body: the scheduler-warp role-local ``while`` loops, the
work-tile mailbox protocol between the scheduler and the consumer roles
(TMA load, MMA, epilogue, C-input), the grouped/batched/worklist rasters
and the CLC path.  ``CuteBackend.create_program_ids`` instantiates it for
persistent pid types on a tcgen05 body; the mailbox helpers at the top of
the module are the shared consumer-side wait/release blocks.
"""

from __future__ import annotations

import ast
import dataclasses
from typing import TYPE_CHECKING
from typing import ClassVar
from typing import cast

import sympy
import torch

from .... import exc
from ...ast_extension import create
from ...ast_extension import expr_from_string
from ...ast_extension import statement_from_string
from ...ast_read_writes import ast_rename
from ...compile_environment import CompileEnvironment
from ...device_function import DeviceFunction
from ...host_function import NoCurrentFunction
from ...program_id import MAX_ACTIVE_CLUSTERS_VAR
from ...program_id import ForEachProgramID
from ...program_id import PersistentProgramIDs
from ...program_id import PIDInfo
from ...program_id import _bounded_l2_group_width
from ...program_id import _clone_stmt
from ...program_id import _prune_dead_side_effect_free_generated_assignments
from ...program_id import _stmt_name_uses
from ..aux_tensor import one_store_reads
from ..cutedsl_compat import emit_pipeline_advance
from ..device_state import CuteTcgen05MatmulPlan
from ..emitters.role_item_loop import RoleItemLoop
from ..emitters.role_item_loop import StaticSchedulerHandle
from ..emitters.role_item_loop import persistent_tile_scheduler_params_stmt
from ..fallback_cluster import fallback_cluster_select
from ..grouped_panel_raster import GROUPED_MIXED_ROWS_KEY
from ..grouped_panel_raster import GROUPED_PANEL_ALTERNATE_KEY
from ..grouped_panel_raster import GROUPED_PANEL_RATIO_KEY
from ..loop_nesting import k_loop_branches
from ..loop_nesting import k_loop_in_a_loop
from ..pdl_coverage import global_names
from ..pdl_coverage import reads_need_a_wait
from ..pdl_coverage import waits_cover_global_reads
from ..split_k_exchange import render_split_k_prologue_persistent
from ..state import cute_env_state
from ..strategies import TCGEN05_BATCH_RASTER_DEFAULT
from ..strategies import TCGEN05_BATCH_RASTER_SLOWEST
from ..strategies import TCGEN05_L2_SWIZZLE_SIZE_DEFAULT
from ..strategies import TCGEN05_PERSISTENT_GRID_CAP_DEFAULT
from ..strategies import TCGEN05_PERSISTENT_GRID_CAP_RESIDENT_CLUSTERS
from ..strategies import TCGEN05_PERSISTENT_GRID_ROUNDS_DEFAULT
from ..strategies import TCGEN05_PERSISTENT_GRID_ROUNDS_EVEN
from ..strategies import batch_raster_from_config
from ..strategies import l2_swizzle_size_from_config
from ..strategies import persistent_grid_cap_from_config
from ..strategies import persistent_grid_rounds_from_config
from ..tcgen05_constants import TCGEN05_GROUPED_WORKLIST_MAILBOX_FIELD_COUNT
from ..tcgen05_constants import TCGEN05_MERGE_ROOTS_CONFIG_KEY
from ..tcgen05_constants import TCGEN05_ROW_LOOKAHEAD_SLOTS
from ..tcgen05_constants import TCGEN05_SCHED_CONSUMER_WAIT_MODE_CONFIG_KEY
from ..tcgen05_constants import TCGEN05_SCHED_CONSUMER_WAIT_MODE_NORMAL
from ..tcgen05_constants import TCGEN05_SCHED_CONSUMER_WAIT_MODE_WARP_LEADER
from ..tcgen05_constants import TCGEN05_SCHED_STAGE_COUNT_CONFIG_KEY
from ..tcgen05_constants import TCGEN05_TWO_CTA_MAX_K_TILES
from ..tcgen05_constants import TCGEN05_TWO_CTA_SIXTEEN_BIT_MAX_K_TILES
from ..tcgen05_constants import Tcgen05GroupedRuntimeTileField
from ..tcgen05_constants import tcgen05_cluster_split_k
from ..tcgen05_constants import tcgen05_cluster_split_k_one_cta
from ..tcgen05_prologue import inline_floordiv_nonneg_expr
from ..tcgen05_prologue import inline_mod_nonneg_expr
from .aux_producer import plan_aux_producer_body
from .knobs import CLUSTER_M_KEY
from .knobs import CLUSTER_N_KEY
from .knobs import clamp_cluster_extent
from .knobs import clamp_cluster_m_extent
from .knobs import parsed_int_knob
from .operand_prologue import prologue_register_budget
from .scheduler_family import SchedulerFamily
from .scheduler_family import select_scheduler_family

if TYPE_CHECKING:
    from collections.abc import Callable
    from collections.abc import Sequence

    from ...inductor_lowering import CodegenState
    from ...program_id import PidDivisionExprs
    from ..cute_mma import _Tcgen05SchedPipelinePlan
    from ..device_state import Tcgen05EpiAuxLookahead
    from ..device_state import Tcgen05EpiRowPrefetch


def _literal_mailbox_access_fields(
    node: ast.AST, mailbox_name: str
) -> tuple[set[int], set[int]]:
    """Return generated literal mailbox fields read and written below ``node``.

    Reject unexpected indexing so producer publication cannot omit a field.
    """
    accesses = [
        access
        for access in ast.walk(node)
        if isinstance(access, ast.Subscript)
        and isinstance(access.value, ast.Name)
        and access.value.id == mailbox_name
    ]
    direct_mailbox_names = {id(access.value) for access in accesses}
    snapshot_reads: set[int] = set()
    for call in ast.walk(node):
        if not (
            isinstance(call, ast.Call)
            and isinstance(call.func, ast.Name)
            and call.func.id == "_cute_inline_asm_elementwise"
        ):
            continue
        # Selected-grouped mailboxes are unstaged. Recognize only our exact
        # non-speculatable literal-field load, not arbitrary pointer escapes,
        # inline assembly, or dynamic offsets. This preserves the publication
        # omission proof when the consumer uses a leader-owned snapshot.
        for pointer in ast.walk(call):
            if not (
                isinstance(pointer, ast.BinOp)
                and isinstance(pointer.op, ast.Add)
                and isinstance(pointer.left, ast.Attribute)
                and pointer.left.attr == "iterator"
                and isinstance(pointer.left.value, ast.Name)
                and pointer.left.value.id == mailbox_name
                and isinstance(pointer.right, ast.Call)
                and len(pointer.right.args) == 1
                and isinstance(pointer.right.args[0], ast.Constant)
                and type(pointer.right.args[0].value) is int
            ):
                continue
            field = cast("int", pointer.right.args[0].value)
            expected = _sched_mailbox_load_expr(mailbox_name, field)
            if ast.dump(call) == ast.dump(expected):
                snapshot_reads.add(field)
                direct_mailbox_names.add(id(pointer.left.value))
    assert all(
        id(name) in direct_mailbox_names
        for name in ast.walk(node)
        if isinstance(name, ast.Name)
        and name.id == mailbox_name
        and isinstance(name.ctx, ast.Load)
    ), "generated mailbox use must be a direct literal field access"

    reads: set[int] = snapshot_reads
    writes: set[int] = set()
    for access in accesses:
        field_expr = access.slice
        if isinstance(field_expr, ast.Tuple):
            assert field_expr.elts
            field_expr = field_expr.elts[0]
        assert (
            isinstance(field_expr, ast.Call)
            and isinstance(field_expr.func, ast.Attribute)
            and isinstance(field_expr.func.value, ast.Name)
            and field_expr.func.value.id == "cutlass"
            and field_expr.func.attr == "Int32"
            and len(field_expr.args) == 1
            and not field_expr.keywords
            and isinstance(field_expr.args[0], ast.Constant)
            and type(field_expr.args[0].value) is int
        ), "generated mailbox accesses require a literal Int32 field"
        field = cast("int", field_expr.args[0].value)
        if isinstance(access.ctx, ast.Store):
            writes.add(field)
        else:
            assert isinstance(access.ctx, ast.Load)
            reads.add(field)
    return reads, writes


_TCGEN05_WORK_TILE_MAILBOX_VALID = 3


_SCHED_MAILBOX_LOAD_ASM = (
    "{ .reg .pred leader; mov.u32 $0, 0; "
    "setp.eq.u32 leader, $2, 0; @leader ld.volatile.shared.u32 $0, [$1]; }"
)


def _sched_mailbox_load_expr(
    mailbox: str, field: int, stage: str | None = None
) -> ast.AST:
    tensor = mailbox if stage is None else f"{mailbox}[None, {stage}]"
    return expr_from_string(
        f"_cute_inline_asm_elementwise((("
        f"{tensor}.iterator + cutlass.Int32({field})).toint(), "
        "cute.arch.lane_idx()), asm={assembly}, "
        "constraints={constraints}, dtype=cutlass.Int32, is_pure=False)",
        assembly=create(ast.Constant, value=_SCHED_MAILBOX_LOAD_ASM),
        # Zero initialization precedes both inputs' uses: the output must not
        # overlap either the address or lane input register.
        constraints=create(ast.Constant, value="=&r,r,r,~{memory}"),
    )


@dataclasses.dataclass(frozen=True)
class _SchedMailboxSnapshot:
    """Warp-uniform registers loaded only by the lane that acquired the stage,
    or (``vector``) the whole mailbox stage every lane loads at once."""

    valid: str
    fields: dict[int, str]
    vector: bool = False

    @classmethod
    def create(
        cls,
        device_function: DeviceFunction,
        prefix: str,
        fields: tuple[int, ...],
        *,
        remote_release: bool = False,
    ) -> _SchedMailboxSnapshot | None:
        if (
            device_function.config.get(
                TCGEN05_SCHED_CONSUMER_WAIT_MODE_CONFIG_KEY,
                TCGEN05_SCHED_CONSUMER_WAIT_MODE_NORMAL,
            )
            != TCGEN05_SCHED_CONSUMER_WAIT_MODE_WARP_LEADER
        ):
            if not remote_release:
                # Do not even allocate names in normal mode: its generated
                # code and producer/publication protocol must remain
                # unchanged.
                return None
            # The consumers release the stage to the leader CTA's empty
            # barrier, whose scheduler warp then writes the next work tile
            # into this CTA's mailbox (``st.async``). The CTA-scoped release
            # does not wait for a lane's mailbox load, which the generated
            # code issues right before it:
            #
            #     virtual_pid = (tcgen05_work_tile_smem[cutlass.Int32(0)] >> cutlass.Int32(1)) + ...
            #     tcgen05_sched_pipeline.consumer_release(tcgen05_sched_pipeline_consumer_state)
            #     # SASS: LDS.64 R2, [mailbox]; SYNCS.ARRIVE.TRANS64.RED.A1T0 RZ, [leader barrier]
            #
            # so the next tile's coordinates can land in the mailbox before
            # the load reads it, and that warp stores its rows of the tile
            # at the next tile's coordinates. Loading the whole stage at once
            # ahead of the valid test makes the loop's branch wait for the
            # load, before any release:
            #
            #     tcgen05_role_local_2_mailbox = tcgen05_work_tile_smem.load()
            #     tcgen05_role_local_2_valid = tcgen05_role_local_2_mailbox[3] != cutlass.Int32(0)
            #     while tcgen05_role_local_2_valid:
            #         virtual_pid = (tcgen05_role_local_2_mailbox[0] >> cutlass.Int32(1)) + ...
            #
            # bf16 131072x144x288 on the CLC 256x256 pair (GB300, NaN-filled
            # outputs on fresh inputs): 7 of 300 calls left an epilogue
            # warp's rows of the peer CTA unwritten, 0 with the vector load.
            # A cluster-scoped release (or a ``fence.acq_rel.cluster``
            # before it) also closes the race, but drains each role's
            # outstanding memory operations every tile: the stored CLC
            # configs of bf16 16384x4096x1024 and 8192x128112x1024 ran 5%
            # slower (in one process, of cuBLAS: 1.005 -> 0.956, 1.018 ->
            # 0.966).
            name = device_function.new_var(f"{prefix}_mailbox")
            return cls(
                name, {field: f"{name}[{field}]" for field in fields}, vector=True
            )
        return cls(
            device_function.new_var(f"{prefix}_mailbox_valid"),
            {
                field: device_function.new_var(f"{prefix}_mailbox_{field}")
                for field in fields
            },
        )

    def read_block(
        self, mailbox: str, valid_var: str, valid_field: int, stage: str | None
    ) -> list[ast.stmt]:
        if self.vector:
            tensor = mailbox if stage is None else f"{mailbox}[None, {stage}]"
            return [
                statement_from_string(f"{self.valid} = {tensor}.load()"),
                statement_from_string(
                    f"{valid_var} = {self.valid}[{valid_field}] != cutlass.Int32(0)"
                ),
            ]

        def read(field: int, name: str) -> list[ast.stmt]:
            return [
                statement_from_string(
                    f"{name} = {{load}}",
                    load=_sched_mailbox_load_expr(mailbox, field, stage),
                ),
                statement_from_string(f"{name} = cute.arch.shuffle_sync({name}, 0)"),
            ]

        # Selected-grouped sentinels initialize only valid, including on an
        # empty work stream. Never read their uninitialized payload fields.
        result = read(valid_field, self.valid)
        result.append(
            statement_from_string(f"{valid_var} = {self.valid} != cutlass.Int32(0)")
        )
        if self.fields:
            result.extend(
                statement_from_string(f"{name} = cutlass.Int32(0)")
                for name in self.fields.values()
            )
            result.append(
                create(
                    ast.If,
                    test=expr_from_string(valid_var),
                    body=[
                        stmt
                        for field, name in self.fields.items()
                        for stmt in read(field, name)
                    ],
                    orelse=[],
                )
            )
        return result


def _build_sched_pipeline_consumer_wait_block(
    *,
    sched_pipeline: str,
    sched_consumer_state: str,
    work_tile_smem: str,
    valid_var: str,
    valid_slot_index: int = _TCGEN05_WORK_TILE_MAILBOX_VALID,
    work_tile_stage_index: str | None = None,
    snapshot: _SchedMailboxSnapshot | None = None,
    fence_async_shared: bool = True,
) -> list[ast.stmt]:
    """Emit the consumer-side wait block for the ``ROLE_LOCAL_WITH_SCHEDULER``
    sched_pipeline: ``consumer_wait`` → optional ``fence_view_async_shared``
    → ``sync_warp`` → read the work-tile valid flag.

    Shared between ``_build_role_local_while_with_scheduler`` (the
    TMA-load / MMA-exec / epi consumer roles) and
    ``_build_c_input_warp_role_local_while`` (the C-input warp role
    introduced in ``cute_plan.md`` §7.5.3.2's producer-body split).
    Each call site supplies a fresh ``valid_var`` so the per-role
    valid flag has its own SMEM name; the other three arguments
    are pipeline-level and identical across roles.

    ``mbarrier.wait`` PTX stalls the issuing thread until the phase
    flips, so all 32 threads in the warp can call ``consumer_wait``
    safely (no lane-0 gate needed). When ``fence_async_shared=True`` (the
    default for non-mailbox CLC families), the async-shared fence serializes
    async-proxy writes against the consumer's generic view of SMEM; when
    ``fence_async_shared=False`` (``GROUPED_MAILBOX`` CLC, whose scheduler
    warp decodes ``clc_response`` behind its own async-shared fence and
    publishes ``work_tile_smem`` via generic stores), consumers rely on the
    pipeline's mbarrier handoff alone. ``sync_warp`` keeps the warp lanes
    consistent before they read the valid flag from SMEM.

    Each call returns *fresh* AST nodes — caller-supplied factory
    pattern (insertion-point-specific copies of the same shape)
    so downstream AST passes are not corrupted by sharing nodes
    across multiple parents.

    Diagnostic ``tcgen05_sched_consumer_wait_mode="warp_leader"``
    instead gates ``consumer_wait`` to lane 0 and reconverges the warp
    before the async-shared fence. Only that acquiring lane may read the
    mailbox; a valid-first register snapshot broadcasts those values to the
    warp. Explicit predication, volatility and a memory clobber prevent LLVM
    from speculating shared loads into non-acquiring lanes or past release.
    """
    try:
        wait_mode = DeviceFunction.current().config.get(
            TCGEN05_SCHED_CONSUMER_WAIT_MODE_CONFIG_KEY,
            TCGEN05_SCHED_CONSUMER_WAIT_MODE_NORMAL,
        )
    except NoCurrentFunction:
        wait_mode = TCGEN05_SCHED_CONSUMER_WAIT_MODE_NORMAL
    valid_slot = (
        f"{work_tile_smem}[cutlass.Int32({valid_slot_index})]"
        if work_tile_stage_index is None
        else (
            f"{work_tile_smem}[cutlass.Int32({valid_slot_index}), "
            f"{work_tile_stage_index}]"
        )
    )
    async_fence = (
        [statement_from_string("cute.arch.fence_view_async_shared()")]
        if fence_async_shared
        else []
    )
    if wait_mode == TCGEN05_SCHED_CONSUMER_WAIT_MODE_WARP_LEADER:
        assert snapshot is not None
        return [
            create(
                ast.If,
                test=expr_from_string("cute.arch.lane_idx() == cutlass.Int32(0)"),
                body=[
                    statement_from_string(
                        f"{sched_pipeline}.consumer_wait({sched_consumer_state})"
                    ),
                ],
                orelse=[],
            ),
            statement_from_string("cute.arch.sync_warp()"),
            *async_fence,
            *(
                [statement_from_string("cute.arch.sync_warp()")]
                if fence_async_shared
                else []
            ),
            *snapshot.read_block(
                work_tile_smem, valid_var, valid_slot_index, work_tile_stage_index
            ),
        ]
    if snapshot is not None and snapshot.vector:
        return [
            statement_from_string(
                f"{sched_pipeline}.consumer_wait({sched_consumer_state})"
            ),
            *async_fence,
            statement_from_string("cute.arch.sync_warp()"),
            *snapshot.read_block(
                work_tile_smem, valid_var, valid_slot_index, work_tile_stage_index
            ),
        ]
    return [
        statement_from_string(
            f"{sched_pipeline}.consumer_wait({sched_consumer_state})"
        ),
        *async_fence,
        statement_from_string("cute.arch.sync_warp()"),
        statement_from_string(f"{valid_var} = {valid_slot} != cutlass.Int32(0)"),
    ]


def _build_sched_pipeline_consumer_release_block(
    *,
    sched_pipeline: str,
    sched_consumer_state: str,
) -> list[ast.stmt]:
    """Emit the consumer-side release block for the
    ``ROLE_LOCAL_WITH_SCHEDULER`` sched_pipeline: whole-warp
    ``consumer_release`` → ``advance_state`` → ``sync_warp``.

    Companion to ``_build_sched_pipeline_consumer_wait_block``.
    Every lane reads scheduler metadata, so every lane must release the
    stage after its own reads. A lane-0 arrival alone does not order the
    other lanes' shared-memory reads before the producer reuses the stage.
    The matching setup counts 32 arrivals per consumer warp, including
    cluster-routed releases. The ``sync_warp`` after the advance keeps
    the register-resident consumer state consistent; it is not the
    shared-memory lifetime handshake.
    """
    return [
        statement_from_string(
            f"{sched_pipeline}.consumer_release({sched_consumer_state})"
        ),
        statement_from_string(emit_pipeline_advance(sched_consumer_state)),
        statement_from_string("cute.arch.sync_warp()"),
    ]


@dataclasses.dataclass(frozen=True)
class SchedConsumerHandshake:
    """A consumer role's side of the scheduler mailbox pipeline.

    ``wait`` and ``release`` return fresh nodes per call (the role emits the
    wait ahead of its loop and again at the bottom of every item, the
    release after the item's reads and again for the sentinel), built by the
    module's ``_build_sched_pipeline_consumer_wait_block`` /
    ``_build_sched_pipeline_consumer_release_block`` looked up at call time
    (tests patch the wait builder on the module).
    """

    sched_pipeline: str
    sched_consumer_state: str
    work_tile_smem: str
    valid_var: str
    valid_slot_index: int = _TCGEN05_WORK_TILE_MAILBOX_VALID
    work_tile_stage_index: str | None = None
    snapshot: _SchedMailboxSnapshot | None = None
    fence_async_shared: bool = True

    def wait(self) -> list[ast.stmt]:
        if not self.fence_async_shared:
            return _build_sched_pipeline_consumer_wait_block(
                sched_pipeline=self.sched_pipeline,
                sched_consumer_state=self.sched_consumer_state,
                work_tile_smem=self.work_tile_smem,
                valid_var=self.valid_var,
                valid_slot_index=self.valid_slot_index,
                work_tile_stage_index=self.work_tile_stage_index,
                snapshot=self.snapshot,
                fence_async_shared=False,
            )
        return _build_sched_pipeline_consumer_wait_block(
            sched_pipeline=self.sched_pipeline,
            sched_consumer_state=self.sched_consumer_state,
            work_tile_smem=self.work_tile_smem,
            valid_var=self.valid_var,
            valid_slot_index=self.valid_slot_index,
            work_tile_stage_index=self.work_tile_stage_index,
            snapshot=self.snapshot,
        )

    def release(self) -> list[ast.stmt]:
        return _build_sched_pipeline_consumer_release_block(
            sched_pipeline=self.sched_pipeline,
            sched_consumer_state=self.sched_consumer_state,
        )


_LEADER_PREDICATE = "cute.arch.lane_idx() == cutlass.Int32(0)"


@dataclasses.dataclass(frozen=True)
class SchedProducerPublish:
    """The scheduler warp's publication of one mailbox stage.

    ``PipelineAsync`` producer ops are per-thread and the stage is armed with
    ``producer_arrive_count = 1``, so the acquire, the SMEM writes and the
    commit run on lane 0 only (``leader_stmts``); every lane then advances
    its copy of the producer state and the warp reconverges so the leader's
    writes are ordered ahead of the lanes' next iteration (``publish``).
    """

    sched_pipeline: str
    sched_producer_state: str

    def leader_stmts(self, body: list[ast.stmt]) -> list[ast.stmt]:
        return [
            statement_from_string(
                f"{self.sched_pipeline}.producer_acquire({self.sched_producer_state})"
            ),
            *body,
            statement_from_string(
                f"{self.sched_pipeline}.producer_commit({self.sched_producer_state})"
            ),
        ]

    def publish(self, leader_stmts: list[ast.stmt]) -> list[ast.stmt]:
        return [
            create(
                ast.If,
                test=expr_from_string(_LEADER_PREDICATE),
                body=leader_stmts,
                orelse=[],
            ),
            statement_from_string(emit_pipeline_advance(self.sched_producer_state)),
            statement_from_string("cute.arch.sync_warp()"),
        ]


@dataclasses.dataclass(frozen=True)
class _RoleTileCounter:
    """The epilogue role's tile counter (``cute_state.epi_role_tile_counter_var``),
    bumped once per tile when the epilogue asks for it."""

    var: str | None
    increment_per_tile: bool

    def increment_stmts(self) -> list[ast.stmt]:
        if self.var is None or not self.increment_per_tile:
            return []
        return [statement_from_string(f"{self.var} = {self.var} + cutlass.Int32(1)")]


def _k_loop_is_nested(fn: DeviceFunction, k_loop: torch.fx.Graph) -> bool:
    """Whether this config's code has the K loop with body ``k_loop`` inside
    a loop of the tile loop (``k_loop_in_a_loop``, which also declines a host
    worklist) or under a branch of it that the device decides, instead of in
    the tile loop's own body. A branch whose test is a constant for this
    config has its live side emitted where the ``_if`` stands
    (``DeviceFunction.constexpr_taken_graph_id``) and decides nothing. A
    dense product written without a K loop is planned with the K loop that
    the full-slice rewrite writes where it stands, a statement of the tile
    loop."""
    graphs = fn.graph_infos()
    return k_loop_in_a_loop(graphs, k_loop) or any(
        fn.constexpr_taken_graph_id(call) is None
        for call in k_loop_branches(graphs, k_loop)
    )


_TCGEN05_GROUPED_SELECTED_MAILBOX_CTA_M = 0


_TCGEN05_GROUPED_SELECTED_MAILBOX_CTA_N = 1


_TCGEN05_GROUPED_SELECTED_MAILBOX_VALID = 2


_TCGEN05_GROUPED_SELECTED_MAILBOX_METADATA_IDX = 3


_TCGEN05_GROUPED_SELECTED_MAILBOX_GROUP_IDX = 4


_TCGEN05_GROUPED_SELECTED_MAILBOX_PROBLEM_M = 5


_TCGEN05_GROUPED_SELECTED_MAILBOX_PROBLEM_N = 6


_TCGEN05_GROUPED_SELECTED_MAILBOX_PROBLEM_K = 7


_TCGEN05_GROUPED_SELECTED_MAILBOX_GLOBAL_M_START = 8


class Tcgen05PersistentProgramIDs(PersistentProgramIDs):
    """tcgen05 persistent scheduler for blocked and interleaved PID orders."""

    def pid_division_exprs(self, state: CodegenState) -> PidDivisionExprs | None:
        """The shift / mask forms of ``tcgen05_prologue``: the TMA-load warp's
        prologue is the critical path.  Only a real device function has the
        environment and PID facts they need (tests render the generic form
        through fakes)."""
        if not isinstance(state.device_function, DeviceFunction):
            return None
        return inline_floordiv_nonneg_expr, inline_mod_nonneg_expr

    def grouped_count_dtype(self, group_size: int) -> str | None:
        """The scheduler counts tiles in Int32. In a tensor of more than 2**31
        elements the offset of a tile wraps there, as for row 65280 of 50257 columns:

            tile_offset_0 = pid_0 * _BLOCK_SIZE_0
            tcgen05_gC = cute.local_tile(out, (256, 256), (tile_offset_0 // 256, ..))

        so the tiles have the type of the kernel's indices, as those of a flat grid.
        """
        env = CompileEnvironment.current()
        if env.index_dtype == torch.int64:
            return env.index_type()
        return super().grouped_count_dtype(group_size)

    # One-shot TMA-load role setup split out of the body
    # (``_split_tcgen05_invariant_setup``): the role's prelude.  (A class
    # default: the splitter's unit tests build the object without
    # ``__init__``.)
    _tcgen05_tma_role_prelude_stmts: Sequence[ast.stmt] = ()

    def __init__(self, *, is_blocked: bool) -> None:
        super().__init__(is_blocked=is_blocked)

    def static_grid_size(self) -> int | None:
        # ``codegen_grid`` launches ``min(work clusters, persistent cluster
        # capacity)`` clusters, a host-side quantity.
        return None

    def _tcgen05_plan(self) -> CuteTcgen05MatmulPlan | None:
        try:
            return DeviceFunction.current().cute_state.tcgen05.matmul_plan
        except NoCurrentFunction:
            # Unit tests exercise builder helpers without entering a
            # DeviceFunction; in that context the tcgen05 plan-dependent
            # branches should behave like the legacy 1-CTA path.
            return None

    def _tcgen05_sched_releases_to_leader(self) -> bool:
        """Whether every consumer of the scheduler mailbox releases its stage
        to the leader CTA's empty barrier: CLC on a cluster of two or more
        CTAs (``cute_mma``'s ``consumer_mask_to_leader``)."""
        plan = self._tcgen05_plan()
        return (
            plan is not None
            and plan.is_clc_persistent
            and not (plan.grouped is not None and plan.grouped.mailbox_clc)
            and self._tcgen05_cluster_m() * self._tcgen05_cluster_n() > 1
        )

    def _tcgen05_cluster_m(self) -> int:
        if (plan := self._tcgen05_plan()) is not None:
            return plan.cluster_m
        config = DeviceFunction.current().config
        return clamp_cluster_m_extent(parsed_int_knob(config, CLUSTER_M_KEY, 1))

    def _tcgen05_cluster_n(self) -> int:
        # The tcgen05 plan owns ``cluster_n`` once the matmul plan has been
        # registered (cute_mma derives the validated value and stores it on
        # the plan). Outside the matmul codegen path the helper falls back
        # to the config knob; non-tcgen05 paths see cluster_n=1 from the
        # config default and never reach this method's result anyway.
        # A one-CTA K-split cluster (``tcgen05_cluster_split_k_one_cta``)
        # launches ``(1, S, 1)`` clusters whose N lanes are the K splits:
        # the launch, the capacity and the scheduler see its S, as they see
        # the 4-CTA K-split cluster's 2.
        if (plan := self._tcgen05_plan()) is not None:
            return (
                plan.cluster_split_k if plan.cluster_split_k_one_cta else plan.cluster_n
            )
        config = DeviceFunction.current().config
        if tcgen05_cluster_split_k_one_cta(config):
            return tcgen05_cluster_split_k(config)
        return clamp_cluster_extent(parsed_int_knob(config, CLUSTER_N_KEY, 1))

    def _tcgen05_cluster_split_k(self) -> int:
        """K splits per output tile on the cluster's N lanes
        (``tcgen05_cluster_split_k``): the plan's once registered, the
        config's before (the grouped decode runs ahead of the matmul plan,
        see ``L2GroupingProgramIDs._decode_cluster_n``), and none outside a
        device function, as ``_tcgen05_l2_swizzle_size``: the scheduler
        prelude's builders run from a hand-built layout there
        (``_tcgen05_persistent_tile_sched_params_args``), whose
        ``PersistentTileSchedulerParams((16 * 1, 16, 1), (1, 1, 1))`` reads
        no split, and the config read would raise ``NoCurrentFunction``."""
        if (plan := self._tcgen05_plan()) is not None:
            return plan.cluster_split_k
        try:
            config = DeviceFunction.current().config
        except NoCurrentFunction:
            return 1
        return tcgen05_cluster_split_k(config)

    def _tcgen05_persistent_split_k(self) -> int:
        """K splits per output tile of a persistent ``tcgen05_split_k``
        (``CuteTcgen05MatmulPlan.persistent_split_k``), each a work unit of
        the scheduler's dim 2; 1 before the plan is registered (the decisions
        made ahead of it read dims 0 and 1 only)."""
        plan = self._tcgen05_plan()
        return plan.persistent_split_k if plan is not None else 1

    def _tcgen05_persistent_split_k_stmts(self, split_coord: str) -> list[ast.stmt]:
        """The unit's split index and K range, read from its work tile's dim
        2 (``split_coord``: the static scheduler's ``work_tile.tile_idx[2]``,
        or slot 2 of the mailbox a scheduler warp fills;
        ``split_k_exchange.render_split_k_prologue_persistent``)::

            tcgen05_split_k_idx = cutlass.Int32(work_tile.tile_idx[2])
            tcgen05_split_k_tile_begin = tcgen05_split_k_idx * cutlass.Int32(85) + ...
            ...
            tcgen05_split_k_end = cutlass.min(tcgen05_split_k_tile_end * ...)
        """
        plan = self._tcgen05_plan()
        if plan is None or plan.persistent_split_k <= 1:
            return []
        assert plan.persistent_split_k_geometry is not None
        k_tiles, bk, k_size = plan.persistent_split_k_geometry
        idx, tile_begin, tile_end, k_begin, k_end = plan.persistent_split_k_names
        return [
            statement_from_string(line)
            for line in render_split_k_prologue_persistent(
                splits=plan.persistent_split_k,
                k_tiles=k_tiles,
                bk=bk,
                k_size=k_size,
                split_coord=split_coord,
                idx=idx,
                tile_begin=tile_begin,
                tile_end=tile_end,
                k_begin=k_begin,
                k_end=k_end,
            )
        ]

    def _tcgen05_fallback_cluster(self) -> bool:
        """``tcgen05_fallback_cluster``: the 4-CTA cluster launches with its
        pair as the fallback (the plan's; off before it is registered)."""
        plan = self._tcgen05_plan()
        return plan is not None and plan.fallback_cluster

    def decode_cluster_n(self) -> int:
        # A K-split cluster's N lanes take one output tile (the virtual pid
        # already collapses them, ``_tcgen05_linear_virtual_pid_expr``), so
        # the grouped decode sees whole tiles: 1 N tile per cluster box.
        width = self._tcgen05_cluster_n() // self._tcgen05_cluster_split_k()
        if width > 1 and self._tcgen05_scheduler_axes(cluster_n=width) == (1, 0):
            # With (N, M) PIDs, cluster peers are consecutive on the
            # first axis. The box decode instead pairs the second axis.
            # With 80 N tiles and 3 M tiles, group 2 moves (2, 1) to
            # (0, 3), leaving (40, 1) unwritten. Use plain grouping on
            # unpaired rows: the N count and group width are even, so
            # consecutive peers stay together even in the final group.
            # Keep the existing box order on complete grids.
            rows = self.pid_info[1].static_num_pids()
            if rows is None or rows % width:
                return 1
        return width

    def _tcgen05_l2_swizzle_size(self) -> int:
        """Return the L2 tile-scheduler swizzle size (Quack ``max_swizzle_size``).

        Returned value is the integer that will be threaded into
        ``cutlass.utils.PersistentTileSchedulerParams(swizzle_size=...)``.
        Default ``TCGEN05_L2_SWIZZLE_SIZE_DEFAULT`` (= ``1``) means no
        swizzle (preserves byte-identity vs the cycle 41 baseline).
        Larger values group consecutive cluster linear-IDs along the
        slow raster axis to promote L2 reuse on bandwidth-bound shapes.

        Mirrors ``_tcgen05_cluster_m`` / ``_tcgen05_cluster_n``: fall
        back to the legacy default when no matmul plan and no
        ``DeviceFunction`` are registered. Unit tests exercise the
        scheduler-prelude builders without a registered plan and
        expect the no-swizzle byte-identity path. Reads via the
        canonical ``l2_swizzle_size_from_config`` helper so
        codegen and the strategies layer share one decode.
        """
        if (plan := self._tcgen05_plan()) is not None:
            return plan.l2_swizzle_size
        try:
            config = DeviceFunction.current().config
        except NoCurrentFunction:
            return TCGEN05_L2_SWIZZLE_SIZE_DEFAULT
        return l2_swizzle_size_from_config(config)

    def _tcgen05_persistent_tile_sched_params_args(
        self, *, cluster_m: int, cluster_n: int
    ) -> str:
        """Format the constructor args for ``PersistentTileSchedulerParams``.

        Always passes the problem shape and cluster shape. When
        ``l2_swizzle_size > 1`` also passes the ``swizzle_size=`` kwarg
        so the CuTe scheduler folds in the L2 grouping math; when the
        size is ``1`` the kwarg is omitted to keep the no-swizzle path
        byte-identical to pre-cycle-42.

        Caller passes ``cluster_m`` / ``cluster_n`` so unit tests that
        exercise scheduler-prelude builders without a registered
        ``CuteTcgen05MatmulPlan`` (and without an active
        ``DeviceFunction``) can drive the helper from the
        ``_Tcgen05PersistentLayout`` they constructed locally.
        """
        problem = self._tcgen05_num_tiles_expr(is_device=True, cluster_n=cluster_n)
        l2_swizzle = self._tcgen05_l2_swizzle_size()
        # A 4x1 cluster (two CtaGroup.TWO pairs along M multicasting B) walks
        # N fastest (vertical raster) so consecutive clusters keep the same
        # M-cluster's wide A rows hot in L2 (GB300 5120x1000x2880: 21.15 vs
        # 21.92 us sustained vs raster_along_m=True). Keep cluster_m <= 2
        # byte-identical.
        raster_suffix = (
            ", raster_along_m=False" if cluster_m > 2 and cluster_n == 1 else ""
        )
        if l2_swizzle <= 1:
            return f"{problem}, ({cluster_m}, {cluster_n}, 1){raster_suffix}"
        return f"{problem}, ({cluster_m}, {cluster_n}, 1), swizzle_size={l2_swizzle}{raster_suffix}"

    def _tcgen05_is_two_cta(self) -> bool:
        if (plan := self._tcgen05_plan()) is not None:
            return plan.is_two_cta
        return False

    def _tcgen05_has_scheduler_warp(self) -> bool:
        plan = self._tcgen05_plan()
        return plan is not None and plan.has_scheduler_warp

    def _tcgen05_uses_grouped_static_persistent(self) -> bool:
        plan = self._tcgen05_plan()
        return bool(plan is not None and plan.grouped is not None)

    def _tcgen05_grouped_scheduler_grid_expr(self) -> str:
        plan = self._tcgen05_plan()
        assert plan is not None and plan.grouped is not None
        if plan.grouped.worker_balance is not None:
            return plan.grouped.worker_balance.grid
        return "cute.arch.grid_dim()"

    def _scheduler_family(self) -> SchedulerFamily:
        return select_scheduler_family(self._tcgen05_plan())

    def _tcgen05_sched_pipeline_plan(self) -> _Tcgen05SchedPipelinePlan | None:
        try:
            return DeviceFunction.current().cute_state.tcgen05.sched_pipeline_plan
        except NoCurrentFunction:
            return None

    def _tcgen05_sched_stage_count(self) -> int:
        plan = self._tcgen05_plan()
        if plan is None:
            return 0
        return max(plan.sched_stage_count, 0)

    def _tcgen05_uses_staged_work_tile_mailbox(self) -> bool:
        return self._tcgen05_sched_stage_count() > 1

    def _tcgen05_work_tile_slot_for_state(
        self,
        layout: Tcgen05PersistentProgramIDs._Tcgen05PersistentLayout,
        i: int,
        pipeline_state: str | None,
    ) -> str:
        if pipeline_state is None:
            return f"{layout.work_tile_smem}[cutlass.Int32({i})]"
        return f"{layout.work_tile_smem}[cutlass.Int32({i}), {pipeline_state}.index]"

    def _tcgen05_work_tile_slot(
        self, layout: Tcgen05PersistentProgramIDs._Tcgen05PersistentLayout, i: int
    ) -> str:
        if not self._tcgen05_uses_staged_work_tile_mailbox():
            return self._tcgen05_work_tile_slot_for_state(layout, i, None)
        sched_plan = self._tcgen05_sched_pipeline_plan()
        assert sched_plan is not None
        return self._tcgen05_work_tile_slot_for_state(
            layout, i, sched_plan.consumer_state
        )

    def _tcgen05_work_tile_producer_slot(
        self, layout: Tcgen05PersistentProgramIDs._Tcgen05PersistentLayout, i: int
    ) -> str:
        if not self._tcgen05_uses_staged_work_tile_mailbox():
            return self._tcgen05_work_tile_slot_for_state(layout, i, None)
        sched_plan = self._tcgen05_sched_pipeline_plan()
        assert sched_plan is not None
        return self._tcgen05_work_tile_slot_for_state(
            layout, i, sched_plan.producer_state
        )

    def _tcgen05_work_tile_producer_smem_ptr(
        self, layout: Tcgen05PersistentProgramIDs._Tcgen05PersistentLayout
    ) -> str:
        if not self._tcgen05_uses_staged_work_tile_mailbox():
            return layout.work_tile_smem_ptr
        sched_plan = self._tcgen05_sched_pipeline_plan()
        assert sched_plan is not None
        return (
            f"{layout.work_tile_smem}[None, {sched_plan.producer_state}.index].iterator"
        )

    def _tcgen05_work_tile_mailbox_field_count(self) -> int:
        if self._scheduler_family() is SchedulerFamily.GROUPED_MAILBOX:
            return TCGEN05_GROUPED_WORKLIST_MAILBOX_FIELD_COUNT
        return 4

    def _tcgen05_has_validated_role_local_two_cta_runtime(self) -> bool:
        plan = self._tcgen05_plan()
        return bool(
            plan is not None
            and plan.is_two_cta
            and plan.uses_role_local_persistent_body
            and plan.k_tile_count <= plan.max_two_cta_k_tiles
        )

    def _tcgen05_output_tile_dims_expr(self, *, is_device: bool) -> list[str]:
        plan = self._tcgen05_plan()
        if plan is not None and plan.row_union is not None:
            union = plan.row_union
            if union.schedule is not None:
                rows = (
                    (union.m + plan.bn - 1) // plan.bn
                    if union.linear_record_clc
                    else union.m // plan.bn
                )
                return [str(union.n // plan.bm), str(rows), "1"]
            return [str(union.m // plan.bm), str(union.n // plan.bn), "1"]
        assert len(self.pid_info) <= 4, (
            "tcgen05 persistent scheduler supports at most 4 PID dimensions"
        )
        dims = [pid.num_pids_expr(is_device=is_device) for pid in self.pid_info]
        if len(dims) == 4:
            dims = [f"({dims[0]}) * ({dims[1]})", dims[2], dims[3]]
        while len(dims) < 3:
            dims.append("1")
        return dims

    def _tcgen05_batched_grid(self) -> bool:
        """Batched (leading passthrough) tcgen05 grid: PID axes (batch..., m, n)."""
        if len(self.pid_info) not in (3, 4):
            return False
        plan = self._tcgen05_plan()
        return plan is None or plan.row_union is None

    def _tcgen05_batched_cluster_n2(self, *, cluster_n: int | None = None) -> bool:
        """Batched grid whose clusters pair N tiles (``cluster_n > 1``) on dim 1."""
        if cluster_n is None:
            cluster_n = self._tcgen05_cluster_n()
        return cluster_n > 1 and self._tcgen05_batched_grid()

    def _tcgen05_batch_raster(self) -> str:
        """``tcgen05_batch_raster``; the default outside a device function."""
        try:
            config = DeviceFunction.current().config
        except NoCurrentFunction:
            return TCGEN05_BATCH_RASTER_DEFAULT
        return batch_raster_from_config(config)

    def _tcgen05_persistent_grid_cap(self) -> str:
        """``tcgen05_persistent_grid_cap``; the default outside a device function."""
        try:
            config = DeviceFunction.current().config
        except NoCurrentFunction:
            return TCGEN05_PERSISTENT_GRID_CAP_DEFAULT
        return persistent_grid_cap_from_config(config)

    def _tcgen05_persistent_grid_rounds(self) -> str:
        """``tcgen05_persistent_grid_rounds``; the default outside a device function."""
        try:
            config = DeviceFunction.current().config
        except NoCurrentFunction:
            return TCGEN05_PERSISTENT_GRID_ROUNDS_DEFAULT
        return persistent_grid_rounds_from_config(config)

    def tcgen05_launches_even_grid(self, *, cluster_n: int | None = None) -> bool:
        """Whether a static-persistent launch of more tiles than its cap
        takes the even grid (``tcgen05_persistent_grid_rounds="even"``,
        ``TCGEN05_PERSISTENT_GRID_ROUNDS_CONFIG_KEY``) and not the cap's:
        the one answer for the launch (``_tcgen05_grid_work_clusters_expr``)
        and for what is derived from its grid (``cute_mma``'s count of the
        SMs the last wave leaves idle, which passes ``cluster_n`` as
        ``tcgen05_swizzle_pads_dim1`` takes it).

        Two launches keep the cap grid whatever the knob. One with a
        fallback cluster fills every SM with the clusters and pairs the
        device forms. One whose L2 swizzle pads the schedule walks more
        slots than tiles, the padding ones skipped, so the rounds of that
        walk say nothing of the tiles a cluster runs: 100 clusters in 104
        slots on 76 pairs run two tiles each at most, and on 50 pairs two of
        them run three.

        Three more keep it because the even grid was counted, and run, on
        one root's output tiles against a cap of pairs or 2x2 clusters only:
        a persistent K split, whose units on dim 2 are a tile's splits
        (``_tcgen05_persistent_split_k``); a 4x1 cluster
        (``tcgen05_cluster_m=4``), whose cap is the co-resident whole
        clusters; and a root of a merged launch (``tcgen05_merge_roots``),
        whose grid ``merged_roots`` rewrites over every root's tiles and
        reads as the capped one.
        """
        if (
            self._tcgen05_persistent_grid_rounds()
            != TCGEN05_PERSISTENT_GRID_ROUNDS_EVEN
        ):
            return False
        if cluster_n is None:
            cluster_n = self._tcgen05_cluster_n()
        return (
            not self._tcgen05_fallback_cluster()
            and self._tcgen05_persistent_split_k() == 1
            and self._tcgen05_cluster_m() <= 2
            # (a device function is current: the knob was read from its config)
            and DeviceFunction.current().config.get(TCGEN05_MERGE_ROOTS_CONFIG_KEY)
            is not True
            and not self.tcgen05_swizzle_pads_dim1(
                self._tcgen05_l2_swizzle_size(), cluster_n=cluster_n
            )
        )

    def _tcgen05_scheduler_axes(
        self, *, cluster_n: int | None = None
    ) -> tuple[int, ...]:
        """PID axis carried by each scheduler dim (dim 0 is walked fastest).

        The scheduler pairs its ``cluster_m`` CTAs along dim 0 and its
        ``cluster_n`` CTAs along dim 1, so dim 1 must be N whenever
        ``cluster_n=2``.  Plain grids keep their PID order.  A batched kernel's
        PID order is (batch, m, n); its ``tcgen05_batch_raster`` chooses the
        walk: ``batch_fastest`` keeps the batch on dim 0 (the CtaGroup.TWO
        pair rides the batch axis: dim 0 is ``batch * cluster_m`` so both
        CTAs of a pair see the same batch and tile) and, for ``cluster_n=2``,
        swaps the trailing dims so the A-multicast peers differ in N;
        ``batch_slowest`` walks (m, n, batch), so consecutive clusters
        exhaust one batch and share its A tile across the N peers and its B
        tile across the M clusters at the same time.
        ``_tcgen05_linear_virtual_pid_expr`` reads the coordinates back in
        PID order.  ``cluster_n`` may be passed by builders that run without
        an active device function (the persistent-loop unit tests).
        """
        n_sched = 3 if self._tcgen05_batched_grid() else len(self.pid_info)
        identity = tuple(range(n_sched))
        if not self._tcgen05_batched_grid():
            plan = self._tcgen05_plan()
            if (
                isinstance(plan, CuteTcgen05MatmulPlan)
                and len(self.pid_info) == 2
                and plan.cluster_m > 2
                and plan.swap_ab
            ):
                # Swapped 4x1 cluster: logical axis 1 is the MMA's physical M
                # (two consecutive pairs per cluster sharing physical N = axis 0
                # by B multicast). Put axis 1 on scheduler dim 0 so both pairs
                # receive the same axis-0 tile and consecutive axis-1 tiles.
                return (1, 0)
            t5 = (
                CompileEnvironment.current().config_spec.tcgen05
                if CompileEnvironment.has_current()
                else None
            )
            matmul_ids = t5.matmul_block_ids if t5 is not None else None
            if (
                t5 is not None
                and (
                    (t5.staged_epilogue and t5.matmul_fixed_block_sizes[1] is not None)
                    or (t5.dual_b_shared_rhs and not t5.swap_ab)
                )
                and matmul_ids is not None
                and len(self.pid_info) == 2
                and matmul_ids[0] == self.pid_info[1].block_id
                and matmul_ids[1] == self.pid_info[0].block_id
            ):
                # Outer grid ordered (N, M) for shared-RHS pairs and fixed-N staged epilogues
                # (e.g. ``hl.tile([h, m])``): map M onto scheduler dim 0 (CTA
                # pair) and N onto dim 1 (A multicast).
                return (1, 0)
            return identity
        if self._tcgen05_batch_raster() == TCGEN05_BATCH_RASTER_SLOWEST:
            return (1, 2, 0)
        if self._tcgen05_batched_cluster_n2(cluster_n=cluster_n):
            return (0, 2, 1)
        return identity

    def _tcgen05_scheduler_tile_dims_expr(
        self, *, is_device: bool, cluster_n: int | None = None
    ) -> list[str]:
        dims = self._tcgen05_output_tile_dims_expr(is_device=is_device)
        axes = self._tcgen05_scheduler_axes(cluster_n=cluster_n)
        if axes != tuple(range(len(axes))):
            dims[: len(axes)] = [dims[axis] for axis in axes]
        if self._tcgen05_is_two_cta():
            # CtaGroup.TWO uses two CTAs (V=2) to produce one logical tile along
            # the scheduler's dim 0 (at cluster_m=4, each 4-CTA cluster covers
            # two consecutive logical tiles along dim 0). Model that dim as CTA
            # slots, then collapse back by 2 when binding virtual_pid.
            dims[0] = f"({dims[0]}) * 2"
        if (split := self._tcgen05_cluster_split_k()) > 1:
            # A K-split cluster's two pairs take one output tile: the
            # scheduler walks ``split`` virtual N tiles per output tile, so
            # its (2, 2, 1) clusters each cover one tile, and the virtual pid
            # collapses the pair's lane back (1024x512 on 128x128 tiles):
            #
            #     PersistentTileSchedulerParams(((1024 + _BLOCK_SIZE_0 - 1)
            #         // _BLOCK_SIZE_0 * 2, ((512 + _BLOCK_SIZE_1 - 1)
            #         // _BLOCK_SIZE_1) * 2, 1), (2, 2, 1))
            dims[1] = f"({dims[1]}) * {split}"
        if (split := self._tcgen05_persistent_split_k()) > 1:
            # A persistent split: dim 2 (an unbatched kernel's L extent of
            # one) carries each output tile's K splits as units of their own
            # (1024x768 on 128x128 tiles, three splits):
            #
            #     PersistentTileSchedulerParams(((1024 + _BLOCK_SIZE_0 - 1)
            #         // _BLOCK_SIZE_0, (768 + _BLOCK_SIZE_1 - 1)
            #         // _BLOCK_SIZE_1, (1) * 3), (1, 1, 1))
            assert len(dims) == 3
            dims[2] = f"({dims[2]}) * {split}"
        # cluster_n>1 leaves the scheduler N dim equal to the logical N
        # tile count; the cluster_shape ``(cluster_m, cluster_n, 1)``
        # passed to ``PersistentTileSchedulerParams`` allocates one
        # cluster per ``cluster_n`` consecutive N tiles. Each CTA in the
        # cluster's N axis sees a distinct ``tile_idx[1]`` so the
        # virtual_pid mapping uses the raw scheduler tile_idx[1] as the
        # logical N coordinate.
        return dims

    def _tcgen05_num_tiles_expr(
        self, *, is_device: bool, cluster_n: int | None = None
    ) -> str:
        dims = self._tcgen05_scheduler_tile_dims_expr(
            is_device=is_device, cluster_n=cluster_n
        )
        return f"({', '.join(dims[:3])})"

    def _tcgen05_work_tile_padding_predicate(self, work_tile_var: str) -> str | None:
        """Admit logical clusters, not the scheduler's swizzle-padding slots.

        The raster-along-M scheduler rounds its second *cluster* extent up
        to the swizzle size, and reports those padding slots as valid work.
        Test this coordinate before flattening: a padded coordinate can alias
        a valid PID in the next outer dimension. Cluster-base comparison keeps
        every peer of a legitimate partial edge cluster on the same schedule.
        Dim 1 carries whichever PID axis ``_tcgen05_scheduler_axes`` puts
        there (N under ``cluster_n=2`` or ``batch_slowest``, M otherwise), so
        the static tile count that decides whether padding exists is read
        from that axis, the same one the guard's bound is built from.
        """
        plan = self._tcgen05_plan()
        if plan is not None and (plan.is_clc_persistent or plan.grouped is not None):
            # CLC cancellation and grouped worklists have separate work-space
            # contracts: the CLC scheduler warp skips the padding slots
            # itself (``_tcgen05_clc_padding_predicate``), so its roles never
            # see one; grouped worklists have no swizzle padding.
            return None
        return self._tcgen05_swizzle_padding_predicate(f"{work_tile_var}.tile_idx[1]")

    def _tcgen05_clc_padding_predicate(self, coord: str) -> str | None:
        """The swizzle-padding test of the ordinary CLC scheduler warp's work
        tile (``coord``: its dim-1 tile coordinate), or None where its
        scheduler has no padding slot (no swizzle, a swizzle that divides the
        cluster count, or a CLC family that decodes work tiles from a runtime
        record table instead of the swizzled scheduler).

        The CLC launch grid and every ``try_cancel`` response name clusters
        by their linear launch id, which the scheduler decodes through the
        same swizzled layout as the static scheduler, padding slots
        included. bf16 8192x50272x768 on 256x256 CTA pairs at swizzle 2: 32 x
        197 = 6304 clusters, whose layout rounds the 197 N tiles up to 198.
        Launching 6304 clusters then decodes some ids to the padding column
        (N tile 197) and never decodes the real tiles of the last ids. A
        published padding tile hangs the kernel: its TMA-load warp skips the
        loads (``tile_offset_1 < 50272`` is false), while its MMA warp waits
        for them:

            if tcgen05_tma_initial_full_tile:  # false past N
                tcgen05_ab_pipeline.producer_acquire(...)
            ...
            tcgen05_ab_pipeline.consumer_wait(...)  # MMA warp: never arrives

        (every CLC config of that shape at swizzle 2-8 hung its first call,
        which the autotuner records as a compile-deadline failure). So the
        CLC grid launches the padded cluster count
        (``_tcgen05_num_work_clusters_expr(pad_to_swizzle=True)``) and the
        scheduler warp publishes only the tiles this predicate admits,
        querying past the padding ones.
        """
        plan = self._tcgen05_plan()
        if (
            plan is None
            or not plan.is_clc_persistent
            or plan.grouped is not None
            or self._scheduler_family() is SchedulerFamily.GROUPED_RUNTIME_CLC
            or (plan.row_union is not None and plan.row_union.linear_record_clc)
        ):
            return None
        return self._tcgen05_swizzle_padding_predicate(coord)

    def _tcgen05_swizzle_padding_predicate(self, coord: str) -> str | None:
        """``coord`` (a scheduler dim-1 tile coordinate) lies inside the
        logical grid, or None where the scheduler pads no dim-1 slot."""
        swizzle = self._tcgen05_l2_swizzle_size()
        if swizzle == 1:
            return None
        cluster_n = self._tcgen05_cluster_n()
        if not self.tcgen05_swizzle_pads_dim1(swizzle, cluster_n=cluster_n):
            return None
        logical_n = self._tcgen05_scheduler_tile_dims_expr(is_device=True)[1]
        if cluster_n > 1:
            coord = (
                f"({coord} // cutlass.Int32({cluster_n})) * cutlass.Int32({cluster_n})"
            )
        return f"{coord} < ({logical_n})"

    def tcgen05_swizzle_pads_dim1(self, swizzle: int, *, cluster_n: int) -> bool:
        """Whether an L2 raster swizzle of ``swizzle`` clusters pads the
        scheduler's dim 1: ``PersistentTileSchedulerParams`` rounds that dim's
        cluster count up to a multiple of the swizzle and hands the padding
        slots out as work (``_tcgen05_swizzle_padding_predicate`` skips them),
        so a static grid of the logical clusters walks more slots than it has
        clusters.  False without a swizzle or where the count is static and a
        multiple of it.  ``cute_mma`` asks before it registers the matmul plan
        (``tcgen05_one_tile_per_cta``), so the caller passes ``cluster_n``."""
        if swizzle == 1:
            return False
        if len(self.pid_info) < 2:
            static_tiles: int | None = 1
        else:
            sched_idx = self._tcgen05_scheduler_axes(cluster_n=cluster_n)[1]
            # For 4-PID batched grids, scheduler axis 1 is always M or N
            # (never the collapsed batch axis 0), so its PID sits at sched_idx + 1.
            pid_idx = sched_idx + 1 if len(self.pid_info) == 4 else sched_idx
            pid = self.pid_info[pid_idx]
            static_tiles = None
            if isinstance(pid.numel, (int, sympy.Integer)):
                block_size = (
                    1
                    if pid.block_size_var == "1"
                    else CompileEnvironment.current()
                    .block_sizes[pid.block_id]
                    .from_config(DeviceFunction.current().config)
                )
                if isinstance(block_size, int) and block_size > 0:
                    static_tiles = (int(pid.numel) + block_size - 1) // block_size
        return (
            static_tiles is None
            or (static_tiles + cluster_n - 1) // cluster_n % swizzle != 0
        )

    def _tcgen05_guard_logical_work(
        self, work_tile_var: str, body: list[ast.stmt]
    ) -> list[ast.stmt]:
        predicate = self._tcgen05_work_tile_padding_predicate(work_tile_var)
        if predicate is None:
            return body
        return [create(ast.If, test=expr_from_string(predicate), body=body, orelse=[])]

    def _tcgen05_skip_padding_work(
        self, scheduler_var: str, work_tile_var: str
    ) -> list[ast.stmt]:
        """Seek the next logical work item before shared-mailbox publication.

        Padding is not the terminating sentinel. Always advance past it, and
        publish invalid only after the underlying scheduler is exhausted.
        """
        predicate = self._tcgen05_work_tile_padding_predicate(work_tile_var)
        if predicate is None:
            return []
        return [
            create(
                ast.While,
                test=expr_from_string(
                    f"{work_tile_var}.is_valid_tile and not ({predicate})"
                ),
                body=[
                    statement_from_string(f"{scheduler_var}.advance_to_next_work()"),
                    statement_from_string(
                        f"{work_tile_var} = {scheduler_var}.get_current_work()"
                    ),
                ],
                orelse=[],
            )
        ]

    def _tcgen05_num_work_clusters_expr(
        self, *, is_device: bool, pad_to_swizzle: bool = False
    ) -> str:
        """Return the number of scheduler work clusters.

        ``StaticPersistentTileScheduler.create`` initializes its current
        work index from ``block_idx.z`` and uses ``block_idx.x/y`` only as
        the CTA's coordinate inside a cluster. The launch grid therefore
        needs one z block per persistent work cluster, not a flat x-only
        ``(_NUM_SM,)`` grid.

        ``pad_to_swizzle`` counts the scheduler's swizzle-padding slots too
        (its dim-1 cluster extent rounded up to the swizzle size, as
        ``PersistentTileSchedulerParams`` lays it out), where they exist:
        the CLC grid launches one cluster per slot, so that every logical
        tile has a launch id (``_tcgen05_clc_padding_predicate``).
        """
        dims = self._tcgen05_scheduler_tile_dims_expr(is_device=is_device)
        cluster_m = self._tcgen05_cluster_m()
        cluster_n = self._tcgen05_cluster_n()
        if cluster_m > 1:
            dims[0] = f"(({dims[0]}) + {cluster_m} - 1) // {cluster_m}"
        if cluster_n > 1:
            # Each cluster covers ``cluster_n`` consecutive logical N tiles.
            dims[1] = f"(({dims[1]}) + {cluster_n} - 1) // {cluster_n}"
        if pad_to_swizzle and self._tcgen05_clc_padding_predicate("0") is not None:
            swizzle = self._tcgen05_l2_swizzle_size()
            dims[1] = f"(({dims[1]}) + {swizzle} - 1) // {swizzle} * {swizzle}"
        return " * ".join(f"({dim})" for dim in dims[:3])

    def _tcgen05_max_active_clusters_var(self) -> str:
        """Host constexpr: clusters of this kernel's size the device co-schedules.

        ``_NUM_SM // cluster_size`` is exact for the CtaGroup.TWO pair but
        over-counts larger clusters (a cluster lives inside one GPC and the
        GPCs hold uneven TPC counts: a B200 holds 33 four-CTA clusters, not
        37), and every surplus persistent cluster is a second hardware wave
        that re-runs the prologue.  ``helion.runtime.get_max_active_clusters``
        asks the driver once per device and cluster size.
        """
        cluster_size = self._tcgen05_cluster_m() * self._tcgen05_cluster_n()
        reserved_sms = CompileEnvironment.current().settings.persistent_reserved_sms
        reserved_arg = f", reserved_sms={reserved_sms}" if reserved_sms > 0 else ""
        return DeviceFunction.current().host_constexpr_def(
            MAX_ACTIVE_CLUSTERS_VAR,
            f"helion.runtime.get_max_active_clusters("
            f"{self.get_device_str()}, {cluster_size}{reserved_arg})",
        )

    def _tcgen05_whole_cluster_capacity_expr(self) -> str:
        """Persistent capacity in whole clusters of ``cluster_m * cluster_n`` CTAs."""
        cluster_size = self._tcgen05_cluster_m() * self._tcgen05_cluster_n()
        if cluster_size > 2:
            return self._tcgen05_max_active_clusters_var()
        return f"max(1, ({self.grid_size_expr}) // {cluster_size})"

    def _tcgen05_max_persistent_work_clusters_expr(self) -> str:
        """Return the launch-grid persistent work-cluster capacity.

        Capacity is in cluster slots; for two-CTA V-pairs (``cluster_m == 2``)
        divide by ``cluster_m`` so each pair slot consumes two SMs regardless of
        ``cluster_n``. Independent of ``cluster_n`` so cluster_n=2
        does not collapse the launch to one wave.  Batched cluster_n=2
        grids (whose 4-CTA clusters outnumber the SMs: 16 x 512x768x1024
        launches 64 clusters) are capped in whole clusters instead, so
        the persistent CTAs recycle their pipelines across tiles rather
        than leaving a second hardware wave to re-run the prologue; the
        whole-cluster cap is the device's co-resident cluster count
        (``_MAX_ACTIVE_CLUSTERS``), which for clusters larger than the
        CtaGroup.TWO pair is below ``_NUM_SM // cluster_size``.  Plain
        cluster_n=2 grids take the same whole-cluster cap when the
        ``tcgen05_persistent_grid_cap=resident_clusters`` knob asks for it
        (a 2048x4096x2048 GEMM on 256x128 pair tiles launches 64 clusters:
        two hardware waves of one-tile CTAs under the pair cap, ~2 tiles
        per persistent CTA under the resident-cluster cap).
        """
        cluster_m = self._tcgen05_cluster_m()
        cluster_n = self._tcgen05_cluster_n()
        if self._tcgen05_fallback_cluster():
            # A launch with a fallback cluster (``tcgen05_fallback_cluster``)
            # fills every SM: the GPU forms the 4-CTA clusters it co-schedules
            # and pairs on the SMs left over (GB300: 36 clusters and 4 pairs,
            # 38 slots of 152 SMs), each pair running its slot's N lane.
            return f"max(1, ({self.grid_size_expr}) // {cluster_m * cluster_n})"
        if self._tcgen05_batched_cluster_n2():
            return self._tcgen05_whole_cluster_capacity_expr()
        if cluster_m * cluster_n == 1:
            plan = self._tcgen05_plan()
            if (
                plan is not None
                and plan.row_union is not None
                and plan.row_union.resident_ctas != 1
            ):
                return f"({self.grid_size_expr}) * {plan.row_union.resident_ctas}"
            if plan is not None and plan.tmem_a_two_cta_per_sm:
                return f"({self.grid_size_expr}) * 2"
            return self.grid_size_expr
        plan = self._tcgen05_plan()
        if (
            plan is not None
            and plan.row_union is not None
            and plan.row_union.schedule is not None
        ):
            return self._tcgen05_whole_cluster_capacity_expr()
        if (
            cluster_n > 1
            and self._tcgen05_persistent_grid_cap()
            == TCGEN05_PERSISTENT_GRID_CAP_RESIDENT_CLUSTERS
        ):
            # ``tcgen05_persistent_grid_cap=resident_clusters``: a plain
            # cluster_n=2 grid with more clusters than the device co-schedules
            # keeps its CTAs persistent over several tiles instead of
            # launching a second hardware wave of one-tile CTAs (see
            # ``TCGEN05_PERSISTENT_GRID_CAP_CONFIG_KEY``).
            return self._tcgen05_whole_cluster_capacity_expr()
        if cluster_m > 2:
            # 4x1 clusters (two V-pairs stacked along M) co-schedule fewer
            # whole clusters than ``_NUM_SM // 4`` (e.g. 33 vs 37 on B200,
            # 36 vs 38 on GB300), so cap at ``_MAX_ACTIVE_CLUSTERS`` to avoid
            # spilling surplus clusters into a second hardware wave.
            return self._tcgen05_whole_cluster_capacity_expr()
        return f"max(1, ({self.grid_size_expr}) // {cluster_m})"

    def _tcgen05_grid_work_clusters_expr(self, total_clusters: str) -> str:
        """Return the scheduler z dimension for the persistent launch grid."""
        if self._tcgen05_cluster_split_k() > 1:
            # A K-split cluster runs one output tile: its pairs exchange the
            # tile's partials through each other's shared memory, which a
            # second tile would overwrite before the partner read it.  A grid
            # of more tiles than co-resident clusters runs them as later
            # hardware waves.
            return total_clusters
        if (
            self._tcgen05_cluster_n() > 1
            and self._tcgen05_persistent_grid_cap()
            == TCGEN05_PERSISTENT_GRID_CAP_RESIDENT_CLUSTERS
            and (plan := self._tcgen05_plan()) is not None
            and plan.one_shot_role_scheduler
        ):
            # The one-shot roles run one tile per CTA and no scheduler loop
            # (``tcgen05_one_shot_role_scheduler``: at most one CTA per SM),
            # so the launch covers every tile. The resident-cluster cap
            # (``_MAX_ACTIVE_CLUSTERS``) can be below that and would leave
            # tiles unwritten: fp16 512x4352 on the 256x128 2x2 cluster has 34
            # clusters (136 CTAs), against the 33 4-CTA clusters a B200
            # co-schedules; the 34th now runs as a later hardware wave. Every
            # other capacity holds at least one CTA per SM pair.
            return total_clusters
        max_persistent_clusters = self._tcgen05_max_persistent_work_clusters_expr()
        if self.tcgen05_launches_even_grid():
            # ``tcgen05_persistent_grid_rounds="even"``: the fewest clusters
            # whose walk needs no more rounds than the cap's (see
            # ``TCGEN05_PERSISTENT_GRID_ROUNDS_CONFIG_KEY``;
            # ``strategies.even_round_grid`` is this expression); with at
            # most the cap's tiles, one cluster per tile as below.
            rounds = f"-(-({total_clusters}) // ({max_persistent_clusters}))"
            return f"-(-({total_clusters}) // max(1, {rounds}))"
        return f"min(({total_clusters}), ({max_persistent_clusters}))"

    def codegen_grid(self) -> ast.AST:
        # Tcgen05 persistent kernels use CUTLASS' z-indexed scheduler instead
        # of the parent virtual-PID loop. Validated role-local CtaGroup.TWO
        # caps the launch at persistent work-cluster capacity. Validated
        # role-local CtaGroup.TWO uses per-role scheduler loops over this same
        # capped grid, so it can recycle CTA-local pipeline/TMEM state across
        # logical work tiles. Guarded legacy fallback and K-over-cap
        # CtaGroup.TWO use the same capped grid but still raise before launch.
        # Multi-root ForEach kernels are still host-guarded because this grid
        # is derived from this case's pid_info only.
        cluster_m = self._tcgen05_cluster_m()
        cluster_n = self._tcgen05_cluster_n()
        plan = self._tcgen05_plan()
        clc = plan is not None and plan.is_clc_persistent
        total_clusters = self._tcgen05_num_work_clusters_expr(
            is_device=False, pad_to_swizzle=clc
        )
        if clc:
            # G2-H (cute_plan.md): CLC mode launches the *full*
            # problem grid (one cluster slot per problem cluster),
            # not the persistent sub-grid. The hardware tile-scheduler
            # then controls which clusters actually run; CLC's
            # ``try_cancel`` lets a running cluster cancel and steal
            # work from a not-yet-started cluster. Mirrors Quack's
            # ``get_grid_shape`` for ``PersistenceMode.CLC`` and
            # cutlass-DSL's ``ClcDynamicPersistentTileScheduler.get_grid_shape``
            # which both return the full problem grid for CLC mode.
            # Capping the launch like the static path does (``min(total,
            # max_persistent)``) starves the hardware of pending
            # clusters and causes CLC to immediately return ``valid=0``
            # on the first query, terminating the persistent loop
            # after iteration 0 (verified via ``cute.printf``).
            return expr_from_string(f"({cluster_m}, {cluster_n}, {total_clusters})")
        grid_work_clusters = self._tcgen05_grid_work_clusters_expr(total_clusters)
        return expr_from_string(f"({cluster_m}, {cluster_n}, {grid_work_clusters})")

    def _tcgen05_logical_m_coord_expr(self, coord: str) -> str:
        if self._tcgen05_is_two_cta():
            return inline_floordiv_nonneg_expr(coord, "cutlass.Int32(2)", 2)
        return coord

    def _tcgen05_linear_virtual_pid_expr(
        self, work_tile_var: str, count_dtype: str | None
    ) -> str:
        slots = [f"{work_tile_var}.tile_idx[{i}]" for i in range(3)]
        plan = self._tcgen05_plan()
        if plan is not None and plan.row_union is not None:
            return self._tcgen05_linear_virtual_pid_from_coords_expr(
                slots, count_dtype=count_dtype
            )
        coords, pair_axis = self._tcgen05_mailbox_coord_terms(slots)
        return self._tcgen05_linear_virtual_pid_from_coords_expr(
            coords, pair_axis=pair_axis, count_dtype=count_dtype
        )

    def _tcgen05_mailbox_coord_terms(self, slots: list[str]) -> tuple[list[str], int]:
        """Read the scheduler-warp mailbox back as per-PID-axis coordinates.

        The mailbox mirrors ``tile_idx`` slot for slot: slot ``k`` holds the
        scheduler's dim ``k`` (slot 0 counts the CtaGroup.TWO pair's CTA
        slots, and the cluster publish adds each peer's rank to it), so the
        PID axis that ``_tcgen05_scheduler_axes`` puts on dim ``k`` reads slot
        ``k``.  Returns the coordinates in PID order together with the PID
        axis on dim 0, the ``pair_axis`` of
        ``_tcgen05_linear_virtual_pid_from_coords_expr``.
        """
        axes = self._tcgen05_scheduler_axes()
        return [slots[axes.index(i)] for i in range(len(axes))], axes[0]

    def _tcgen05_linear_virtual_pid_from_coords_expr(
        self, coords: list[str], *, count_dtype: str | None, pair_axis: int = 0
    ) -> str:
        """Linearize per-PID-axis scheduler coordinates into the virtual pid.

        ``pair_axis`` names the PID axis that sits on the scheduler's dim 0,
        whose coordinate counts CtaGroup.TWO CTA slots and is collapsed back
        to the logical tile (``_tcgen05_logical_m_coord_expr``).
        """
        if count_dtype is not None:
            # The mailbox transports each coordinate as Int32, but their
            # flattened product can exceed Int32 even on a legal cluster grid.
            coords = [f"{count_dtype}({coord})" for coord in coords]
        plan = self._tcgen05_plan()
        if plan is not None and plan.row_union is not None:
            union = plan.row_union
            if union.linear_record_clc:
                # This profile launches one complete cluster per linear record.
                # CLC returns that same z coordinate; physical rows are the
                # fast axis, independently of the source PID decomposition.
                assert union.schedule is not None
                if [pid.block_id for pid in self.pid_info] == [
                    union.group_block_id,
                    union.m_block_id,
                    union.n_block_id,
                ]:
                    return f"({coords[2]}) * cutlass.Int32({union.groups})"
                row, column = union.schedule.record_coordinates(coords[2], union.m)
                coords = [
                    f"({column}) * cutlass.Int32({plan.cluster_m})",
                    row,
                    "cutlass.Int32(0)",
                ]
            by_block = {
                union.group_block_id: "cutlass.Int32(0)",
                union.m_block_id: coords[0],
                union.n_block_id: coords[1],
            }
            if union.schedule is not None:
                by_block[union.m_block_id] = coords[1]
                by_block[union.n_block_id] = self._tcgen05_logical_m_coord_expr(
                    coords[0]
                )
            assert {pid.block_id for pid in self.pid_info} == set(by_block)
            coords = [by_block[pid.block_id] for pid in self.pid_info]
        terms: list[str] = []
        split = self._tcgen05_cluster_split_k()
        # The PID axis on the scheduler's dim 1 (N), which a K-split cluster's
        # pairs share (see ``_tcgen05_linear_virtual_pid_expr``).
        split_axis = (
            self._tcgen05_scheduler_axes()[1]
            if split > 1 and len(self.pid_info) > 1
            else None
        )
        collapsed_4d = (
            len(self.pid_info) == 4
            and self._tcgen05_batched_grid()
            and len(coords) == 3
        )
        coord_count = 3 if collapsed_4d else len(self.pid_info)
        for i, coord in enumerate(coords[:coord_count]):
            if i == pair_axis and not (plan is not None and plan.row_union is not None):
                coord = self._tcgen05_logical_m_coord_expr(coord)
            elif i == split_axis:
                coord = inline_floordiv_nonneg_expr(
                    coord, f"cutlass.Int32({split})", split
                )
            if i == 0:
                terms.append(coord)
                continue
            prefix_end = i + 1 if collapsed_4d else i
            stride = " * ".join(
                f"({pid.num_pids_expr(is_device=True, count_dtype=count_dtype)})"
                for pid in self.pid_info[:prefix_end]
            )
            terms.append(f"({coord}) * ({stride})")
        return " + ".join(terms) if terms else "cutlass.Int32(0)"

    def _tcgen05_output_full_tile_expr_for_work_tile(self, work_tile_var: str) -> str:
        """Return whether a scheduler work tile covers a full output tile.

        Used by the scheduler-backed edge path to publish interior tiles and
        fringe tiles through separate scheduler phases while keeping every
        consumer role on the same tile order within each phase. The predicate
        must match the M and N coordinates the consumers decode from the
        virtual pid (after the L2 remap) rather than the scheduler's raw tile
        coordinates; otherwise grouped PID order, or a batch axis, can send a
        fringe tile down the full-tile TMA-store path.
        """
        assert len(self.pid_info) >= 2, (
            "tcgen05 output full-tile split requires M/N PID dimensions"
        )

        def pid_numel_expr(pid: PIDInfo) -> str:
            if isinstance(pid.numel, str):
                return pid.numel
            return DeviceFunction.current().sympy_expr(pid.numel)

        l2_group = self.l2_group_size
        count_dtype = self.grouped_count_dtype(l2_group)
        integer = count_dtype or "cutlass.Int32"
        cluster_n = self.decode_cluster_n()

        def grouped_pair_coords(
            pid: str, first: PIDInfo, second: PIDInfo
        ) -> tuple[str, str]:
            """The coordinates the consumers decode on the two fastest PID
            axes from their flattened index ``pid``:
            ``L2GroupingProgramIDs.codegen``'s grouped decode (cluster-aware
            under cluster_n > 1), or the plain decomposition."""
            num_first = first.num_pids_expr(is_device=True, count_dtype=count_dtype)
            if l2_group <= 1:
                return f"({pid}) % ({num_first})", f"({pid}) // ({num_first})"

            num_second = second.num_pids_expr(is_device=True, count_dtype=count_dtype)
            requested_width = min(l2_group, 2**63 - 1)
            # The consumers group the two fastest PID axes: B/M on a
            # batched grid, M/N otherwise. Bound before multiplying by the
            # second count; an enormous group may cover one short first axis.
            bounded_width = _bounded_l2_group_width(
                requested_width,
                num_first,
                first.static_num_pids(),
                second.static_num_pids(),
            )
            group_width = f"{integer}({bounded_width or requested_width})"
            if cluster_n > 1:
                # Mirror ``L2GroupingProgramIDs.codegen``'s cluster-aware box
                # decode exactly: the predicate must classify tiles by the same
                # post-remap coordinates the consumer decodes, or grouped PID
                # order sends fringe tiles down the full-tile TMA-store path.
                lane = f"((({pid}) // ({num_first})) % {integer}({cluster_n}))"
                box_pid = (
                    f"(((({pid}) // ({num_first})) // {integer}({cluster_n}))"
                    f" * ({num_first}) + ({pid}) % ({num_first}))"
                )
                num_box = (
                    f"((({num_second}) + {integer}({cluster_n - 1}))"
                    f" // {integer}({cluster_n}))"
                )
                num_pid_in_group = f"{group_width} * ({num_box})"
                group_id = f"({box_pid}) // ({num_pid_in_group})"
                first_pid = f"({group_id}) * {integer}({requested_width})"
                group_size = (
                    f"min(({num_first}) - ({first_pid}), {integer}({requested_width}))"
                )
                first_coord = (
                    f"({first_pid}) + "
                    f"((({box_pid}) % ({num_pid_in_group})) % ({group_size}))"
                )
                second_coord = (
                    f"(((({box_pid}) % ({num_pid_in_group})) // ({group_size}))"
                    f" * {integer}({cluster_n}) + {lane})"
                )
                return first_coord, second_coord
            num_pid_in_group = f"{group_width} * ({num_second})"
            group_id = f"({pid}) // ({num_pid_in_group})"
            first_pid = f"({group_id}) * {integer}({requested_width})"
            group_size = (
                f"min(({num_first}) - ({first_pid}), {integer}({requested_width}))"
            )
            first_coord = (
                f"({first_pid}) + ((({pid}) % ({num_pid_in_group})) % ({group_size}))"
            )
            second_coord = f"(({pid}) % ({num_pid_in_group})) // ({group_size})"
            return first_coord, second_coord

        # M and N are the trailing two PID axes, the program's output axes
        # (a swapped GEMM's PID order is the MMA's (N, M); the decode below
        # works in PID order either way). The consumers' decode works
        # on PID order: ``L2GroupingProgramIDs.codegen`` groups the two
        # fastest axes, pid_0 and pid_1, and decomposes a slower one in order
        # (as the plain decomposition does). On a batched grid, PID order
        # (batch, m, n), that pair is (batch, m) and N is the slowest axis, so
        # the batch is decoded out of the virtual pid rather than read as part
        # of M: [2, 300, 512] on 256x256 CTA pairs would otherwise publish
        # batch 0's M-fringe tile (virtual pid 2) as a full tile, whose
        # unguarded auxiliary loads read past the matrix.
        m_pid = self.pid_info[-2]
        n_pid = self.pid_info[-1]
        virtual_pid = self._tcgen05_linear_virtual_pid_expr(work_tile_var, count_dtype)
        if self._tcgen05_batched_grid():
            if len(self.pid_info) == 4:
                b0_pid, b1_pid = self.pid_info[0], self.pid_info[1]
                batch_tiles = (
                    f"({b0_pid.num_pids_expr(is_device=True, count_dtype=count_dtype)})"
                    f" * ({b1_pid.num_pids_expr(is_device=True, count_dtype=count_dtype)})"
                )
                batch_m_tiles = (
                    f"({batch_tiles})"
                    f" * ({m_pid.num_pids_expr(is_device=True, count_dtype=count_dtype)})"
                )
                m_coord = f"(({virtual_pid}) % ({batch_m_tiles})) // ({batch_tiles})"
                n_coord = f"({virtual_pid}) // ({batch_m_tiles})"
            else:
                batch_pid = self.pid_info[0]
                batch_m_tiles = (
                    f"({batch_pid.num_pids_expr(is_device=True, count_dtype=count_dtype)})"
                    f" * ({m_pid.num_pids_expr(is_device=True, count_dtype=count_dtype)})"
                )
                _, m_coord = grouped_pair_coords(
                    f"({virtual_pid}) % ({batch_m_tiles})", batch_pid, m_pid
                )
                n_coord = f"({virtual_pid}) // ({batch_m_tiles})"
        else:
            m_coord, n_coord = grouped_pair_coords(virtual_pid, m_pid, n_pid)

        m_full = f"(({pid_numel_expr(m_pid)}) // ({m_pid.block_size_var}))"
        n_full = f"(({pid_numel_expr(n_pid)}) // ({n_pid.block_size_var}))"
        if cluster_n > 1:
            # The peers multicast A, so both must publish the same M tile
            # in the same phase. At N=1000, BN=256, columns 2 and 3 would
            # split at n < 3. Send both through the guarded fringe pass
            # with n < (3 // 2 * 2) as the interior test.
            if self._tcgen05_scheduler_axes()[1] == 0:
                m_full = f"({m_full} // {cluster_n} * {cluster_n})"
            else:
                n_full = f"({n_full} // {cluster_n} * {cluster_n})"
        return f"({m_coord}) < {m_full} and ({n_coord}) < {n_full}"

    def _require_tcgen05_plan(self) -> CuteTcgen05MatmulPlan:
        # ``Tcgen05PersistentProgramIDs`` is only instantiated when the kernel
        # selects tcgen05 MMA (see ``tile_strategy.select_pid_strategy``), and
        # ``cute_mma.py`` registers the matmul plan in that path before the
        # persistent kernel setup runs -- unless the MMA pipeline declined the
        # root thread layout (an explicit ``num_threads`` the role launch
        # cannot honour) and the matmul took the generic SIMT lowering, which
        # has no role warps for this scheduler to address.
        plan = self._tcgen05_plan()
        if plan is None:
            raise exc.BackendUnsupported(
                "cute",
                "the persistent tcgen05 pid_type requires the tcgen05 matmul "
                "plan, but the kernel's root thread layout took the generic "
                "SIMT lowering (an explicit num_threads the tcgen05 role "
                "launch cannot honour); use pid_type='flat' or 'xyz', or drop "
                "the explicit M-axis thread count",
            )
        return plan

    def _tcgen05_scheduler_owner_warp_expr(self) -> str:
        plan = self._require_tcgen05_plan()
        return (
            "cute.arch.make_warp_uniform(cute.arch.warp_idx()) "
            f"== cutlass.Int32({plan.persistent_scheduler_owner_warp_id})"
        )

    def _tcgen05_exec_warp_expr(self) -> str:
        plan = self._require_tcgen05_plan()
        return (
            "cute.arch.make_warp_uniform(cute.arch.warp_idx()) "
            f"== cutlass.Int32({plan.exec_warp_id})"
        )

    def _tcgen05_scheduler_store_leader_expr(self) -> str:
        return (
            f"({self._tcgen05_scheduler_owner_warp_expr()}) "
            "and cute.arch.lane_idx() == cutlass.Int32(0)"
        )

    def _tcgen05_cluster_scheduler_leader_expr(self) -> str:
        if self._tcgen05_cluster_m() <= 1:
            return self._tcgen05_scheduler_store_leader_expr()
        return (
            f"({self._tcgen05_scheduler_owner_warp_expr()}) "
            "and cute.arch.make_warp_uniform(cute.arch.block_idx_in_cluster()) == cutlass.Int32(0)"
        )

    def _retarget_tcgen05_shared_scheduler_to_exec(
        self, layout: Tcgen05PersistentProgramIDs._Tcgen05PersistentLayout
    ) -> None:
        """Make the shared persistent loop's scheduler live on the exec warp.

        Once the TMA-load warp is lifted into a role-local sibling loop, the
        scheduler should not ride on that producer role. The exec warp remains
        a single, always-launched warp, so it is a stable owner for the shared
        scheduler prelude and for any residual shared loop kept by validated
        cluster_m=1 or guarded fallback shapes.
        """
        exec_warp = self._tcgen05_exec_warp_expr()
        layout.scheduler_owner_warp = exec_warp
        layout.cluster_scheduler_leader = (
            f"({exec_warp}) "
            "and cute.arch.make_warp_uniform(cute.arch.block_idx_in_cluster()) == cutlass.Int32(0)"
        )
        layout.scheduler_leader_predicate = (
            layout.cluster_scheduler_leader if layout.cluster_m > 1 else exec_warp
        )

    def _tcgen05_store_work_tile_statements(
        self, work_tile_var: str, smem_var: str
    ) -> list[ast.stmt]:
        return [
            statement_from_string(
                f"{smem_var}[cutlass.Int32(0)] = {work_tile_var}.tile_idx[0]"
            ),
            statement_from_string(
                f"{smem_var}[cutlass.Int32(1)] = {work_tile_var}.tile_idx[1]"
            ),
            statement_from_string(
                f"{smem_var}[cutlass.Int32(2)] = {work_tile_var}.tile_idx[2]"
            ),
            statement_from_string(
                f"{smem_var}[cutlass.Int32(3)] = "
                f"(cutlass.Int32(1) if {work_tile_var}.is_valid_tile else cutlass.Int32(0))"
            ),
        ]

    def _tcgen05_scheduler_if(self, predicate: str, body: list[ast.stmt]) -> ast.If:
        return create(
            ast.If,
            test=expr_from_string(predicate),
            body=body,
            orelse=[],
        )

    def _tcgen05_tma_load_role_predicate(self) -> str:
        """Boolean expression that gates the TMA-load warp's role block.

        ``CuteTcgen05MatmulPlan.tma_warp_id`` is the launched-CTA warp
        index assigned to TMA load + (currently) the persistent
        scheduler. Match the tagging that ``cute_mma.py`` already emits
        (``f"{tma_warp} = {warp_idx} == cutlass.Int32({tma_warp_id})"``)
        so the predicate evaluates the same on every warp.
        """
        plan = self._tcgen05_plan()
        assert plan is not None, (
            "tcgen05 TMA-load role predicate requires a registered matmul plan"
        )
        warp = "cute.arch.make_warp_uniform(cute.arch.warp_idx())"
        if plan.ab_load_warp_count > 1:
            # ``tcgen05_warp_spec_ab_load_warps=2``: warps 5 and 6 both run
            # the role (``cute_mma._build_shared_ring_producer``).
            return (
                f"{warp} >= cutlass.Int32({plan.ab_load_warp_begin}) "
                f"and {warp} < cutlass.Int32({plan.ab_load_warp_end})"
            )
        return f"{warp} == cutlass.Int32({plan.tma_warp_id})"

    def _tcgen05_grouped_a_coop_fwd_role_predicate(self) -> str:
        """Boolean expression that gates the cooperative N-cluster forwarder warp."""
        plan = self._tcgen05_plan()
        assert plan is not None
        warp = "cute.arch.make_warp_uniform(cute.arch.warp_idx())"
        return f"{warp} == cutlass.Int32({plan.grouped_a_coop_fwd_warp_id})"

    def _tcgen05_grouped_a_producer_role_predicate(self) -> str:
        """Boolean expression that gates grouped operand-A producer warps."""
        plan = self._tcgen05_plan()
        assert plan is not None
        warp = "cute.arch.make_warp_uniform(cute.arch.warp_idx())"
        return (
            f"{warp} >= cutlass.Int32({plan.grouped_a_producer_warp_begin}) "
            f"and {warp} < cutlass.Int32({plan.grouped_a_producer_warp_end})"
        )

    def _tcgen05_mma_exec_role_predicate(self) -> str:
        """Boolean expression that gates the MMA-exec warp's role block."""
        plan = self._tcgen05_plan()
        assert plan is not None, (
            "tcgen05 MMA-exec role predicate requires a registered matmul plan"
        )
        return (
            "cute.arch.make_warp_uniform(cute.arch.warp_idx()) "
            f"== cutlass.Int32({plan.exec_warp_id})"
        )

    def _tcgen05_prologue_xform_role_predicate(self) -> str:
        """Boolean expression that gates the unified operand-prologue transform
        warps (warps ``[begin, end)``)."""
        plan = self._tcgen05_plan()
        assert plan is not None and plan.has_prologue_xform_warps, (
            "tcgen05 prologue-xform predicate requires prologue_xform_warp_count > 0"
        )
        warp = "cute.arch.make_warp_uniform(cute.arch.warp_idx())"
        return (
            f"{warp} >= cutlass.Int32({plan.prologue_xform_warp_begin}) "
            f"and {warp} < cutlass.Int32({plan.prologue_xform_warp_end})"
        )

    def _tcgen05_prologue_coop_fwd_role_predicate(self) -> str:
        """Boolean expression that gates the cooperative N-cluster forwarder warp."""
        plan = self._tcgen05_plan()
        assert plan is not None and plan.has_prologue_coop_fwd_warp, (
            "tcgen05 prologue-coop-fwd predicate requires prologue_coop_n > 1"
        )
        warp = "cute.arch.make_warp_uniform(cute.arch.warp_idx())"
        return f"{warp} == cutlass.Int32({plan.prologue_coop_fwd_warp_id})"

    def _tcgen05_epi_role_predicate(self) -> str:
        """Boolean expression that gates the epilogue warps' role block.

        Workstream A Stage 4 (cycle 93, Path B shared-loop split): when the
        matmul plan carries a store warp (``has_store_warp``), the predicate
        is WIDENED to also admit ``store_warp_id`` so the store warp runs the
        SAME epilogue role-local while as the 4 epi warps — sharing the
        descriptor/SMEM/layout setup and the sched-consumer + subtile loop
        (no re-derivation; this is what makes Path B cheap vs the independent
        store-warp loop of Path A). Inside the loop the per-subtile tail is
        split by warp role with inline gates emitted in the tail source
        (``store_epilogue._codegen_cute_store_tcgen05_tile``): the 4 epi warps
        (``epi_active`` = ``warp_idx < epi_warp_count``) own T2R/R2S + the
        C-store producer commit, and the store warp (``warp_idx ==
        store_warp_id``) owns the consumer-wait + TMA-D + consumer-release
        drain. When ``store_warps=0`` the predicate is the historical
        ``warp_idx < epi_warp_count`` and codegen is byte-identical.
        """
        plan = self._tcgen05_plan()
        assert plan is not None, (
            "tcgen05 epilogue role predicate requires a registered matmul plan"
        )
        epi_predicate = (
            "cute.arch.make_warp_uniform(cute.arch.warp_idx()) "
            f"< cutlass.Int32({plan.epi_warp_count})"
        )
        if not plan.has_store_warp:
            return epi_predicate
        return (
            f"({epi_predicate} or "
            "cute.arch.make_warp_uniform(cute.arch.warp_idx()) "
            f"== cutlass.Int32({plan.store_warp_id}))"
        )

    def _tcgen05_scheduler_role_predicate(self) -> str:
        """Boolean expression that gates the scheduler warp's role block.

        Active under ``ROLE_LOCAL_WITH_SCHEDULER`` only; gating is
        ``warp_idx == scheduler_warp_id`` against the dedicated warp
        the matmul plan reserves for centralized tile scheduling.
        """
        plan = self._tcgen05_plan()
        assert plan is not None and plan.has_scheduler_warp, (
            "tcgen05 scheduler role predicate requires a matmul plan "
            "with has_scheduler_warp=True"
        )
        return (
            "cute.arch.make_warp_uniform(cute.arch.warp_idx()) "
            "== cutlass.Int32(plan.scheduler_warp_id)".replace(
                "plan.scheduler_warp_id", str(plan.scheduler_warp_id)
            )
        )

    def _tcgen05_c_input_role_predicate(self) -> str:
        """Boolean expression that gates the C-input warp's role block.

        Active when the matmul plan has ``c_input_warp_count > 0``
        (``cute_plan.md`` §7.5.3.2). The C-input warp sits at warp
        id ``scheduler_warp_id + scheduler_warp_count`` — directly
        after the scheduler warp in the launched-CTA layout. Cycle 1
        of the producer-body split: the role-local while body is
        empty (consumer side still reads from GMEM in
        ``memory_ops._aux_subtile_load_source``); cycle 2 fills in
        the producer GMEM→SMEM cooperative copy, cycle 3 the
        consumer-side SMEM read flip.
        """
        plan = self._tcgen05_plan()
        assert plan is not None and plan.has_c_input_warp, (
            "tcgen05 C-input role predicate requires a matmul plan "
            "with has_c_input_warp=True"
        )
        return (
            "cute.arch.make_warp_uniform(cute.arch.warp_idx()) "
            f"== cutlass.Int32({plan.c_input_warp_id})"
        )

    def _split_tcgen05_invariant_setup(
        self, device_function: DeviceFunction, body: list[ast.stmt]
    ) -> tuple[list[ast.stmt], list[ast.stmt], list[ast.stmt]]:
        """Split the device-function prefix into hoisted setup vs per-tile body.

        Codegen has explicitly tagged the per-tile statements via
        ``cute_state.register_tcgen05_per_tile_stmts``. Everything else can be
        hoisted out of the work-tile loop. This matches Quack's pattern of
        building pipelines once per kernel and replaying state per tile.

        The PID decomposition emitted by ``_decompose_virtual_pid``
        references ``virtual_pid_var`` (defined in the loop header) and
        produces ``pid_0``, ``pid_1`` etc. that are then consumed by
        downstream offset computations. To capture this transitive
        dependency without plumbing tagging through every codegen path, we
        do a single forward pass: seed the per-tile name set with
        ``virtual_pid_var``; any statement that reads or writes a per-tile
        name is itself per-tile, and any names it assigns become per-tile
        too.
        """
        cute_state = device_function.cute_state
        if not cute_state.has_tcgen05_per_tile_marks:
            return [], [], body

        per_tile_names: set[str] = {self.virtual_pid_var}
        hoisted: list[ast.stmt] = []
        epi_role_prelude: list[ast.stmt] = []
        tma_role_prelude: list[ast.stmt] = []
        wrapped: list[ast.stmt] = []
        for stmt in body:
            if cute_state.is_tcgen05_epi_role_prelude(stmt):
                epi_role_prelude.append(stmt)
                continue
            if cute_state.is_tcgen05_tma_role_prelude(stmt):
                tma_role_prelude.append(stmt)
                continue
            reads, writes = _stmt_name_uses(stmt)
            is_per_tile = (
                cute_state.is_tcgen05_per_tile(stmt)
                or bool(reads & per_tile_names)
                or bool(writes & per_tile_names)
            )
            if is_per_tile:
                per_tile_names.update(writes)
                wrapped.append(stmt)
            else:
                hoisted.append(stmt)
        self._tcgen05_tma_role_prelude_stmts = tma_role_prelude
        return hoisted, epi_role_prelude, wrapped

    def _collect_tcgen05_role_blocks(
        self, device_function: DeviceFunction, body: list[ast.stmt]
    ) -> list[Tcgen05PersistentProgramIDs._PersistentRoleBlock]:
        """Partition the per-tile body into warp-role blocks (inline weave).

        Thin wrapper around :meth:`_partition_tcgen05_role_blocks` that
        flattens the partitioned result back into a single linear sequence
        of role blocks preserving the original body's emit order. This is
        the legacy producer used by
        :meth:`_build_tcgen05_persistent_tile_body` for the single-shared-
        ``while`` path -- TMA-load role blocks become inline
        ``if {tma_warp_predicate}: ...`` wrappers in their original
        positions inside the per-tile body.

        See :meth:`_partition_tcgen05_role_blocks` for the lower-level
        contract that the role-local-while consumer in
        :meth:`_build_tcgen05_persistent_tile_body_role_local` consumes
        directly.
        """
        partition = self._partition_tcgen05_role_blocks(device_function, body)
        return partition.role_blocks_inline

    def _partition_tcgen05_role_blocks(
        self, device_function: DeviceFunction, body: list[ast.stmt]
    ) -> Tcgen05PersistentProgramIDs._PartitionedRoleBody:
        """Walk the per-tile body and produce a structured role-block partition.

        Returns a :class:`_PartitionedRoleBody` carrying:

        - ``role_blocks_inline``: the legacy linear sequence of role
          blocks preserving the original emit order. Top-level
          role-tagged statements stay sandwiched between shared blocks
          here, ready for the inline-weave consumer to wrap them in
          ``if {role_predicate}: ...``.
        - ``role_blocks_extracted``: each non-shared role block as a
          standalone unit, decoupled from any surrounding shared
          statements. The extract-and-remove consumer in
          :meth:`_build_tcgen05_persistent_tile_body_role_local` lifts
          these into role-local ``while`` loops.
        - ``shared_body_extracted``: the original ``body`` with every
          top-level tagged statement removed. The extract consumer
          weaves this into the shared ``while`` while the extracted
          role blocks fill the role-local ``while`` siblings.

        The producer walks the body in order. Each maximal run of
        consecutive statements tagged for the same role is collapsed into
        a role block gated by that role's warp predicate. Everything else
        lives in the surrounding shared blocks. This preserves the
        original emit order for the inline view: role-tagged statements
        sandwiched between shared statements stay sandwiched, only wrapped
        in a role-gate ``if``. The extracted view removes top-level role
        blocks from the shared body and emits them as role-local sibling
        ``while`` loops.

        Some tagged statements still gate themselves on role predicates
        inline. In the inline view that is functionally redundant with the
        outer role-block ``if``. In the extracted role-local path, newly
        split producer / exec K-loops can drop those inline gates because
        the enclosing role-local ``while`` already restricts execution.

        When no role tags are present, the producer returns a single
        shared block carrying the full body. This is the non-tcgen05 path,
        the universal-MMA path, and any kernel that never registers role
        tags. The consumer
        (``_build_tcgen05_persistent_tile_body``) handles the
        single-block case identically to the pre-split implementation.

        **Nested tags inside top-level loops.** The K-loop's per-iter
        role blocks can be emitted INSIDE the K-loop body via
        ``cg.add_statement(...)``, so they are not top-level statements
        of the per-tile body. Tagged statements found inside top-level
        ``for`` / ``while`` loop bodies get rewritten in place: each
        tagged child statement is wrapped with
        ``if {role_predicate}: <child>`` so the role gate is visible in
        the generated source. This legacy inline path is still used for
        shapes that do not enter the role-local static-full path.

        Recursion is intentionally one level deep: the K-loop is the
        only top-level loop the role partitioner needs to reach into
        today, and a one-level recursion keeps the code simple. If
        future codegen places tagged statements inside nested loops the
        recursion can be deepened then.
        """
        tma_load_predicate = self._tcgen05_tma_load_role_predicate()
        mma_exec_predicate = self._tcgen05_mma_exec_role_predicate()
        epi_predicate = self._tcgen05_epi_role_predicate()
        cute_state = device_function.cute_state
        role_predicates_by_id: dict[int, str] = {}
        for stmt_id in cute_state.tcgen05_tma_load_role_stmt_ids:
            role_predicates_by_id[stmt_id] = tma_load_predicate
        for stmt_id in cute_state.tcgen05_mma_exec_role_stmt_ids:
            assert stmt_id not in role_predicates_by_id, (
                "tcgen05 role statement registered for multiple warp roles"
            )
            role_predicates_by_id[stmt_id] = mma_exec_predicate
        for stmt_id in cute_state.tcgen05_epi_role_stmt_ids:
            assert stmt_id not in role_predicates_by_id, (
                "tcgen05 role statement registered for multiple warp roles"
            )
            role_predicates_by_id[stmt_id] = epi_predicate
        if cute_state.tcgen05_grouped_a_producer_role_stmt_ids:
            gprod_predicate = self._tcgen05_grouped_a_producer_role_predicate()
            for stmt_id in cute_state.tcgen05_grouped_a_producer_role_stmt_ids:
                assert stmt_id not in role_predicates_by_id, (
                    "tcgen05 role statement registered for multiple warp roles"
                )
                role_predicates_by_id[stmt_id] = gprod_predicate
        if cute_state.tcgen05_grouped_a_coop_fwd_role_stmt_ids:
            gfwd_predicate = self._tcgen05_grouped_a_coop_fwd_role_predicate()
            for stmt_id in cute_state.tcgen05_grouped_a_coop_fwd_role_stmt_ids:
                assert stmt_id not in role_predicates_by_id, (
                    "tcgen05 role statement registered for multiple warp roles"
                )
                role_predicates_by_id[stmt_id] = gfwd_predicate
        if cute_state.tcgen05_prologue_xform_role_stmt_ids:
            xform_predicate = self._tcgen05_prologue_xform_role_predicate()
            for stmt_id in cute_state.tcgen05_prologue_xform_role_stmt_ids:
                assert stmt_id not in role_predicates_by_id, (
                    "tcgen05 role statement registered for multiple warp roles"
                )
                role_predicates_by_id[stmt_id] = xform_predicate
        if cute_state.tcgen05_prologue_coop_fwd_role_stmt_ids:
            coop_predicate = self._tcgen05_prologue_coop_fwd_role_predicate()
            for stmt_id in cute_state.tcgen05_prologue_coop_fwd_role_stmt_ids:
                assert stmt_id not in role_predicates_by_id, (
                    "tcgen05 role statement registered for multiple warp roles"
                )
                role_predicates_by_id[stmt_id] = coop_predicate

        if not role_predicates_by_id:
            single = self._PersistentRoleBlock(role_predicate=None, stmts=list(body))
            return self._PartitionedRoleBody(
                role_blocks_inline=[single],
                role_blocks_extracted=[],
                shared_body_extracted=list(body),
            )

        inline_blocks: list[Tcgen05PersistentProgramIDs._PersistentRoleBlock] = []
        extracted_blocks: list[Tcgen05PersistentProgramIDs._PersistentRoleBlock] = []
        shared_body_extracted: list[ast.stmt] = []
        current_shared: list[ast.stmt] = []
        current_role_predicate: str | None = None
        current_role_stmts: list[ast.stmt] = []
        # Track every role-tag id the partitioner consumes so we can
        # detect a registered tag that never landed in a role block --
        # i.e. a top-level tag that was hoisted out of the work-tile
        # body before the partitioner ran, or a tag buried in a
        # container the recursion does not enter (anything other than
        # a top-level ``for`` / ``while``). Either case would silently
        # drop the role gate: below, a kernel whose K loop is nested is
        # refused by name and any other miss asserts.
        visited_role_ids: set[int] = set()

        def role_predicate_for(stmt: ast.stmt) -> str | None:
            return role_predicates_by_id.get(id(stmt))

        def flush_shared() -> None:
            if current_shared:
                inline_blocks.append(
                    self._PersistentRoleBlock(
                        role_predicate=None, stmts=list(current_shared)
                    )
                )
                current_shared.clear()

        def flush_role() -> None:
            nonlocal current_role_predicate
            if current_role_stmts:
                assert current_role_predicate is not None
                # The inline view holds the role block in its original
                # position so the inline-weave consumer keeps the
                # defines-before-uses invariant unchanged. The extracted
                # view holds a structurally-separated copy of the same
                # statements so the role-local-while consumer can lift
                # them into a sibling ``while`` without disturbing the
                # shared body's order.
                inline_blocks.append(
                    self._PersistentRoleBlock(
                        role_predicate=current_role_predicate,
                        stmts=list(current_role_stmts),
                    )
                )
                extracted_blocks.append(
                    self._PersistentRoleBlock(
                        role_predicate=current_role_predicate,
                        stmts=list(current_role_stmts),
                    )
                )
                current_role_stmts.clear()
                current_role_predicate = None

        def wrap_nested_role_in_for_or_while(stmt: ast.stmt) -> None:
            """Walk a top-level ``for`` / ``while`` body; wrap tagged
            children in ``if {role_predicate}: <child>``. Mutates the
            loop body in place so the loop emits with role gating in
            place of the original child."""
            if not isinstance(stmt, (ast.For, ast.While)):
                return
            new_body: list[ast.stmt] = []
            for child in stmt.body:
                child_predicate = role_predicate_for(child)
                if child_predicate is not None:
                    visited_role_ids.add(id(child))
                    new_body.append(
                        create(
                            ast.If,
                            test=expr_from_string(child_predicate),
                            body=[child],
                            orelse=[],
                        )
                    )
                else:
                    new_body.append(child)
            stmt.body = new_body

        for stmt in body:
            role_predicate = role_predicate_for(stmt)
            if role_predicate is not None:
                flush_shared()
                visited_role_ids.add(id(stmt))
                if (
                    current_role_predicate is not None
                    and current_role_predicate != role_predicate
                ):
                    flush_role()
                current_role_predicate = role_predicate
                current_role_stmts.append(stmt)
            else:
                flush_role()
                wrap_nested_role_in_for_or_while(stmt)
                current_shared.append(stmt)
                shared_body_extracted.append(stmt)
        flush_shared()
        flush_role()

        registered_role_ids = frozenset(role_predicates_by_id)
        missed_ids = registered_role_ids - visited_role_ids
        k_loop = cute_state.tcgen05.matmul_plan_graph
        if (
            missed_ids
            and k_loop is not None
            and _k_loop_is_nested(device_function, k_loop)
        ):
            # The roles' statements are gated at the top of the per-tile
            # body, the K loop's own one level in. A product that a loop of
            # the tile loop runs, or a branch of it that the device decides,
            # has them elsewhere: outside the per-tile body with its loop,
            # or under the branch. That is what the kernel says, not a
            # registration to assert on. A branch this config folds leaves
            # the K loop where the `_if` stands: a miss there asserts.
            raise exc.BackendUnsupported(
                "cute",
                "a persistent tcgen05 kernel runs a product whose K loop is a "
                "statement of its tile loop; this kernel has the K loop inside "
                "another loop or a branch of it (pid_type='flat' has no "
                "persistent schedule)",
            )
        assert not missed_ids, (
            f"{len(missed_ids)} tcgen05 role-tagged statement(s) were "
            "registered but not visited by the role partitioner. Top-level "
            "tagged stmts must also be per-tile-registered (otherwise the "
            "splitter hoists them out of the work-tile body before the "
            "partitioner runs); nested tagged stmts must be direct children "
            "of a top-level ``for`` / ``while`` in the per-tile body (the "
            "recursion is one level deep and does not enter ``if`` / other "
            "containers)."
        )
        return self._PartitionedRoleBody(
            role_blocks_inline=inline_blocks,
            role_blocks_extracted=extracted_blocks,
            shared_body_extracted=shared_body_extracted,
        )

    def _extract_tcgen05_post_loop_stmts(
        self, device_function: DeviceFunction, body: list[ast.stmt]
    ) -> tuple[list[ast.stmt], list[ast.stmt]]:
        """Pull post-loop tagged statements out of ``body``.

        Returns ``(remaining, post_loop)`` preserving relative order.

        Statements registered via ``cute_state.register_tcgen05_post_loop_stmts``
        belong after the persistent work-tile loop (one-shot drains:
        ``producer_tail``, TMEM dealloc, allocator setup). Without this
        extraction they would execute every tile, which wastes work and
        can corrupt pipeline state.
        """
        cute_state = device_function.cute_state
        if not cute_state.has_tcgen05_post_loop_marks:
            return body, []
        remaining: list[ast.stmt] = []
        post_loop: list[ast.stmt] = []
        for stmt in body:
            if cute_state.is_tcgen05_post_loop(stmt):
                post_loop.append(stmt)
            else:
                remaining.append(stmt)
        return remaining, post_loop

    # Host-side variable that binds the total-tile expression once so the
    # guard message can format it. Private name avoids user/host collisions.
    _MULTI_TILE_GUARD_TOTAL_VAR: ClassVar[str] = (
        "_helion_tcgen05_persistent_total_tiles"
    )

    # Error message body for the multi-tile guard. Kept as a class constant so
    # the test pin and the error path stay in sync. ``%d`` is filled in at
    # runtime with the bound total-tile count. The K-tile limit is the
    # role-local pair's (``CuteTcgen05MatmulPlan.max_two_cta_k_tiles``:
    # ``tcgen05_two_cta_max_k_tiles`` of the operand dtype).
    _MULTI_TILE_GUARD_MESSAGE: ClassVar[str] = (
        "Helion CuTe persistent + tcgen05 currently supports runtime "
        "execution only for validated single-root static full tiles: "
        "tcgen05_cluster_m=1 or role-local CtaGroup.TWO "
        "tcgen05_cluster_m=2 with at most "
        f"{TCGEN05_TWO_CTA_SIXTEEN_BIT_MAX_K_TILES} K tiles over 16-bit "
        f"operands ({TCGEN05_TWO_CTA_MAX_K_TILES} over other dtypes). "
        "Partial K/M/N tile "
        "fallback shapes, CtaGroup.TWO shapes above the validated K-tile "
        "limit, multi-root kernels, and unvalidated cluster_m settings can "
        "produce wrong output, hang, or launch-fail. The kernel was launched "
        "with total_tiles=%d, which is outside the validated persistent "
        "scheduler set for this path. "
        'Use a non-persistent pid_type (e.g. "flat"), pick a single-root '
        "static-full-tile kernel with tcgen05_cluster_m=1, or pick a "
        "validated single-root static-full CtaGroup.TWO shape within that "
        "K-tile limit."
    )

    def _emit_host_multi_tile_guard(
        self,
        device_function: DeviceFunction,
        host_total_pids_expr: str | None = None,
        guard_threshold: int | str = 1,
    ) -> None:
        """Emit a host-side guard against multi-tile execution.

        The single-root static full-tile role-local path has multi-tile
        runtime coverage for ``tcgen05_cluster_m == 1``. Validated static-full
        CtaGroup.TWO uses role-local scheduler loops over the capped persistent
        grid, so no multi-tile host guard is emitted for that set.
        Legacy non-role-local tcgen05 persistent kernels, multi-root kernels,
        cluster_m > 1 fallback configs, and CtaGroup.TWO configs above the
        validated K-tile cap still hit, or lack coverage for, wrong-output /
        hang / launch-failure modes, so this guard remains for those paths.
        Single-tile cluster_m=1 fallback shapes continue to run.

        The autotuner narrowing in
        ``tcgen05_config.surface.narrow_autotune_to_validated_configs`` removes
        ``persistent_blocked`` / ``persistent_interleaved`` from the search
        space for tcgen05 BF16/FP16 matmuls, so this guard only fires for
        explicit user configs that bypass autotune.

        The threshold is intentionally ``total_tiles > 1`` for guarded
        cluster_m=1 single-root fallback paths. For cluster_m > 1 fallback and
        CtaGroup.TWO shapes above the K-tile cap this converts known launch,
        timeout, and wrong-output failures into a host error. Multi-root kernels use
        ``total_tiles > 0`` because the scheduler grid is derived from only the
        first root case; even one tile in a later case is unsafe.
        """
        host_total_pids = host_total_pids_expr
        if host_total_pids is None:
            host_total_pids = " * ".join(
                f"({pid.num_pids_expr(is_device=False)})" for pid in self.pid_info
            )
        if not host_total_pids:
            return
        # Bind the host-side total-tiles expression once so non-trivial pid-
        # count expressions are not duplicated in the emitted source.
        total_var = self._MULTI_TILE_GUARD_TOTAL_VAR
        device_function.codegen.host_statements.append(
            statement_from_string(f"{total_var} = {host_total_pids}")
        )
        # Use ``repr()`` so the literal survives ``statement_from_string``
        # placeholder parsing (``{word}`` is reserved); ``%d`` interpolates
        # the total-tile count at runtime.
        message_literal = repr(self._MULTI_TILE_GUARD_MESSAGE)
        guard = (
            f"if {total_var} > {guard_threshold}:\n"
            f"    raise RuntimeError({message_literal} % ({total_var},))"
        )
        device_function.codegen.host_statements.append(statement_from_string(guard))

    def _hoist_tcgen05_tma_role_block(
        self,
        setup: list[ast.stmt],
        anchor: ast.stmt,
        side_block: ast.stmt | None = None,
        side_anchor: ast.stmt | None = None,
    ) -> None:
        """Move the TMA-load warp's role block right after ``anchor``, and
        the epilogue warp's operand L2 prefetch (``side_block``) right after
        ``side_anchor``.

        ``cute_mma`` decided ``tcgen05_hoist_tma_role`` (one tile per CTA),
        ``tcgen05_hoist_persistent_tma_role`` or the row-union hoist and
        recorded the anchor: the cluster ``pipeline_init_arrive`` on the
        clustered path, the mbarrier init fence on the plain merged-init path.
        The prefix's init wait (cluster wait or pipeline-init named barrier)
        is guarded to the other warps and the TMA-load role carries its own
        wait: ahead of its first stage on the one-shot kernel, ahead of its
        first tile's first stage on the persistent kernel, in its role
        prelude ahead of the persistent loop on the row-union kernel.
        Everything the role block reads (TMA atoms, SMEM operand tensors, the
        AB pipeline and its producer state, multicast masks) is defined
        before the anchor; the TMEM allocation and the other roles follow it
        unchanged.
        """
        anchor_index = next(index for index, stmt in enumerate(setup) if stmt is anchor)
        tma_predicate = self._tcgen05_tma_load_role_predicate()
        role_indices = [
            index
            for index, stmt in enumerate(setup)
            if index > anchor_index
            and isinstance(stmt, ast.If)
            and ast.unparse(stmt.test) == tma_predicate
        ]
        if len(role_indices) != 1:
            # A scheduler full/edge phase split emits two TMA role blocks;
            # the hoist predicates exclude scheduler warps, so this is a
            # precondition violation, reported as unsupported rather than
            # asserted.
            raise exc.BackendUnsupported(
                "cute",
                "tcgen05 TMA-role hoist expects exactly one TMA-load role block "
                f"after the cluster arrive, found {len(role_indices)}",
            )
        role_block = setup.pop(role_indices[0])
        setup.insert(anchor_index + 1, role_block)
        if side_block is not None:
            # The epilogue warp's operand L2 prefetch
            # (``_tcgen05_side_l2_prefetch_block``) follows the tensor-memory
            # allocation barrier (``cute_mma``'s
            # ``tcgen05_side_l2_prefetch_warp``): no other warp waits for
            # the prefetching warp there, and the TMA-load warp, whose role
            # block sits ahead of it, has issued its first stage and arrived
            # on the release barrier the block tests wherever the launch's
            # dependency was not pending.
            assert side_anchor is not None
            setup.pop(
                next(index for index, stmt in enumerate(setup) if stmt is side_block)
            )
            setup.insert(
                next(index for index, stmt in enumerate(setup) if stmt is side_anchor)
                + 1,
                side_block,
            )

    def _setup_tcgen05_persistent_kernel(
        self,
        device_function: DeviceFunction,
    ) -> list[ast.stmt]:
        wrapped_body = cast("list[ast.stmt]", list(device_function.body))
        multi_root_pid = device_function.pid
        is_multi_root = isinstance(multi_root_pid, ForEachProgramID)
        host_guard_total_pids = None
        if is_multi_root:
            assert isinstance(multi_root_pid, ForEachProgramID)
            shared_pid_var = multi_root_pid.shared_pid_var
            host_guard_total_pids = multi_root_pid.total_pids_expr(is_device=False)
            wrapped_body = [
                statement_from_string(f"{shared_pid_var} = {self.virtual_pid_var}"),
                *wrapped_body,
            ]
        # Order matters: pull post-loop cleanup out FIRST so the per-tile
        # splitter never has a chance to trace those statements into the
        # work-tile body via name propagation. Reversing this would re-
        # introduce the dominance-error class of bugs that motivated the
        # post-loop tag.
        wrapped_body, post_loop_stmts = self._extract_tcgen05_post_loop_stmts(
            device_function, wrapped_body
        )
        hoisted_setup, epi_role_prelude_stmts, wrapped_body = (
            self._split_tcgen05_invariant_setup(device_function, wrapped_body)
        )

        layout = self._build_tcgen05_persistent_layout(device_function)
        partition = self._partition_tcgen05_role_blocks(device_function, wrapped_body)
        use_role_local_body = bool(partition.role_blocks_extracted)
        role_local_predicates = {
            role_block.role_predicate
            for role_block in partition.role_blocks_extracted
            if role_block.role_predicate is not None
        }
        has_all_role_local_bodies = {
            self._tcgen05_tma_load_role_predicate(),
            self._tcgen05_mma_exec_role_predicate(),
            self._tcgen05_epi_role_predicate(),
        }.issubset(role_local_predicates)
        use_validated_cluster_m1_role_local_body = (
            use_role_local_body and layout.cluster_m == 1 and not is_multi_root
        )
        use_validated_two_cta_role_local_body = (
            has_all_role_local_bodies
            and layout.cluster_m in (2, 4)
            and self._tcgen05_has_validated_role_local_two_cta_runtime()
            and not is_multi_root
        )
        use_validated_role_local_body = (
            use_validated_cluster_m1_role_local_body
            or use_validated_two_cta_role_local_body
        )
        # Once all three work-producing roles own independent persistent
        # schedulers, a single-root kernel no longer needs the shared scheduler
        # for progress. Whether its loop can actually disappear is decided
        # separately from the generated residual body's meaningful work.
        can_omit_shared_scheduler = has_all_role_local_bodies and not is_multi_root
        omit_shared_loop = (
            can_omit_shared_scheduler
            and not self._tcgen05_shared_loop_has_meaningful_work(
                partition, post_loop_stmts
            )
        )
        plan = self._tcgen05_plan()
        if (
            plan is not None
            and plan.grouped is not None
            and plan.grouped.worker_balance is not None
            and not (omit_shared_loop and use_validated_role_local_body)
        ):
            raise exc.BackendUnsupported(
                "cute",
                "balanced grouped workers require complete independent warp roles "
                "without a shared persistent loop",
            )
        if (
            use_validated_role_local_body
            and not omit_shared_loop
            and not self._tcgen05_uses_grouped_static_persistent()
        ):
            # The residual statements would run in a second, shared
            # work-tile loop after the role-local ones, and that launch hangs
            # (even for one constant store).  Running them in the epilogue
            # role's loop instead would have to replace the shared loop's
            # CTA-wide barriers; refuse until it does.
            raise exc.BackendUnsupported(
                "cute",
                "a statement beside the warp roles of a persistent tcgen05 "
                "matmul would run in a shared work-tile loop after them, "
                "which hangs; use a non-persistent pid_type",
            )
        if self._tcgen05_uses_staged_work_tile_mailbox() and not omit_shared_loop:
            raise exc.InvalidConfig(
                f"{TCGEN05_SCHED_STAGE_COUNT_CONFIG_KEY} > 1 requires omitted "
                "shared-loop full role-local scheduler codegen"
            )
        if use_role_local_body:
            # Retarget even for guarded cluster_m>1 / multi-root codegen so
            # compile-only inspection still sees the role-local scheduler shape.
            self._retarget_tcgen05_shared_scheduler_to_exec(layout)
        if not use_validated_role_local_body:
            guard_threshold: int | str
            if is_multi_root:
                guard_threshold = 0
            elif layout.cluster_m == 1:
                guard_threshold = 1
            else:
                # cluster_m > 2, cluster_m=2 without the full role-local body,
                # and role-local CtaGroup.TWO above the K-tile cap all use the
                # strict guard.
                guard_threshold = 0
            self._emit_host_multi_tile_guard(
                device_function,
                host_guard_total_pids,
                guard_threshold=guard_threshold,
            )

        setup: list[ast.stmt] = []
        # Fully role-local codegen does not consume the shared work-tile SMEM
        # handoff. Each role owns a scheduler loop over the capped persistent
        # grid, so validated cluster_m=1 and CtaGroup.TWO skip the shared
        # scheduler and residual loop.
        if not omit_shared_loop:
            setup.extend(self._build_tcgen05_persistent_prelude(layout))
        elif (
            self._tcgen05_has_scheduler_warp()
            and not device_function.cute_state.tcgen05.clc_direct_multicast
        ):
            # ``ROLE_LOCAL_WITH_SCHEDULER`` skips the shared loop but
            # *does* need the per-CTA work-tile SMEM mailbox: the
            # scheduler warp publishes per-tile coords there and
            # consumer warps read them after ``consumer_wait``.
            # Direct multicast CLC delivers responses directly to each
            # CTA's CLC response slots, so no work-tile mailbox is needed.
            setup.extend(
                self._build_tcgen05_work_tile_smem_alloc(layout, staged_ok=True)
            )
        elif device_function.cute_state.tcgen05.clc_direct_multicast:
            assert self._scheduler_family() is SchedulerFamily.CLC, (
                "clc_direct_multicast requires SchedulerFamily.CLC"
            )
        setup.extend(hoisted_setup)
        if use_role_local_body:
            if omit_shared_loop:
                role_local_whiles, shared_tile_body = (
                    self._build_tcgen05_persistent_tile_body_role_local(
                        device_function,
                        layout,
                        partition,
                        build_shared_tile_body=False,
                        epi_role_prelude_stmts=epi_role_prelude_stmts,
                        post_loop_stmts=post_loop_stmts,
                    )
                )
            else:
                role_local_whiles, shared_tile_body = (
                    self._build_tcgen05_persistent_tile_body_role_local(
                        device_function,
                        layout,
                        partition,
                        epi_role_prelude_stmts=epi_role_prelude_stmts,
                    )
                )
            setup.extend(role_local_whiles)
            hoist_anchor = device_function.cute_state.tcgen05.tma_role_hoist_anchor
            if hoist_anchor is not None:
                self._hoist_tcgen05_tma_role_block(
                    setup,
                    hoist_anchor,
                    device_function.cute_state.tcgen05.side_operand_l2_prefetch_block,
                    device_function.cute_state.tcgen05.side_operand_l2_prefetch_anchor,
                )
            if not omit_shared_loop:
                # Partial and multi-root role-local shapes still rejoin the
                # shared loop. Validated fully role-local codegen skips this
                # residual loop; its work is already owned by role-local
                # schedulers and cross-role pipelines.
                setup.append(
                    create(
                        ast.While,
                        test=expr_from_string(layout.work_tile_valid_var),
                        body=shared_tile_body,
                        orelse=[],
                    )
                )
        else:
            setup.append(
                create(
                    ast.While,
                    test=expr_from_string(layout.work_tile_valid_var),
                    body=self._build_tcgen05_persistent_tile_body(
                        layout, partition.role_blocks_inline
                    ),
                    orelse=[],
                )
            )
        setup.extend(post_loop_stmts)
        if (
            plan is not None
            and plan.grouped is not None
            and plan.grouped.worker_balance is not None
        ):
            balance = plan.grouped.worker_balance
            grid_indices = [
                index
                for index, stmt in enumerate(setup)
                if isinstance(stmt, ast.Assign)
                and len(stmt.targets) == 1
                and isinstance(stmt.targets[0], ast.Name)
                and stmt.targets[0].id == balance.grid
            ]
            assert len(grid_indices) == 1
            boundary = grid_indices[0] + 1
            # Metadata publication and the uniform count stay outside. DSL
            # 4.8 rejects dynamic kernel returns, so every MMA resource, role
            # loop and tail instead lives in one active-cluster branch.
            setup = [
                *setup[:boundary],
                create(
                    ast.If,
                    test=expr_from_string(balance.active_predicate),
                    body=setup[boundary:],
                    orelse=[],
                ),
            ]
        return setup

    @dataclasses.dataclass
    class _PersistentRoleBlock:
        """One warp-role's contribution to the per-tile work-tile body.

        Each role block carries the statements that conceptually belong
        to one warp role (TMA-load / MMA-exec / epi / scheduler), plus a
        ``role_predicate`` boolean expression that evaluates true on the
        warps that should run those statements. ``role_predicate is
        None`` denotes a "shared" block that runs on every warp -- this
        is the default for kernel statements that have no explicit role
        tag (e.g. PID decomposition, offset compute, cross-role
        ``cute.arch.sync_threads()`` calls).

        The legacy consumer
        (:meth:`_build_tcgen05_persistent_tile_body`) emits each role
        block sequentially inside the single shared work-tile ``while``:
        shared blocks become naked statements, role-gated blocks become
        ``if {role_predicate}: ...`` wrappers. This is functionally
        equivalent to the pre-split persistent body because every
        role-tagged statement was already gated on the same predicate
        inside its emit site (e.g. the initial TMA prefetch was already
        wrapped in ``if {tma_warp}:`` in ``cute_mma.py``).

        The role-local consumer
        (:meth:`_build_tcgen05_persistent_tile_body_role_local`) emits
        one role-local ``while`` per unique role predicate driven by
        its own scheduler instance. In the current mainloop-role
        intermediate, every
        warp still enters the shared body after any role-local work so
        existing CTA-wide ``cute.arch.sync_threads()`` barriers remain
        valid. The AB / acc pipelines carry producer-consumer ordering
        between the role-local TMA producer, role-local MMA exec, and
        shared epilogue consumer.
        """

        role_predicate: str | None
        stmts: list[ast.stmt]

    @dataclasses.dataclass
    class _PartitionedRoleBody:
        """Structured result of :meth:`_partition_tcgen05_role_blocks`.

        Carries three views of the same per-tile body so the inline-
        weave consumer and the role-local-while consumer can each pick
        the form that matches their emission shape:

        - ``role_blocks_inline``: the legacy linear sequence of role
          blocks preserving the original emit order. Top-level
          TMA-load-tagged statements appear sandwiched between shared
          blocks here, ready for the inline-weave consumer to wrap them
          in ``if {role_predicate}: ...``. When tagged statements are
          nested inside a top-level ``for`` / ``while``, the partitioner
          mutates the loop body in place to wrap the tagged child in an
          ``if {role_predicate}:``; the (now-mutated) loop appears in
          this view.
        - ``role_blocks_extracted``: each non-shared run of TMA-load-
          tagged top-level statements as a standalone block, decoupled
          from any surrounding shared statements. The role-local-while
          consumer lifts these into role-local ``while`` siblings.
          Nested tagged statements (inside top-level ``for`` / ``while``
          bodies) are NOT extracted; they stay inside their containing
          loop in ``role_blocks_inline`` / ``shared_body_extracted``.
        - ``shared_body_extracted``: the original ``body`` with every
          top-level tagged statement removed. Note that any top-level
          ``for`` / ``while`` containing nested tagged children appears
          here in its mutated (inline-wrapped) form, so this view is
          fully decoupled from ``role_blocks_extracted`` only when the
          partitioner did not need to recurse.

        The top-level lists are independent: mutating the elements list
        of one view does not affect another. The contained ``ast.stmt``
        nodes, however, are shared across views by reference -- mutating
        a node in place (e.g. wrapping it in an ``ast.If``) is visible
        from every view that references it. Consumers that need to
        rewrite an AST node should ``ast.copy_location`` / construct a
        fresh node rather than mutate in place.
        """

        role_blocks_inline: list[Tcgen05PersistentProgramIDs._PersistentRoleBlock]
        role_blocks_extracted: list[Tcgen05PersistentProgramIDs._PersistentRoleBlock]
        shared_body_extracted: list[ast.stmt]

    @dataclasses.dataclass
    class _Tcgen05PersistentLayout:
        """Variables and predicates threaded through the persistent kernel.

        The layout is materialised once per kernel and shared between the
        prelude (pre-loop init) and the per-tile body. Cluster-only
        fields are unused when ``cluster_m == 1``.
        """

        cluster_m: int
        scheduler_owner_warp: str
        cluster_scheduler_leader: str
        consumer_leader_var: str
        scheduler_leader_predicate: str
        tile_sched_params_var: str
        tile_sched_var: str
        work_tile_var: str
        work_tile_smem_ptr: str
        work_tile_smem: str
        work_tile_smem_tensor: str
        work_tile_coord_vars: list[str]
        work_tile_valid_var: str
        linear_pid_expr: str
        sched_pipeline_mbars: str
        sched_pipeline: str
        sched_pipeline_producer_group: str
        sched_pipeline_consumer_group: str
        sched_producer_state: str
        sched_consumer_state: str
        sched_barrier_ptr: str
        sched_peer_rank: str
        sched_peer_m: str
        refresh_work_tile_stmts: list[ast.stmt]
        work_tile_publish_stmts: list[ast.stmt]
        work_tile_consume_stmts: list[ast.stmt]
        work_tile_release_stmts: list[ast.stmt]
        # ``cluster_n`` is the multicast factor along the cluster N axis;
        # default 1 keeps every existing test (and the cluster_n=1 byte-
        # identity golden) unchanged. Threaded through to the launch grid
        # / scheduler params when cluster_n>1 (cute_plan.md §6.12.7).
        cluster_n: int = 1

    def _build_tcgen05_persistent_layout(
        self, device_function: DeviceFunction
    ) -> _Tcgen05PersistentLayout:
        """Allocate persistent-kernel variables and build the work-tile
        publish/consume/release/refresh statement helpers shared between
        the prelude and the per-tile body.
        """
        cluster_m = self._tcgen05_cluster_m()
        tile_sched_params_var = device_function.new_var("tcgen05_tile_sched_params")
        tile_sched_var = device_function.new_var("tcgen05_tile_sched")
        work_tile_var = device_function.new_var("tcgen05_work_tile")
        work_tile_smem_ptr = device_function.new_var("tcgen05_work_tile_smem_ptr")
        work_tile_smem = device_function.new_var("tcgen05_work_tile_smem")
        work_tile_smem_tensor = device_function.new_var("tcgen05_work_tile_smem_tensor")
        work_tile_coord_vars = [
            device_function.new_var(f"tcgen05_work_tile_idx_{i}") for i in range(3)
        ]
        work_tile_valid_var = device_function.new_var("tcgen05_work_tile_valid")
        scheduler_owner_warp = self._tcgen05_scheduler_owner_warp_expr()
        cluster_scheduler_leader = self._tcgen05_cluster_scheduler_leader_expr()
        consumer_leader_var = device_function.new_var("tcgen05_sched_consumer_leader")
        scheduler_leader_predicate = (
            cluster_scheduler_leader if cluster_m > 1 else scheduler_owner_warp
        )
        coord_terms, pair_axis = self._tcgen05_mailbox_coord_terms(work_tile_coord_vars)
        linear_pid_expr = self._tcgen05_linear_virtual_pid_from_coords_expr(
            coord_terms,
            pair_axis=pair_axis,
            count_dtype=self.grouped_count_dtype(self.l2_group_size),
        )
        sched_pipeline_mbars = device_function.new_var("tcgen05_sched_pipeline_mbars")
        sched_pipeline = device_function.new_var("tcgen05_sched_pipeline")
        sched_pipeline_producer_group = device_function.new_var(
            "tcgen05_sched_pipeline_producer_group"
        )
        sched_pipeline_consumer_group = device_function.new_var(
            "tcgen05_sched_pipeline_consumer_group"
        )
        sched_producer_state = device_function.new_var("tcgen05_sched_producer_state")
        sched_consumer_state = device_function.new_var("tcgen05_sched_consumer_state")
        sched_barrier_ptr = device_function.new_var("tcgen05_sched_barrier_ptr")
        sched_peer_rank = device_function.new_var("tcgen05_sched_peer_rank")
        sched_peer_m = device_function.new_var("tcgen05_sched_peer_m")

        refresh_work_tile: list[ast.stmt] = [
            statement_from_string(f"{coord_var} = {work_tile_smem}[cutlass.Int32({i})]")
            for i, coord_var in enumerate(work_tile_coord_vars)
        ]
        refresh_work_tile.append(
            statement_from_string(
                f"{work_tile_valid_var} = "
                f"{work_tile_smem}[cutlass.Int32(3)] != cutlass.Int32(0)"
            )
        )

        if cluster_m > 1:
            work_tile_publish: list[ast.stmt] = [
                statement_from_string(
                    f"{sched_pipeline}.producer_acquire({sched_producer_state})"
                ),
                # The shared-loop scheduler bridge remains one-stage: its
                # mailbox is a single 4-Int32 tuple, so the producer arms the
                # consumer-state full mbarrier before the remote stores.
                # Staged mailboxes are only used after the shared loop is
                # omitted in the CLC role-local scheduler path.
                statement_from_string(
                    f"{sched_barrier_ptr} = "
                    f"{sched_pipeline}.producer_get_barrier({sched_consumer_state})"
                ),
                statement_from_string(f"{sched_peer_rank} = cute.arch.lane_idx()"),
                create(
                    ast.If,
                    test=expr_from_string(
                        f"{sched_peer_rank} < cutlass.Int32({cluster_m})"
                    ),
                    body=[
                        statement_from_string(f"{sched_peer_m} = {sched_peer_rank}"),
                        # _cute_store_shared_remote_x4 writes four Int32
                        # values, so each remote async transaction expects
                        # 16 bytes.
                        statement_from_string(
                            "cute.arch.mbarrier_arrive_and_expect_tx("
                            f"{sched_barrier_ptr}, 16, {sched_peer_rank})"
                        ),
                        statement_from_string(
                            f"_cute_store_shared_remote_x4("
                            f"{work_tile_var}.tile_idx[0] + {sched_peer_m}, "
                            f"{work_tile_var}.tile_idx[1], "
                            f"{work_tile_var}.tile_idx[2], "
                            f"(cutlass.Int32(1) if {work_tile_var}.is_valid_tile else cutlass.Int32(0)), "
                            f"smem_ptr={work_tile_smem_ptr}, "
                            f"mbar_ptr={sched_barrier_ptr}, "
                            f"peer_cta_rank_in_cluster={sched_peer_rank})"
                        ),
                    ],
                    orelse=[],
                ),
                statement_from_string(emit_pipeline_advance(sched_producer_state)),
            ]
            work_tile_consume: list[ast.stmt] = [
                statement_from_string(
                    f"{sched_pipeline}.consumer_wait({sched_consumer_state})"
                ),
            ]
            work_tile_release: list[ast.stmt] = [
                statement_from_string(
                    f"{sched_pipeline}.consumer_release({sched_consumer_state})"
                ),
                statement_from_string(emit_pipeline_advance(sched_consumer_state)),
            ]
        else:
            work_tile_publish = self._tcgen05_store_work_tile_statements(
                work_tile_var, work_tile_smem
            )
            work_tile_consume = []
            work_tile_release = []

        return self._Tcgen05PersistentLayout(
            cluster_m=cluster_m,
            cluster_n=self._tcgen05_cluster_n(),
            scheduler_owner_warp=scheduler_owner_warp,
            cluster_scheduler_leader=cluster_scheduler_leader,
            consumer_leader_var=consumer_leader_var,
            scheduler_leader_predicate=scheduler_leader_predicate,
            tile_sched_params_var=tile_sched_params_var,
            tile_sched_var=tile_sched_var,
            work_tile_var=work_tile_var,
            work_tile_smem_ptr=work_tile_smem_ptr,
            work_tile_smem=work_tile_smem,
            work_tile_smem_tensor=work_tile_smem_tensor,
            work_tile_coord_vars=work_tile_coord_vars,
            work_tile_valid_var=work_tile_valid_var,
            linear_pid_expr=linear_pid_expr,
            sched_pipeline_mbars=sched_pipeline_mbars,
            sched_pipeline=sched_pipeline,
            sched_pipeline_producer_group=sched_pipeline_producer_group,
            sched_pipeline_consumer_group=sched_pipeline_consumer_group,
            sched_producer_state=sched_producer_state,
            sched_consumer_state=sched_consumer_state,
            sched_barrier_ptr=sched_barrier_ptr,
            sched_peer_rank=sched_peer_rank,
            sched_peer_m=sched_peer_m,
            refresh_work_tile_stmts=refresh_work_tile,
            work_tile_publish_stmts=work_tile_publish,
            work_tile_consume_stmts=work_tile_consume,
            work_tile_release_stmts=work_tile_release,
        )

    def _build_tcgen05_work_tile_smem_alloc(
        self, layout: _Tcgen05PersistentLayout, *, staged_ok: bool = False
    ) -> list[ast.stmt]:
        """Allocate the per-CTA work-tile SMEM mailbox.

        This stores the work-tile coordinates and validity sentinel, plus
        grouped metadata fields when that scheduler requires them, optionally
        repeated per scheduler stage. Both the cluster_m=2 ONE-CTA bridge path
        and ``ROLE_LOCAL_WITH_SCHEDULER`` use this storage, so the allocation
        is pulled out of
        ``_build_tcgen05_persistent_prelude`` (which is conditionally
        skipped when the residual shared loop is omitted) into its
        own helper that always runs when the work-tile mailbox is
        needed.
        """
        field_count = self._tcgen05_work_tile_mailbox_field_count()
        if self._tcgen05_uses_staged_work_tile_mailbox():
            assert staged_ok, (
                "staged work-tile mailbox requires omitted shared-loop "
                "role-local scheduler codegen"
            )
            plan = self._tcgen05_plan()
            assert plan is not None and (
                plan.is_clc_persistent
                or self._scheduler_family() is SchedulerFamily.GROUPED_MAILBOX
            ), (
                "staged work-tile mailbox is only validated for the CLC "
                "scheduler and the grouped N,M worklist scheduler"
            )
            stage_count = self._tcgen05_sched_stage_count()
            alloc_extent = f"cutlass.Int32({field_count * stage_count})"
            layout_expr = (
                f"cute.make_layout(({field_count}, {stage_count}), "
                f"stride=(1, {field_count}))"
            )
        else:
            alloc_extent = str(field_count)
            layout_expr = f"cute.make_layout(({field_count},), stride=(1,))"
        alloc_stmts = [
            statement_from_string(
                f"{layout.work_tile_smem_ptr} = cute.arch.alloc_smem("
                f"cutlass.Int32, {alloc_extent}, alignment=16)"
            ),
            statement_from_string(
                f"{layout.work_tile_smem_tensor} = cute.make_tensor("
                f"{layout.work_tile_smem_ptr}, {layout_expr})"
            ),
            statement_from_string(
                f"{layout.work_tile_smem} = {layout.work_tile_smem_tensor}"
            ),
        ]
        if staged_ok:
            try:
                pre_rows = DeviceFunction.current().cute_state.tcgen05.grouped_pre_rows
            except NoCurrentFunction:
                pre_rows = None
            if pre_rows is not None:
                alloc_stmts.append(
                    statement_from_string(
                        f"{pre_rows.rows_ptr} = cute.arch.alloc_smem("
                        f"cutlass.Int32, "
                        f"cutlass.Int32({pre_rows.cta_rows * pre_rows.sched_stage_count}), "
                        "alignment=16)"
                    )
                )
        return alloc_stmts

    def _build_tcgen05_persistent_prelude(
        self, layout: _Tcgen05PersistentLayout
    ) -> list[ast.stmt]:
        """Pre-loop init: allocate SMEM, set up the tile scheduler, fetch
        the initial work tile, and publish/consume it so every warp sees
        a coherent first tile.
        """
        prelude: list[ast.stmt] = [
            statement_from_string(
                f"{layout.tile_sched_params_var} = cutlass.utils.PersistentTileSchedulerParams("
                f"{self._tcgen05_persistent_tile_sched_params_args(cluster_m=layout.cluster_m, cluster_n=layout.cluster_n)})"
            ),
            statement_from_string(
                f"{layout.tile_sched_var} = cutlass.utils.StaticPersistentTileScheduler.create("
                f"{layout.tile_sched_params_var}, cute.arch.block_idx(), cute.arch.grid_dim())"
            ),
            *self._build_tcgen05_work_tile_smem_alloc(layout),
        ]
        if layout.cluster_m > 1:
            prelude.extend(
                [
                    statement_from_string(
                        f"{layout.sched_pipeline_mbars} = cute.arch.alloc_smem(cutlass.Int64, cutlass.Int32(2))"
                    ),
                    # Only the scheduler leader CTA publishes each remote
                    # work tile, so every peer full barrier receives one
                    # arrive-and-expect-tx, not one arrival per cluster CTA.
                    statement_from_string(
                        f"{layout.sched_pipeline_producer_group} = cutlass.pipeline.CooperativeGroup("
                        "cutlass.pipeline.Agent.Thread, 1)"
                    ),
                    statement_from_string(
                        f"{layout.sched_pipeline_consumer_group} = cutlass.pipeline.CooperativeGroup("
                        f"cutlass.pipeline.Agent.Thread, {layout.cluster_m})"
                    ),
                    statement_from_string(
                        f"{layout.sched_pipeline} = cutlass.pipeline.PipelineAsync.create("
                        "num_stages=1, "
                        f"producer_group={layout.sched_pipeline_producer_group}, "
                        f"consumer_group={layout.sched_pipeline_consumer_group}, "
                        f"barrier_storage={layout.sched_pipeline_mbars}, "
                        "consumer_mask=cutlass.Int32(0), "
                        "defer_sync=True)"
                    ),
                    statement_from_string(
                        f"{layout.sched_producer_state} = cutlass.pipeline.make_pipeline_state("
                        "cutlass.pipeline.PipelineUserType.Producer, 1)"
                    ),
                    statement_from_string(
                        f"{layout.sched_consumer_state} = cutlass.pipeline.make_pipeline_state("
                        "cutlass.pipeline.PipelineUserType.Consumer, 1)"
                    ),
                    statement_from_string(
                        f"{layout.consumer_leader_var} = "
                        "cute.arch.make_warp_uniform(cute.arch.warp_idx()) == cutlass.Int32(0) "
                        "and cute.arch.lane_idx() == cutlass.Int32(0)"
                    ),
                    # ``PipelineAsync.create(..., defer_sync=True)`` initializes
                    # the mailbox mbarriers on each CTA's warp 0.  The cluster
                    # leader's scheduler warp can publish to a peer CTA
                    # immediately below, so a CTA-local sync is insufficient:
                    # every peer must finish its local mbarrier initialization
                    # before any remote arrive-and-expect-tx.  The main MMA
                    # pipelines perform their own later rendezvous after their
                    # setup; this earlier one protects the PID mailbox alone.
                    statement_from_string(
                        "cutlass.pipeline.pipeline_init_arrive("
                        "cluster_shape_mn=cute.make_layout("
                        f"({layout.cluster_m}, {layout.cluster_n}, 1)), "
                        "is_relaxed=True)"
                    ),
                    statement_from_string(
                        "cutlass.pipeline.pipeline_init_wait("
                        "cluster_shape_mn=cute.make_layout("
                        f"({layout.cluster_m}, {layout.cluster_n}, 1)))"
                    ),
                ]
            )
        else:
            prelude.append(
                statement_from_string(f"{layout.consumer_leader_var} = False")
            )
        prelude.append(
            self._tcgen05_scheduler_if(
                layout.scheduler_leader_predicate,
                [
                    statement_from_string(
                        f"{layout.work_tile_var} = {layout.tile_sched_var}.initial_work_tile_info()"
                    ),
                    *self._tcgen05_skip_padding_work(
                        layout.tile_sched_var, layout.work_tile_var
                    ),
                    *layout.work_tile_publish_stmts,
                ],
            )
        )
        if layout.cluster_m > 1:
            prelude.append(
                self._tcgen05_scheduler_if(
                    layout.consumer_leader_var,
                    list(layout.work_tile_consume_stmts),
                )
            )
        prelude.append(statement_from_string("cute.arch.sync_threads()"))
        if layout.cluster_m > 1:
            # Only the elected thread waits on the remote transaction, but
            # every mailbox reader crosses the async/shared proxy boundary.
            prelude.append(statement_from_string("cute.arch.fence_view_async_shared()"))
        prelude.extend(layout.refresh_work_tile_stmts)
        if layout.cluster_m > 1:
            # There is one release per CTA. Finish all readers, including the
            # terminal valid flag, before that arrival permits stage reuse.
            prelude.extend(
                [
                    statement_from_string("cute.arch.sync_threads()"),
                    self._tcgen05_scheduler_if(
                        layout.consumer_leader_var,
                        list(layout.work_tile_release_stmts),
                    ),
                ]
            )
        return prelude

    def _emit_role_block_stmts(
        self, role_block: Tcgen05PersistentProgramIDs._PersistentRoleBlock
    ) -> list[ast.stmt]:
        """Emit a role block's statements, gated on its role predicate.

        Shared blocks (``role_predicate is None``) emit naked
        statements -- there is no per-warp gating, every warp runs them.
        Role-gated blocks wrap their statements in ``if {predicate}:``
        so only the matching warps execute the body. An empty
        non-shared block emits nothing (no degenerate ``if {}:``).
        """
        if not role_block.stmts:
            return []
        if role_block.role_predicate is None:
            return list(role_block.stmts)
        return [
            create(
                ast.If,
                test=expr_from_string(role_block.role_predicate),
                body=list(role_block.stmts),
                orelse=[],
            )
        ]

    def _build_tcgen05_persistent_tile_body(
        self,
        layout: _Tcgen05PersistentLayout,
        role_blocks: list[Tcgen05PersistentProgramIDs._PersistentRoleBlock],
        *,
        emit_block_wide_sync: bool = True,
    ) -> list[ast.stmt]:
        """Per-tile body inside the single shared ``while``: run the
        user's kernel body (split into warp-role blocks), then advance
        the scheduler and refresh the published work tile so the next
        iteration sees the updated state.

        Role blocks are emitted in the order returned by
        ``_collect_tcgen05_role_blocks``, which preserves the original
        emit order of the per-tile body. TMA-load role blocks become
        ``if {tma_warp_predicate}: ...`` wrappers in place of the
        original tagged statements; shared blocks emit naked
        statements. The defines-before-uses invariant from the
        pre-split body carries through, so single-tile correctness is
        unchanged. Multi-tile remains gated by the host-side guard when
        this shared-only shape is used for the legacy non-role-local path.
        Static full-tile role-local kernels use sibling role-local loops
        and lift that guard only for validated ``cluster_m == 1`` configs.

        ``emit_block_wide_sync`` controls the per-tile
        ``cute.arch.sync_threads()`` (a CTA-wide barrier). The default
        ``True`` is correct for the current mainloop-role-local
        intermediate because every warp still enters this shared
        ``while`` after any role-local mainloop work. Passing ``False``
        is reserved for the later fully role-local shape where no
        role-local warp reaches the shared loop and the remaining work
        has a replacement non-CTA synchronization scheme. The clustered
        mailbox bridge requires CTA-wide read completion and rejects this
        option until such a replacement protocol is implemented.

        See :meth:`_build_tcgen05_persistent_tile_body_role_local` for
        the role-local-while consumer that lifts non-shared role blocks
        into sibling ``while`` loops.
        """
        if layout.cluster_m > 1 and not emit_block_wide_sync:
            raise exc.InvalidConfig(
                "Clustered scheduler mailbox refresh requires CTA-wide synchronization"
            )
        body: list[ast.stmt] = [
            statement_from_string(f"{self.virtual_pid_var} = {layout.linear_pid_expr}"),
        ]
        for role_block in role_blocks:
            body.extend(self._emit_role_block_stmts(role_block))
        body.append(
            self._tcgen05_scheduler_if(
                layout.scheduler_leader_predicate,
                [
                    statement_from_string(
                        f"{layout.tile_sched_var}.advance_to_next_work()"
                    ),
                    statement_from_string(
                        f"{layout.work_tile_var} = {layout.tile_sched_var}.get_current_work()"
                    ),
                    *self._tcgen05_skip_padding_work(
                        layout.tile_sched_var, layout.work_tile_var
                    ),
                    *layout.work_tile_publish_stmts,
                ],
            )
        )
        if layout.cluster_m > 1:
            body.append(
                self._tcgen05_scheduler_if(
                    layout.consumer_leader_var,
                    list(layout.work_tile_consume_stmts),
                )
            )
        if emit_block_wide_sync:
            body.append(statement_from_string("cute.arch.sync_threads()"))
        if layout.cluster_m > 1:
            body.append(statement_from_string("cute.arch.fence_view_async_shared()"))
        body.extend(layout.refresh_work_tile_stmts)
        if layout.cluster_m > 1:
            body.extend(
                [
                    statement_from_string("cute.arch.sync_threads()"),
                    self._tcgen05_scheduler_if(
                        layout.consumer_leader_var,
                        list(layout.work_tile_release_stmts),
                    ),
                ]
            )
        return body

    def _build_role_local_while(
        self,
        device_function: DeviceFunction,
        layout: _Tcgen05PersistentLayout,
        role_block: Tcgen05PersistentProgramIDs._PersistentRoleBlock,
        scheduler_var_prefix: str,
        dependency_stmts: list[ast.stmt] | None = None,
        role_prelude_stmts: list[ast.stmt] | None = None,
        *,
        emit_pdl_wait: bool = True,
        initialize_tile_counter: bool = True,
        store_aux_per_tile_stmts: list[ast.stmt] | None = None,
        store_aux_predicate: str | None = None,
    ) -> ast.stmt:
        """Build a role-local ``while`` for one extracted role block.

        Each role-local ``while`` carries its own ``StaticPersistentTileScheduler``
        instance constructed with the same cluster shape as the shared
        scheduler (``(layout.cluster_m, 1, 1)``) so the role-local
        scheduler iterates exactly the same tile sequence in the same
        order. The role-local loop body runs the role's statements once
        per tile, advances its own scheduler, and refreshes its own
        work-tile state.

        Cross-role producer-consumer synchronization is via the AB /
        acc pipelines (the existing pipeline barriers carry the data
        dependency); no ``cute.arch.sync_threads()`` is emitted inside
        the role-local loop. The caller decides whether to append a residual
        shared loop after these role-local loops. It is omitted when the
        residual shared body contains only cloned dependency setup and legacy
        barriers that no longer protect shared work.

        The returned statement is the role-local ``while`` itself,
        wrapped in ``if {role_predicate}:`` so only the matching warps
        enter the loop. The caller appends this statement inside the
        persistent kernel's setup list.

        ``scheduler_var_prefix`` selects the prefix for every variable
        name allocated in the role-local while (e.g.
        ``f"{prefix}_tile_sched"``). The caller threads a unique prefix
        per role so two role-local whiles do not collide on the same
        ``DeviceFunction.new_var`` namespace.
        """
        assert role_block.role_predicate is not None, (
            "_build_role_local_while requires a non-shared role block; "
            "shared blocks live in the shared while"
        )

        # The scheduler-warp families reroute the per-role body through the
        # broadcast pipeline: the consumer warp waits on the sched_pipeline,
        # reads the published tile metadata from SMEM, releases the sched
        # stage, then runs its role block; the scheduler warp owns the only
        # tile scheduler.  The grouped families decode their tile from the
        # group-search scheduler, the runtime tile table or the selected
        # mailbox.
        family = self._scheduler_family()
        # The staged-row lookahead (``cute_mma``'s
        # ``tcgen05_partial_output_row_lookahead``) is rendered on the static
        # role-local scheduler below only.
        row_prefetches = (
            device_function.cute_state.tcgen05.epi_row_prefetches
            if role_block.role_predicate == self._tcgen05_epi_role_predicate()
            else []
        )
        assert not row_prefetches or family is SchedulerFamily.STATIC, (
            "the staged-row lookahead needs the static role-local scheduler"
        )
        aux_lookahead = (
            device_function.cute_state.tcgen05.epi_aux_lookahead
            if role_block.role_predicate == self._tcgen05_epi_role_predicate()
            else None
        )
        assert aux_lookahead is None or family in (
            SchedulerFamily.STATIC,
            SchedulerFamily.SCHEDULER_WARP,
            SchedulerFamily.CLC,
        ), (
            "the epilogue-issued aux ring's lookahead needs a static, "
            "scheduler-warp, or CLC role-local scheduler"
        )
        if family.uses_worklist:
            return self._build_grouped_worklist_nm_role_local_while(
                device_function,
                role_block,
                layout=(
                    None if family is SchedulerFamily.GROUPED_RUNTIME_DIRECT else layout
                ),
                scheduler_var_prefix=scheduler_var_prefix,
                dependency_stmts=dependency_stmts,
                role_prelude_stmts=role_prelude_stmts,
                emit_pdl_wait=emit_pdl_wait,
                initialize_tile_counter=initialize_tile_counter,
            )
        clc_direct_multicast = (
            family is SchedulerFamily.CLC
            and device_function.cute_state.tcgen05.clc_direct_multicast
        )
        if not clc_direct_multicast and family in (
            SchedulerFamily.SCHEDULER_WARP,
            SchedulerFamily.CLC,
        ):
            return self._build_role_local_while_with_scheduler(
                device_function,
                layout,
                role_block,
                scheduler_var_prefix=scheduler_var_prefix,
                dependency_stmts=dependency_stmts,
                role_prelude_stmts=role_prelude_stmts,
                emit_pdl_wait=emit_pdl_wait,
                initialize_tile_counter=initialize_tile_counter,
                store_aux_per_tile_stmts=store_aux_per_tile_stmts,
                store_aux_predicate=store_aux_predicate,
                aux_lookahead=aux_lookahead,
            )
        if family is SchedulerFamily.GROUPED_STATIC:
            return self._build_generic_grouped_static_role_local_while(
                device_function,
                role_block,
                scheduler_var_prefix=scheduler_var_prefix,
                dependency_stmts=dependency_stmts,
                role_prelude_stmts=role_prelude_stmts,
                initialize_tile_counter=initialize_tile_counter,
            )
        if family is SchedulerFamily.GROUPED_STATIC_SPECIALIZED:
            return self._build_specialized_grouped_static_role_local_while(
                device_function,
                role_block,
                scheduler_var_prefix=scheduler_var_prefix,
                dependency_stmts=dependency_stmts,
                role_prelude_stmts=role_prelude_stmts,
                initialize_tile_counter=initialize_tile_counter,
            )
        assert family is SchedulerFamily.STATIC or clc_direct_multicast
        assert store_aux_per_tile_stmts is None, (
            "store-warp aux merge requires ROLE_LOCAL_WITH_SCHEDULER"
        )

        # Match the shared scheduler's cluster shape so the role-local
        # scheduler visits the same tile sequence in the same order.
        # The shared scheduler uses (layout.cluster_m, 1, 1); diverging
        # here would re-order tiles and break AB-pipeline ordering
        # between the TMA-load warp and the consumer warps.
        sched_params_var = device_function.new_var(
            f"{scheduler_var_prefix}_tile_sched_params"
        )
        sched = StaticSchedulerHandle(
            device_function.new_var(f"{scheduler_var_prefix}_tile_sched"),
            device_function.new_var(f"{scheduler_var_prefix}_work_tile"),
        )

        prelude: list[ast.stmt] = []
        materialized_pdl = bool(
            device_function.config.get("tcgen05_materialized_pdl", False)
        )
        tma_load_role = (
            role_block.role_predicate == self._tcgen05_tma_load_role_predicate()
            and not device_function.cute_state.tcgen05.pdl_wait_in_prefetch
            # The role waits per tile, ahead of its first stage and after the
            # tile's address math (``cute_mma``), not in its prelude.
            and not device_function.cute_state.tcgen05.tma_role_wait_per_tile
        )
        # Direct-multicast CLC always launches with ``use_pdl=True`` and hands
        # Tile 0 to the epilogue without a scheduler handshake, so its epilogue
        # role always emits a prelude wait even when ``cute_pdl=False``.
        # ``cute_pdl`` (``cute_mma``'s ``tcgen05_pdl_launch``): the TMA-load
        # warp waits before its first load and the epilogue warps before
        # their first auxiliary load; every other global access follows one
        # of those waits through the pipelines.  (The two-CTA TMA role waits
        # below regardless; the epilogue-role wait is new for it.)  Kernel
        # shapes whose reads this does not cover get an entry wait from
        # ``passes.pdl.pdl_applies`` instead.
        general_pdl = (
            device_function.config.get("cute_pdl") is True
            and not materialized_pdl
            and cute_env_state(CompileEnvironment.current()).fission_plan is None
            and (
                tma_load_role
                or role_block.role_predicate == self._tcgen05_epi_role_predicate()
            )
        )
        if emit_pdl_wait and (
            (
                self._tcgen05_is_two_cta()
                and (
                    tma_load_role
                    or (
                        clc_direct_multicast
                        and role_block.role_predicate
                        == self._tcgen05_epi_role_predicate()
                    )
                    or materialized_pdl
                    and device_function.config.get("tcgen05_epilogue_fanout")
                    == "shared"
                    and role_block.role_predicate == self._tcgen05_epi_role_predicate()
                )
            )
            # The one-CTA family waits only when a materialized producer is
            # launched ahead of it (or ``cute_pdl`` asks for the dependent
            # launch), so its plain generated code is unchanged.
            or (materialized_pdl and tma_load_role)
            or general_pdl
        ):
            # PDL parity with Quack/CUTLASS: TMA producers wait before
            # touching scheduler state or issuing global-memory TMA work.
            prelude.append(statement_from_string("cute.arch.griddepcontrol_wait()"))
        prelude.append(
            persistent_tile_scheduler_params_stmt(
                sched_params_var,
                self._tcgen05_persistent_tile_sched_params_args(
                    cluster_m=layout.cluster_m, cluster_n=layout.cluster_n
                ),
            )
        )
        prelude.extend(sched.create_static_stmts(sched_params_var))
        prelude_wait = device_function.cute_state.tcgen05.tma_role_prelude_wait
        if (
            prelude_wait is not None
            and role_block.role_predicate == self._tcgen05_tma_load_role_predicate()
        ):
            # The hoisted TMA-load role joins the cluster rendezvous here,
            # after its scheduler setup and ahead of its first mbarrier / TMA
            # operation (``cute_mma`` ``tcgen05_hoist_row_union_tma_role``).
            # Its once-per-CTA TMA partitions (the role prelude) run first:
            # pure address math that overlaps the other warps' barrier inits
            # and the peer CTAs' arrival instead of following the join.  The
            # paired profile's startup prefill (TMA issues) is never part of
            # this prelude: it must follow the rendezvous.
            assert device_function.cute_state.tcgen05.ab_startup_prefill is None, (
                "the AB startup prefill cannot be hoisted ahead of the cluster join"
            )
            prelude.extend(role_prelude_stmts or ())
            role_prelude_stmts = None
            prelude.append(statement_from_string(prelude_wait))
        tile_counter = self._finish_role_local_prelude(
            device_function,
            role_block,
            prelude,
            role_prelude_stmts=role_prelude_stmts,
            initialize_tile_counter=initialize_tile_counter,
        )

        # Per-iteration refresh of role-local work-tile coordinates.
        # The role block's statements reference ``self.virtual_pid_var``
        # transitively (through PID decomposition), so before running
        # the role block we bind virtual_pid_var to the linearized
        # coordinate of THIS role-local work tile. The role-local
        # scheduler shares its cluster shape with the shared scheduler,
        # so the two iterate the same tiles in the same order and the
        # role-local virtual_pid_var matches the shared one tile-by-tile.
        axes = self._tcgen05_scheduler_axes(cluster_n=layout.cluster_n)

        def linear_pid_expr_for(work: str) -> str:
            return self._tcgen05_linear_virtual_pid_from_coords_expr(
                [f"{work}.tile_idx[{axes.index(i)}]" for i in range(len(axes))],
                pair_axis=axes[0],
                count_dtype=self.grouped_count_dtype(self.l2_group_size),
            )

        per_tile_body: list[ast.stmt] = [
            statement_from_string(
                f"{self.virtual_pid_var} = {linear_pid_expr_for(sched.work_tile_var)}"
            ),
            # A persistent split: the unit's split index and K range, which
            # the role's K loop and the epilogue's exchange read.
            *self._tcgen05_persistent_split_k_stmts(
                f"{sched.work_tile_var}.tile_idx[2]"
            ),
            *(dependency_stmts or ()),
            *role_block.stmts,
            *tile_counter.increment_stmts(),
        ]
        side_prefetch = device_function.cute_state.tcgen05.side_operand_l2_prefetch
        if (
            side_prefetch is not None
            and role_block.role_predicate == self._tcgen05_tma_load_role_predicate()
        ):
            prefetch_stmt, prefetch_warp, prefetch_pending = side_prefetch
            device_function.cute_state.tcgen05.side_operand_l2_prefetch_block = (
                self._tcgen05_side_l2_prefetch_block(
                    device_function,
                    prefetch_stmt,
                    prefetch_warp,
                    pending=prefetch_pending,
                    sched_params_args=self._tcgen05_persistent_tile_sched_params_args(
                        cluster_m=layout.cluster_m, cluster_n=layout.cluster_n
                    ),
                    scheduler_var_prefix=scheduler_var_prefix,
                    dependency_stmts=dependency_stmts or [],
                    linear_pid_expr_for=linear_pid_expr_for,
                )
            )
            # Consumed: the one TMA-load role block renders it.
            device_function.cute_state.tcgen05.side_operand_l2_prefetch = None
        lookahead_per_tile: list[ast.stmt] = []
        if row_prefetches:
            plan = self._tcgen05_plan()
            assert plan is not None and not plan.one_shot_role_scheduler
            assert tile_counter.var is not None and tile_counter.increment_per_tile
            lookahead_prelude, lookahead_per_tile = self._tcgen05_row_lookahead_stmts(
                device_function,
                row_prefetches,
                sched_params_var=sched_params_var,
                scheduler_var_prefix=scheduler_var_prefix,
                dependency_stmts=dependency_stmts or [],
                linear_pid_expr_for=linear_pid_expr_for,
            )
            prelude.extend(lookahead_prelude)
            # Consumed: the copies exist once, and a loop built any other way
            # leaves them behind for the check after the role loops.
            device_function.cute_state.tcgen05.epi_row_prefetches = []
        if aux_lookahead is not None:
            plan = self._tcgen05_plan()
            assert plan is not None and not plan.one_shot_role_scheduler
            aux_prelude, aux_per_tile = self._tcgen05_aux_lookahead_stmts(
                device_function,
                aux_lookahead,
                sched_params_var=sched_params_var,
                scheduler_var_prefix=scheduler_var_prefix,
                dependency_stmts=dependency_stmts or [],
                linear_pid_expr_for=linear_pid_expr_for,
            )
            prelude.extend(aux_prelude)
            lookahead_per_tile = [*aux_per_tile, *lookahead_per_tile]
            # Behind the tile's body (logical tiles only): the next tile's
            # first ring stages are in flight when it is a logical tile.
            per_tile_body.append(
                statement_from_string(f"{aux_lookahead.issued} = {aux_lookahead.valid}")
            )
            # Consumed, as the staged rows are.
            device_function.cute_state.tcgen05.epi_aux_lookahead = None
        last_tile_next_work = (
            device_function.cute_state.tcgen05.epi_last_tile_next_work
            if role_block.role_predicate == self._tcgen05_epi_role_predicate()
            else ""
        )
        if last_tile_next_work:
            # The store stages the CTA's last tile at once in the drained A
            # ring (``cute_mma``'s ``tcgen05_last_tile_staging``): a second
            # scheduler one step ahead names the role's next work tile, and
            # the tile is the last when that one is not valid. It steps on
            # every scheduler step, padding slots included, so a padding slot
            # after the last logical tile only keeps the C-ring loop there.
            #
            #     tcgen05_role_local_2_next_sched = StaticPersistentTileScheduler.create(...)
            #     tcgen05_role_local_2_next_sched.advance_to_next_work()
            #     while tcgen05_role_local_2_work_tile.is_valid_tile:
            #         tcgen05_epi_next_work = tcgen05_role_local_2_next_sched.get_current_work()
            #         tcgen05_role_local_2_next_sched.advance_to_next_work()
            #         ...  # if not tcgen05_epi_next_work.is_valid_tile: <stage at once>
            next_sched = device_function.new_var(f"{scheduler_var_prefix}_next_sched")
            prelude.extend(
                [
                    statement_from_string(
                        f"{next_sched} = "
                        f"{StaticSchedulerHandle.static_create_expr(sched_params_var)}"
                    ),
                    statement_from_string(f"{next_sched}.advance_to_next_work()"),
                ]
            )
            lookahead_per_tile = [
                statement_from_string(
                    f"{last_tile_next_work} = {next_sched}.get_current_work()"
                ),
                statement_from_string(f"{next_sched}.advance_to_next_work()"),
                *lookahead_per_tile,
            ]
            # Consumed: one epilogue role binds it.
            device_function.cute_state.tcgen05.epi_last_tile_next_work = ""
        if clc_direct_multicast:
            sched_plan = self._tcgen05_sched_pipeline_plan()
            assert sched_plan is not None and sched_plan.clc_multicast
            clc_pipeline = sched_plan.pipeline
            clc_consumer_state = sched_plan.consumer_state
            clc_response_ptr = sched_plan.clc_response_smem_ptr
            valid_var = device_function.new_var(f"{scheduler_var_prefix}_clc_valid")
            tile_coord_vars = [
                device_function.new_var(f"{scheduler_var_prefix}_tile_{axis_idx}")
                for axis_idx in range(len(axes))
            ]
            uses_tile_coords = any(
                self.virtual_pid_var in _stmt_name_uses(stmt)[0]
                for stmt in (*(dependency_stmts or ()), *role_block.stmts)
            )
            if uses_tile_coords:
                for axis_idx, coord_var in enumerate(tile_coord_vars):
                    prelude.append(
                        statement_from_string(
                            f"{coord_var} = {sched.work_tile_var}.tile_idx[{axes.index(axis_idx)}]"
                        )
                    )
            prelude.append(
                statement_from_string(
                    f"{valid_var} = cutlass.Int32(1) "
                    f"if {sched.work_tile_var}.is_valid_tile else cutlass.Int32(0)"
                )
            )
            clc_linear_pid = self._tcgen05_linear_virtual_pid_from_coords_expr(
                tile_coord_vars,
                pair_axis=axes[0],
                count_dtype=self.grouped_count_dtype(self.l2_group_size),
            )
            clc_body: list[ast.stmt] = [
                *(
                    [
                        statement_from_string(
                            f"{self.virtual_pid_var} = {clc_linear_pid}"
                        )
                    ]
                    if uses_tile_coords
                    else []
                ),
                *(dependency_stmts or ()),
                *role_block.stmts,
                *tile_counter.increment_stmts(),
            ]
            bidx_var = device_function.new_var(f"{scheduler_var_prefix}_clc_bidx")
            bidy_var = device_function.new_var(f"{scheduler_var_prefix}_clc_bidy")
            bidz_var = device_function.new_var(f"{scheduler_var_prefix}_clc_bidz")
            clc_item_tail: list[ast.stmt] = [
                statement_from_string(
                    f"{clc_pipeline}.consumer_wait({clc_consumer_state})"
                ),
                statement_from_string(
                    f"({bidx_var}, {bidy_var}, {bidz_var}, {valid_var}) = "
                    f"cute.arch.clc_response({clc_response_ptr} + {clc_consumer_state}.index)"
                ),
                statement_from_string("cute.arch.fence_view_async_shared()"),
                statement_from_string("cute.arch.sync_warp()"),
                statement_from_string(
                    "with cute.arch.elect_one():\n"
                    f"    {clc_pipeline}.consumer_release({clc_consumer_state})"
                ),
                statement_from_string(emit_pipeline_advance(clc_consumer_state)),
            ]
            if uses_tile_coords:
                next_wt_var = device_function.new_var(
                    f"{scheduler_var_prefix}_clc_next_work"
                )
                decode_body: list[ast.stmt] = [
                    statement_from_string(
                        f"{sched.sched_var}._current_work_linear_idx = {bidz_var}"
                    ),
                ]
                fb_var = device_function.cute_state.tcgen05.fallback_cluster_var
                if fb_var is not None:
                    decode_body.append(
                        create(
                            ast.If,
                            test=expr_from_string(fb_var),
                            body=[
                                statement_from_string(
                                    f"{sched.sched_var}.cta_id_in_cluster = ("
                                    "cute.arch.make_warp_uniform("
                                    f"cute.arch.block_idx_in_cluster()) % cutlass.Int32({layout.cluster_m}), "
                                    f"{bidy_var} % cutlass.Int32({layout.cluster_n}), "
                                    "cutlass.Int32(0))"
                                )
                            ],
                            orelse=[],
                        )
                    )
                decode_body.append(
                    statement_from_string(
                        f"{next_wt_var} = {sched.sched_var}.get_current_work()"
                    )
                )
                for axis_idx, coord_var in enumerate(tile_coord_vars):
                    decode_body.append(
                        statement_from_string(
                            f"{coord_var} = {next_wt_var}.tile_idx[{axes.index(axis_idx)}]"
                        )
                    )
                clc_item_tail.append(
                    create(
                        ast.If,
                        test=expr_from_string(f"{valid_var} != cutlass.Int32(0)"),
                        body=decode_body,
                        orelse=[],
                    )
                )
            clc_role_tail: list[ast.stmt] = (
                [statement_from_string("cute.arch.griddepcontrol_launch_dependents()")]
                if role_block.role_predicate == self._tcgen05_tma_load_role_predicate()
                and device_function.cute_state.tcgen05.pdl_clc_after_tma_release
                else []
            )
            return RoleItemLoop(
                role_block.role_predicate,
                prelude,
                f"{valid_var} != cutlass.Int32(0)",
                body=clc_body,
                item_tail=clc_item_tail,
                tail=clc_role_tail,
            ).build()
        if (plan := self._tcgen05_plan()) is not None and plan.one_shot_role_scheduler:
            assert not last_tile_next_work
            return RoleItemLoop(
                role_block.role_predicate, prelude, body=per_tile_body
            ).build()
        return RoleItemLoop(
            role_block.role_predicate,
            prelude,
            sched.loop_test,
            body=[
                # The next tile's row copies go out ahead of this tile's
                # wait, on every scheduler step (padding slots included) so
                # the lookahead stays one step ahead.
                *lookahead_per_tile,
                *self._tcgen05_guard_logical_work(sched.work_tile_var, per_tile_body),
            ],
            item_tail=sched.advance_stmts(),
        ).build()

    def _tcgen05_side_l2_prefetch_block(
        self,
        device_function: DeviceFunction,
        prefetch: ast.stmt,
        warp: int,
        *,
        pending: str,
        sched_params_args: str,
        scheduler_var_prefix: str,
        dependency_stmts: list[ast.stmt],
        linear_pid_expr_for: Callable[[str], str],
    ) -> ast.stmt:
        """A one-tile CTA's operand L2 prefetch, issued by epilogue warp
        ``warp`` under tile coordinates of its own while ``pending`` holds
        (the launch's dependency has not released: ``cute_mma``'s
        ``tcgen05_side_l2_prefetch_warp``).

        ``prefetch`` reads the tile's offsets (``cute_mma``'s
        ``_build_operand_l2_prefetch``), which the TMA-load role binds for
        itself. The block gives the epilogue warp a scheduler of the role's
        parameters, the CTA's one work tile and a renamed copy of the part
        of the PID decomposition the prefetch reads. bf16 8x256x256x512
        (``broadcast_matmul``) on 128x64 pairs, epilogue warp 3 (``pf``
        abbreviates ``tcgen05_role_local_0_l2_pf``)::

            if cute.arch.make_warp_uniform(cute.arch.warp_idx()) == cutlass.Int32(3):
                if not cute.arch.mbarrier_test_wait(
                    tcgen05_l2_warm_release, cutlass.Int32(0)
                ):
                    pf_tile_sched_params = cutlass.utils.PersistentTileSchedulerParams(...)
                    pf_tile_sched = cutlass.utils.StaticPersistentTileScheduler.create(
                        pf_tile_sched_params, cute.arch.block_idx(), cute.arch.grid_dim())
                    pf_work_tile = pf_tile_sched.initial_work_tile_info()
                    virtual_pid_l2_pf = <pf_work_tile's linear pid>
                    pid_0_l2_pf = virtual_pid_l2_pf & cutlass.Int32(15)
                    pid_1_l2_pf = virtual_pid_l2_pf >> cutlass.Int32(4)
                    tile_offset_0_l2_pf = pid_0_l2_pf * _BLOCK_SIZE_0
                    tile_offset_1_l2_pf = pid_1_l2_pf * _BLOCK_SIZE_1
                    if True:
                        tcgen05_l2_pf_rank = ...
                        ...  # the prefetch over tile_offset_0_l2_pf / tile_offset_1_l2_pf,
                        ...  # each batch of lines behind the same test

        The names are the block's own: the warp binds the tile's offsets
        again in its epilogue role block, behind that role's
        dependent-launch wait. Behind a kernel that released its dependents
        before the block (the test fails) the warp binds nothing.
        """
        prefix = f"{scheduler_var_prefix}_l2_pf"
        sched_params_var = device_function.new_var(f"{prefix}_tile_sched_params")
        sched = StaticSchedulerHandle(
            device_function.new_var(f"{prefix}_tile_sched"),
            device_function.new_var(f"{prefix}_work_tile"),
        )
        selected = self._role_local_dependency_stmts(dependency_stmts, [prefetch])
        mapping = {
            self.virtual_pid_var: device_function.new_var(
                f"{self.virtual_pid_var}_l2_pf"
            )
        }
        for stmt in selected:
            mapping.update(
                {
                    name: device_function.new_var(f"{name}_l2_pf")
                    for name in _stmt_name_uses(stmt)[1]
                }
            )
        plan = self._tcgen05_plan()
        assert plan is not None
        unbound = [
            name
            for name in plan.output_offsets or ()
            if name in _stmt_name_uses(prefetch)[0] and name not in mapping
        ]
        assert not unbound, (
            "the epilogue warp's operand L2 prefetch reads tile offsets the "
            f"TMA-load role's dependencies do not bind: {unbound}"
        )
        return self._tcgen05_scheduler_if(
            "cute.arch.make_warp_uniform(cute.arch.warp_idx()) "
            f"== cutlass.Int32({warp})",
            [
                self._tcgen05_scheduler_if(
                    pending,
                    [
                        persistent_tile_scheduler_params_stmt(
                            sched_params_var, sched_params_args
                        ),
                        *sched.create_static_stmts(sched_params_var),
                        statement_from_string(
                            f"{mapping[self.virtual_pid_var]} = "
                            f"{linear_pid_expr_for(sched.work_tile_var)}"
                        ),
                        *(ast_rename(_clone_stmt(stmt), mapping) for stmt in selected),
                        ast_rename(_clone_stmt(prefetch), mapping),
                    ],
                )
            ],
        )

    def _tcgen05_row_lookahead_stmts(
        self,
        device_function: DeviceFunction,
        prefetches: list[Tcgen05EpiRowPrefetch],
        *,
        sched_params_var: str,
        scheduler_var_prefix: str,
        dependency_stmts: list[ast.stmt],
        linear_pid_expr_for: Callable[[str], str],
    ) -> tuple[list[ast.stmt], list[ast.stmt]]:
        """Issue the epilogue's staged-row copies one tile ahead.

        A second scheduler walks one step ahead of the role's own; the
        lookahead tile's coordinates come from a renamed copy of the part of
        the PID decomposition the copies read. Generated for the epilogue
        role of ``bias_mm_into`` on 256x256 pairs (``la`` abbreviates
        ``<scheduler_var_prefix>_row_lookahead``)::

            la_sched = cutlass.utils.StaticPersistentTileScheduler.create(...)
            la_work = la_sched.initial_work_tile_info()
            la_count = cutlass.Int32(0)
            if la_work.is_valid_tile:  # and not a padding slot
                virtual_pid_row_lookahead_first = <la_work's linear pid>
                inner_2d_pid_row_lookahead_first = virtual_pid_row_lookahead_first
                pid_1_row_lookahead_first = ...
                tile_offset_1_row_lookahead_first = pid_1_row_lookahead_first * _BLOCK_SIZE_1
                <cp.async: bias at tile_offset_1_row_lookahead_first -> row[la_count % 2]>
                la_count = la_count + cutlass.Int32(1)
            cute.arch.cp_async_commit_group()
            la_sched.advance_to_next_work()
            while <role work tile>.is_valid_tile:
                la_work = la_sched.get_current_work()
                if la_work.is_valid_tile:
                    ...  # the next tile's copy, as above (suffix _row_lookahead)
                cute.arch.cp_async_commit_group()
                la_sched.advance_to_next_work()
                virtual_pid = ...  # this tile (behind the padding guard, if any)
                ...
                cute.arch.cp_async_wait_group(1)
                tcgen05_epilog_sync_barrier.arrive_and_wait()
                ...  # subtiles read row[tcgen05_tma_store_role_tile % 2]

        Required for correctness:

        - Two slots: with one, the next tile's copy overwrites the row this
          tile's subtiles still read (2048x3000x128 + bias: max error 4.9).
          Two suffice because tile ``j + 1``'s copy reuses the slot tile
          ``j - 1`` read, and tile ``j - 1``'s last subtile ends behind the
          epilogue barriers around its C-buffer copy and TMA store, after its
          row reads; an epilogue body without those barriers needs a third.
        - The lookahead skips the scheduler's padding slots as the role does:
          a tile's slot is its logical ordinal (``la_count`` here, the role's
          tile counter there). 4096x3000x128 + bias at swizzle 8, where a
          pair meets a padding slot before its next tile: 5% of the outputs
          wrong without the skip.
        - One group per step, empty or not: ``wait_group 1`` counts groups,
          so on the role's last tile, with no newer group committed, it would
          return with that tile's own copy in flight (a race the one-tile
          lead hides in practice, not a measured failure).

        Copying the row at the top of its own tile instead and waiting before
        the first subtile leaves the copy's latency on every tile:
        4096x30000x128 + bias, 0.92 of the ATen GEMM, against 1.04 one tile
        ahead (0.91 for the synchronous copy).
        """
        sched = device_function.new_var(f"{scheduler_var_prefix}_row_lookahead_sched")
        work = device_function.new_var(f"{scheduler_var_prefix}_row_lookahead_work")
        count = device_function.new_var(f"{scheduler_var_prefix}_row_lookahead_count")
        selected = self._role_local_dependency_stmts(
            dependency_stmts,
            [
                statement_from_string(coordinate)
                for prefetch in prefetches
                for coordinate in prefetch.coordinates
            ],
        )
        padding = self._tcgen05_work_tile_padding_predicate(work)
        logical = f"{work}.is_valid_tile" + (f" and ({padding})" if padding else "")

        def step(suffix: str) -> list[ast.stmt]:
            mapping = {
                self.virtual_pid_var: device_function.new_var(
                    f"{self.virtual_pid_var}_{suffix}"
                )
            }
            for stmt in selected:
                mapping.update(
                    {
                        name: device_function.new_var(f"{name}_{suffix}")
                        for name in _stmt_name_uses(stmt)[1]
                    }
                )

            def translate(expr: str) -> str:
                return ast.unparse(ast_rename(ast.parse(expr, mode="eval"), mapping))

            issue = "\n".join(
                prefetch.issue(
                    translate,
                    f"{count} % cutlass.Int32({TCGEN05_ROW_LOOKAHEAD_SLOTS})",
                    suffix,
                )
                for prefetch in prefetches
            )
            body: list[ast.stmt] = [
                statement_from_string(
                    f"{mapping[self.virtual_pid_var]} = {linear_pid_expr_for(work)}"
                ),
                *(ast_rename(_clone_stmt(stmt), mapping) for stmt in selected),
                *ast.parse(issue).body,
                statement_from_string(f"{count} = {count} + cutlass.Int32(1)"),
            ]
            return [
                create(ast.If, test=expr_from_string(logical), body=body, orelse=[]),
                statement_from_string("cute.arch.cp_async_commit_group()"),
                statement_from_string(f"{sched}.advance_to_next_work()"),
            ]

        prelude = [
            statement_from_string(
                f"{sched} = {StaticSchedulerHandle.static_create_expr(sched_params_var)}"
            ),
            statement_from_string(f"{work} = {sched}.initial_work_tile_info()"),
            statement_from_string(f"{count} = cutlass.Int32(0)"),
            *step("row_lookahead_first"),
        ]
        per_tile = [
            statement_from_string(f"{work} = {sched}.get_current_work()"),
            *step("row_lookahead"),
        ]
        return prelude, per_tile

    def _tcgen05_aux_lookahead_bind_stmts(
        self,
        device_function: DeviceFunction,
        lookahead: Tcgen05EpiAuxLookahead,
        *,
        dependency_stmts: list[ast.stmt],
        next_linear_pid_expr: str,
    ) -> list[ast.stmt]:
        """Compute renamed next-tile coordinates from ``next_linear_pid_expr``
        and bind the lookahead TMA partitions."""
        selected = self._role_local_dependency_stmts(
            dependency_stmts,
            [statement_from_string(coordinate) for coordinate in lookahead.coordinates],
        )
        mapping = {
            self.virtual_pid_var: device_function.new_var(
                f"{self.virtual_pid_var}_aux_lookahead"
            )
        }
        for stmt in selected:
            mapping.update(
                {
                    name: device_function.new_var(f"{name}_aux_lookahead")
                    for name in _stmt_name_uses(stmt)[1]
                }
            )

        def translate(expr: str) -> str:
            parsed = ast.parse(expr, mode="eval")
            renamed = ast.unparse(ast_rename(parsed, mapping))
            assert renamed != ast.unparse(ast.parse(expr, mode="eval")), (
                f"aux lookahead coordinate {expr!r} was not renamed from "
                "dependency_stmts"
            )
            return renamed

        return [
            statement_from_string(
                f"{mapping[self.virtual_pid_var]} = {next_linear_pid_expr}"
            ),
            *(ast_rename(_clone_stmt(stmt), mapping) for stmt in selected),
            *ast.parse(lookahead.bind(translate)).body,
        ]

    def _tcgen05_aux_lookahead_stmts(
        self,
        device_function: DeviceFunction,
        lookahead: Tcgen05EpiAuxLookahead,
        *,
        sched_params_var: str,
        scheduler_var_prefix: str,
        dependency_stmts: list[ast.stmt],
        linear_pid_expr_for: Callable[[str], str],
    ) -> tuple[list[ast.stmt], list[ast.stmt]]:
        """Name the next tile's partitions of the epilogue-issued aux ring.

        A second scheduler walks one step ahead of the role's own (as the
        staged-row lookahead does); the next tile's coordinates come from a
        renamed copy of the part of the PID decomposition the partitions
        read. Generated for the epilogue role of bf16 16384x768x768 + bias +
        residual on 256x256 pairs (``la`` abbreviates
        ``<scheduler_var_prefix>_aux_lookahead``)::

            la_sched = cutlass.utils.StaticPersistentTileScheduler.create(...)
            la_sched.advance_to_next_work()
            tcgen05_aux_next_issued = cutlass.Boolean(False)
            while <role work tile>.is_valid_tile:
                la_work = la_sched.get_current_work()
                tcgen05_aux_next_valid = la_work.is_valid_tile
                virtual_pid_aux_lookahead = <la_work's linear pid>
                ...  # pid_0 / tile_offset_0 / ... of that tile, renamed
                ...  # its TMA partitions (``Tcgen05EpiAuxLookahead.bind``)
                la_sched.advance_to_next_work()
                ...  # this tile; its last refills issue the next tile's
                ...  # first stages when tcgen05_aux_next_valid
                tcgen05_aux_next_issued = tcgen05_aux_next_valid

        The next work tile counts only when the role will run it: a padding
        slot of the scheduler is no logical tile, so the tile after it
        prefetches its own stages. The partitions are computed for an
        invalid next tile too (pointer arithmetic, no access); nothing is
        issued from them then.
        """
        sched = device_function.new_var(f"{scheduler_var_prefix}_aux_lookahead_sched")
        work = device_function.new_var(f"{scheduler_var_prefix}_aux_lookahead_work")
        padding = self._tcgen05_work_tile_padding_predicate(work)
        logical = f"{work}.is_valid_tile" + (f" and ({padding})" if padding else "")
        prelude = [
            statement_from_string(
                f"{sched} = {StaticSchedulerHandle.static_create_expr(sched_params_var)}"
            ),
            statement_from_string(f"{sched}.advance_to_next_work()"),
            statement_from_string(f"{lookahead.issued} = cutlass.Boolean(False)"),
        ]
        per_tile = [
            statement_from_string(f"{work} = {sched}.get_current_work()"),
            statement_from_string(f"{lookahead.valid} = {logical}"),
            *self._tcgen05_aux_lookahead_bind_stmts(
                device_function,
                lookahead,
                dependency_stmts=dependency_stmts,
                next_linear_pid_expr=linear_pid_expr_for(work),
            ),
            statement_from_string(f"{sched}.advance_to_next_work()"),
        ]
        return prelude, per_tile

    def _finish_role_local_prelude(
        self,
        device_function: DeviceFunction,
        role_block: Tcgen05PersistentProgramIDs._PersistentRoleBlock,
        prelude: list[ast.stmt],
        *,
        role_prelude_stmts: list[ast.stmt] | None,
        initialize_tile_counter: bool,
    ) -> _RoleTileCounter:
        tile_counter_var = (
            device_function.cute_state.tcgen05.epi_role_tile_counter_var
            if role_block.role_predicate == self._tcgen05_epi_role_predicate()
            else None
        )
        increment_tile_counter_per_tile = (
            device_function.cute_state.tcgen05.epi_role_tile_counter_increment_per_tile
            if tile_counter_var is not None
            else False
        )
        if tile_counter_var is not None and initialize_tile_counter:
            prelude.append(
                statement_from_string(f"{tile_counter_var} = cutlass.Int32(0)")
            )
        prelude.extend(role_prelude_stmts or ())
        return _RoleTileCounter(tile_counter_var, increment_tile_counter_per_tile)

    def _tcgen05_group_search_scheduler_create_expr(
        self, plan: CuteTcgen05MatmulPlan
    ) -> str:
        """``StaticPersistentGroupTileScheduler`` over the grouped problem
        sizes (the grouped consumers' and the group-search scheduler warp's)."""
        grouped = plan.grouped
        assert grouped is not None
        # The cluster's tile: its pairs side by side along N, or, for an
        # N,M worklist, along the physical M axis its output columns lie on
        # (``cute_mma._tcgen05_physical_cluster_shape``).
        cluster_bm, cluster_bn = (
            (plan.bm, plan.bn * plan.cluster_n)
            if plan.accumulator_view == "mn"
            else (plan.bm * plan.cluster_n, plan.bn)
        )
        return (
            "cutlass.utils.StaticPersistentGroupTileScheduler.create("
            f"{grouped.sched_params}, cute.arch.block_idx(), "
            f"{self._tcgen05_grouped_scheduler_grid_expr()}, "
            f"({cluster_bm}, {cluster_bn}, {plan.bk}), "
            "cutlass.utils.create_initial_search_state(), "
            f"{grouped.count}, {grouped.problem_sizes})"
        )

    @staticmethod
    def _grouped_static_dependency_stmts(
        dependency_stmts: list[ast.stmt] | None,
    ) -> list[ast.stmt]:
        if dependency_stmts is None:
            return []
        grouped_coord_names = {
            "virtual_pid",
            "pid_0",
            "pid_1",
            "tile_offset_0",
            "tile_offset_1",
        }
        filtered: list[ast.stmt] = []
        for stmt in dependency_stmts:
            _reads, writes = _stmt_name_uses(stmt)
            if not (writes & grouped_coord_names):
                filtered.append(stmt)
                continue
            if (
                isinstance(stmt, ast.Assign)
                and len(stmt.targets) == 1
                and isinstance(stmt.targets[0], ast.Name)
                and writes <= grouped_coord_names
            ):
                continue
            raise AssertionError(
                "tcgen05 grouped static scheduler cannot drop mixed coordinate "
                "dependency statement: " + ast.unparse(stmt)
            )
        return filtered

    def _grouped_worklist_nm_valid_store_m_stmts(
        self,
        device_function: DeviceFunction,
    ) -> list[ast.stmt]:
        plan = self._tcgen05_plan()
        assert plan is not None and plan.accumulator_view == "nm"
        grouped = plan.grouped
        assert grouped is not None
        assert grouped.valid_m is not None and grouped.store_m is not None
        grouped_valid_m = grouped.valid_m
        grouped_store_m = grouped.store_m
        grouped_layout = grouped.layout
        grouped_metadata_idx = grouped.metadata_idx
        grouped_cta_tile_idx_m = grouped.cta_tile_idx_m

        def metadata_load_expr(column: int) -> str:
            return (
                f"({grouped_layout}.iterator + "
                f"{grouped_metadata_idx} * "
                f"cutlass.Int32({grouped_layout}.layout.stride[0]) + "
                f"cutlass.Int32({column}) * "
                f"cutlass.Int32({grouped_layout}.layout.stride[1])).load()"
            )

        tile_start_var = device_function.new_var("tcgen05_grouped_selected_tile_start")
        source_tile_m = plan.source_tile_m
        if grouped.device_split_sizes:
            remaining_m = (
                f"max({grouped.problem_m} - {tile_start_var}, cutlass.Int32(0))"
            )
            return [
                statement_from_string(
                    f"{tile_start_var} = {grouped_cta_tile_idx_m} * "
                    f"cutlass.Int32({source_tile_m})"
                ),
                statement_from_string(
                    f"{grouped_valid_m} = min(cutlass.Int32({source_tile_m}), "
                    f"{remaining_m})"
                ),
                statement_from_string(
                    f"{grouped_store_m} = min(cutlass.Int32({source_tile_m}), "
                    f"{remaining_m})"
                ),
            ]
        return [
            statement_from_string(
                f"{tile_start_var} = {grouped_cta_tile_idx_m} * "
                f"cutlass.Int32({source_tile_m})"
            ),
            statement_from_string(
                f"{grouped_valid_m} = min(cutlass.Int32({source_tile_m}), "
                f"max({metadata_load_expr(2)} - {tile_start_var}, cutlass.Int32(0)))"
            ),
            statement_from_string(
                f"{grouped_store_m} = min(cutlass.Int32({source_tile_m}), "
                f"{metadata_load_expr(3)} - {tile_start_var})"
            ),
        ]

    def _build_specialized_grouped_static_role_local_while(
        self,
        device_function: DeviceFunction,
        role_block: Tcgen05PersistentProgramIDs._PersistentRoleBlock,
        *,
        scheduler_var_prefix: str,
        dependency_stmts: list[ast.stmt] | None,
        role_prelude_stmts: list[ast.stmt] | None,
        initialize_tile_counter: bool,
    ) -> ast.stmt:
        """Emit a constant grouped schedule guarded by runtime metadata checks,
        with the generic group-search loop as the fallback of a launch whose
        grid does not cover every group."""
        assert role_block.role_predicate is not None
        plan = self._tcgen05_plan()
        assert plan is not None and plan.grouped is not None
        grouped = plan.grouped
        shapes = grouped.static_problem_shapes
        assert shapes is not None
        assert grouped.real_groups is None
        assert plan.accumulator_view == "mn"
        assert plan.cluster_m == 1 and plan.cluster_n == 1
        assert plan.l2_swizzle_size == 1

        linear_idx = device_function.new_var(
            f"{scheduler_var_prefix}_static_linear_idx"
        )
        local_idx = device_function.new_var(f"{scheduler_var_prefix}_static_local_idx")
        prelude = [
            statement_from_string(
                f"{linear_idx} = cutlass.Int32(cute.arch.block_idx()[2])"
            ),
            statement_from_string(f"{local_idx} = cutlass.Int32(0)"),
        ]
        tile_counter = self._finish_role_local_prelude(
            device_function,
            role_block,
            prelude,
            role_prelude_stmts=role_prelude_stmts,
            initialize_tile_counter=initialize_tile_counter,
        )

        source_tile_m = plan.source_tile_m
        source_tile_n = plan.source_tile_n
        global_m_start = 0
        group_specs: list[tuple[int, int, int, int, int, int, int]] = []
        for metadata_idx, (problem_m, problem_n, problem_k) in enumerate(shapes):
            m_tiles = (problem_m + source_tile_m - 1) // source_tile_m
            n_tiles = (problem_n + source_tile_n - 1) // source_tile_n
            group_specs.append(
                (
                    metadata_idx,
                    problem_m,
                    problem_n,
                    problem_k,
                    m_tiles,
                    n_tiles,
                    global_m_start,
                )
            )
            global_m_start += m_tiles * source_tile_m

        tile_counts = [m_tiles * n_tiles for *_, m_tiles, n_tiles, _ in group_specs]
        # Keep every CTA on one group so dynamic TensorMaps are programmed only
        # once. The device-specific wrapper supplies host-computed quotas, so
        # each CTA only performs the group dispatch and tile-stride loop.
        quota_vars = list(grouped.static_group_quota_args)
        assert len(quota_vars) == len(group_specs)

        group_bodies: list[list[ast.stmt]] = []
        quota_prefix: list[str] = []
        for (
            metadata_idx,
            problem_m,
            problem_n,
            problem_k,
            m_tiles,
            _n_tiles,
            group_m_start,
        ), tile_count, quota in zip(group_specs, tile_counts, quota_vars, strict=True):
            block_offset = " + ".join(quota_prefix)
            local_expr = (
                linear_idx if not block_offset else f"{linear_idx} - ({block_offset})"
            )
            group_prelude = [
                f"{grouped.metadata_idx} = cutlass.Int32({metadata_idx})",
                f"{grouped.group_idx} = cutlass.Int32({metadata_idx})",
                f"{grouped.problem_m} = cutlass.Int32({problem_m})",
                f"{grouped.problem_n} = cutlass.Int32({problem_n})",
                f"{grouped.problem_k} = cutlass.Int32({problem_k})",
                f"{grouped.global_m_start} = cutlass.Int32({group_m_start})",
                f"{local_idx} = {local_expr}",
            ]
            per_tile_body = [
                statement_from_string(
                    f"{grouped.cta_tile_idx_m} = {local_idx} % cutlass.Int32({m_tiles})"
                ),
                statement_from_string(
                    f"{grouped.cta_tile_idx_n} = {local_idx} // "
                    f"cutlass.Int32({m_tiles})"
                ),
                statement_from_string(f"pid_0 = {grouped.cta_tile_idx_m}"),
                statement_from_string(f"pid_1 = {grouped.cta_tile_idx_n}"),
                statement_from_string(
                    f"tile_offset_0 = {grouped.global_m_start} + "
                    f"{grouped.cta_tile_idx_m} * cutlass.Int32({source_tile_m})"
                ),
                statement_from_string(
                    f"tile_offset_1 = {grouped.cta_tile_idx_n} * "
                    f"cutlass.Int32({source_tile_n})"
                ),
                *(
                    _clone_stmt(stmt)
                    for stmt in self._grouped_static_dependency_stmts(dependency_stmts)
                ),
                *(_clone_stmt(stmt) for stmt in role_block.stmts),
                *tile_counter.increment_stmts(),
                statement_from_string(f"{local_idx} = {local_idx} + {quota}"),
            ]
            group_bodies.append(
                [
                    *(statement_from_string(line) for line in group_prelude),
                    create(
                        ast.While,
                        test=expr_from_string(
                            f"{local_idx} < cutlass.Int32({tile_count})"
                        ),
                        body=per_tile_body,
                        orelse=[],
                    ),
                ]
            )
            quota_prefix.append(quota)

        if len(group_bodies) == 1:
            prelude.extend(group_bodies[0])
        else:
            dispatch: list[ast.stmt] = group_bodies[-1]
            for index in range(len(group_bodies) - 2, -1, -1):
                quota_end = " + ".join(quota_vars[: index + 1])
                dispatch = [
                    create(
                        ast.If,
                        test=expr_from_string(f"{linear_idx} < {quota_end}"),
                        body=group_bodies[index],
                        orelse=dispatch,
                    )
                ]
            prelude.extend(dispatch)

        specialized = RoleItemLoop(role_block.role_predicate, prelude).build()
        generic = self._build_generic_grouped_static_role_local_while(
            device_function,
            role_block,
            scheduler_var_prefix=scheduler_var_prefix,
            dependency_stmts=dependency_stmts,
            role_prelude_stmts=(
                [_clone_stmt(stmt) for stmt in role_prelude_stmts]
                if role_prelude_stmts is not None
                else None
            ),
            initialize_tile_counter=initialize_tile_counter,
        )
        return create(
            ast.If,
            test=expr_from_string(
                f"cute.arch.grid_dim()[2] >= cutlass.Int32({len(shapes)})"
            ),
            body=[specialized],
            orelse=[generic],
        )

    def _consume_grouped_a_producer_tail_stmts(
        self,
        device_function: DeviceFunction,
        plan: CuteTcgen05MatmulPlan,
        role_predicate: str,
    ) -> list[ast.stmt]:
        """Consume once-after-loop tail statements for the grouped A-producer role."""
        if not device_function.cute_state.tcgen05.grouped_a_producer_role_tail_stmts:
            return []
        if (
            plan.has_grouped_a_producer_warps
            and role_predicate == self._tcgen05_grouped_a_producer_role_predicate()
        ):
            return [
                _clone_stmt(stmt)
                for stmt in device_function.cute_state.consume_tcgen05_grouped_a_producer_role_tail_stmts()
            ]
        return []

    def _build_grouped_worklist_nm_role_local_while(
        self,
        device_function: DeviceFunction,
        role_block: Tcgen05PersistentProgramIDs._PersistentRoleBlock,
        *,
        layout: Tcgen05PersistentProgramIDs._Tcgen05PersistentLayout | None = None,
        scheduler_var_prefix: str,
        dependency_stmts: list[ast.stmt] | None,
        role_prelude_stmts: list[ast.stmt] | None,
        initialize_tile_counter: bool,
        emit_pdl_wait: bool,
    ) -> ast.stmt:
        """Consume N,M worklist tiles from the selected runtime scheduler."""
        assert role_block.role_predicate is not None
        plan = self._tcgen05_plan()
        assert plan is not None and plan.grouped is not None
        grouped = plan.grouped
        assert plan.accumulator_view != "nm" or (
            grouped.valid_m is not None and grouped.store_m is not None
        )
        family = self._scheduler_family()
        assert family.uses_worklist
        runtime_table = family.uses_runtime_table
        scheduler_mailbox = family is SchedulerFamily.GROUPED_MAILBOX
        runtime_clc = family is SchedulerFamily.GROUPED_RUNTIME_CLC
        uses_pipeline = scheduler_mailbox or runtime_clc
        assert not runtime_table or (
            plan.accumulator_view == "nm" and plan.uses_role_local_persistent_body
        )
        assert (layout is not None) == uses_pipeline

        local_full = (
            grouped.full_coverage
            if grouped.full_coverage is not None
            and grouped.full_coverage.consumer_local
            else None
        )
        dense_index: str | None = None
        dense_step: str | None = None
        dense_initializers: list[ast.stmt] = []
        if local_full is not None:
            assert scheduler_mailbox and not runtime_table and not plan.is_two_cta
            dense_index = device_function.new_var(f"{scheduler_var_prefix}_dense_index")
            dense_step = device_function.new_var(f"{scheduler_var_prefix}_dense_step")

        linear_idx: str | None = None
        grid_stride: str | None = None
        records = grouped.runtime_tile_records
        total_clusters = grouped.runtime_total_clusters
        if runtime_table:
            assert records is not None and total_clusters is not None
            linear_idx = device_function.new_var(
                f"{scheduler_var_prefix}_runtime_direct_linear_idx"
            )
            if not uses_pipeline:
                grid_stride = device_function.new_var(
                    f"{scheduler_var_prefix}_runtime_direct_grid_stride"
                )

        valid_var: str | None = None
        snapshot: _SchedMailboxSnapshot | None = None
        handshake: SchedConsumerHandshake | None = None
        if uses_pipeline:
            assert layout is not None
            valid_var = device_function.new_var(f"{scheduler_var_prefix}_valid")
            snapshot = _SchedMailboxSnapshot.create(
                device_function,
                scheduler_var_prefix,
                tuple(
                    i
                    for i in range(TCGEN05_GROUPED_WORKLIST_MAILBOX_FIELD_COUNT)
                    if i != _TCGEN05_GROUPED_SELECTED_MAILBOX_VALID
                )
                if scheduler_mailbox
                else (2,),
                # (the runtime-CLC worklist's four-field mailbox on a 2-CTA
                # cluster; the group-search scheduler's releases stay local)
                remote_release=self._tcgen05_sched_releases_to_leader(),
            )
            handshake = self._sched_consumer_handshake(
                layout,
                valid_var,
                snapshot,
                valid_slot_index=(
                    _TCGEN05_GROUPED_SELECTED_MAILBOX_VALID
                    if scheduler_mailbox
                    else _TCGEN05_WORK_TILE_MAILBOX_VALID
                ),
            )

        prelude: list[ast.stmt] = []
        if (
            emit_pdl_wait
            and plan.is_two_cta
            and role_block.role_predicate == self._tcgen05_tma_load_role_predicate()
        ):
            prelude.append(statement_from_string("cute.arch.griddepcontrol_wait()"))
        if not uses_pipeline:
            assert linear_idx is not None and grid_stride is not None
            prelude.extend(
                (
                    statement_from_string(
                        f"{linear_idx} = cutlass.Int32(cute.arch.block_idx()[2])"
                    ),
                    statement_from_string(
                        f"{grid_stride} = cutlass.Int32(cute.arch.grid_dim()[2])"
                    ),
                )
            )
        tile_counter = self._finish_role_local_prelude(
            device_function,
            role_block,
            prelude,
            role_prelude_stmts=role_prelude_stmts,
            initialize_tile_counter=initialize_tile_counter,
        )
        if handshake is not None and local_full is None:
            prelude.extend(handshake.wait())

        epi_role = role_block.role_predicate == self._tcgen05_epi_role_predicate()
        role_tile_stmts = [
            *(
                _clone_stmt(stmt)
                for stmt in self._grouped_static_dependency_stmts(dependency_stmts)
            ),
            *(_clone_stmt(stmt) for stmt in role_block.stmts),
        ]
        role_reads = {
            name for stmt in role_tile_stmts for name in _stmt_name_uses(stmt)[0]
        }
        metadata_stmts: list[ast.stmt] = []
        if runtime_table:
            assert records is not None and linear_idx is not None
            assert records not in role_reads, (
                "per-tile role statements must use generated runtime-table loads"
            )

            def record_load(field: int) -> str:
                return (
                    f"({records}.iterator + {linear_idx} * "
                    f"cutlass.Int32({records}.layout.stride[0]) + "
                    f"cutlass.Int32({field}) * "
                    f"cutlass.Int32({records}.layout.stride[1])).load()"
                )

            if runtime_clc:
                assert layout is not None and handshake is not None
                metadata_stmts.append(
                    statement_from_string(
                        f"{linear_idx} = "
                        f"{snapshot.fields[2] if snapshot is not None else self._tcgen05_work_tile_slot(layout, 2)}"
                    )
                )
                metadata_stmts.extend(handshake.release())
            fields = (
                (grouped.cta_tile_idx_m, Tcgen05GroupedRuntimeTileField.CTA_M),
                (grouped.cta_tile_idx_n, Tcgen05GroupedRuntimeTileField.CTA_N),
                (grouped.metadata_idx, Tcgen05GroupedRuntimeTileField.METADATA_IDX),
                (grouped.group_idx, Tcgen05GroupedRuntimeTileField.GROUP_IDX),
                (grouped.problem_m, Tcgen05GroupedRuntimeTileField.PROBLEM_M),
                (grouped.problem_n, Tcgen05GroupedRuntimeTileField.PROBLEM_N),
                (grouped.problem_k, Tcgen05GroupedRuntimeTileField.PROBLEM_K),
                (
                    grouped.global_m_start,
                    Tcgen05GroupedRuntimeTileField.GLOBAL_M_START,
                ),
                (grouped.valid_m, Tcgen05GroupedRuntimeTileField.VALID_M),
                (grouped.store_m, Tcgen05GroupedRuntimeTileField.STORE_M),
            )
            assert {field for _name, field in fields} == set(
                Tcgen05GroupedRuntimeTileField
            )
            derived_metadata_stmts = [
                statement_from_string(f"{name} = {record_load(field)}")
                for name, field in fields
            ]
            derived_metadata_stmts.extend(
                (
                    statement_from_string(f"pid_0 = {grouped.cta_tile_idx_m}"),
                    statement_from_string(f"pid_1 = {grouped.cta_tile_idx_n}"),
                    statement_from_string(
                        f"tile_offset_0 = {grouped.global_m_start} + "
                        f"{grouped.cta_tile_idx_m} * "
                        f"cutlass.Int32({plan.source_tile_m})"
                    ),
                    statement_from_string(
                        f"tile_offset_1 = {grouped.cta_tile_idx_n} * "
                        f"cutlass.Int32({plan.source_tile_n})"
                    ),
                )
            )
            derived_metadata_stmts = _prune_dead_side_effect_free_generated_assignments(
                derived_metadata_stmts, role_reads
            )[0]
            metadata_stmts.extend(derived_metadata_stmts)
        else:
            assert layout is not None and handshake is not None

            def slot(field: int) -> str:
                if snapshot is not None:
                    return snapshot.fields[field]
                return self._tcgen05_work_tile_slot(layout, field)

            mailbox_fields = (
                (grouped.cta_tile_idx_m, _TCGEN05_GROUPED_SELECTED_MAILBOX_CTA_M),
                (grouped.cta_tile_idx_n, _TCGEN05_GROUPED_SELECTED_MAILBOX_CTA_N),
                (grouped.metadata_idx, _TCGEN05_GROUPED_SELECTED_MAILBOX_METADATA_IDX),
                (grouped.group_idx, _TCGEN05_GROUPED_SELECTED_MAILBOX_GROUP_IDX),
                (grouped.problem_m, _TCGEN05_GROUPED_SELECTED_MAILBOX_PROBLEM_M),
                (grouped.problem_n, _TCGEN05_GROUPED_SELECTED_MAILBOX_PROBLEM_N),
                (grouped.problem_k, _TCGEN05_GROUPED_SELECTED_MAILBOX_PROBLEM_K),
                (
                    grouped.global_m_start,
                    _TCGEN05_GROUPED_SELECTED_MAILBOX_GLOBAL_M_START,
                ),
            )
            derived_metadata_stmts: list[ast.stmt] = []
            if epi_role and plan.accumulator_view == "nm":
                derived_metadata_stmts.extend(
                    self._grouped_worklist_nm_valid_store_m_stmts(device_function)
                )
            derived_metadata_stmts.extend(
                (
                    statement_from_string(f"pid_0 = {grouped.cta_tile_idx_m}"),
                    statement_from_string(f"pid_1 = {grouped.cta_tile_idx_n}"),
                )
            )
            if plan.accumulator_view != "nm":
                derived_metadata_stmts.extend(
                    (
                        statement_from_string(
                            f"tile_offset_0 = {grouped.global_m_start} + "
                            f"{grouped.cta_tile_idx_m} * cutlass.Int32({plan.source_tile_m})"
                        ),
                        statement_from_string(
                            f"tile_offset_1 = {grouped.cta_tile_idx_n} * "
                            f"cutlass.Int32({plan.source_tile_n})"
                        ),
                    )
                )
            derived_metadata_stmts, required_metadata_names = (
                _prune_dead_side_effect_free_generated_assignments(
                    derived_metadata_stmts, role_reads
                )
            )
            mailbox_loads = [
                statement_from_string(f"{name} = {slot(field)}")
                for name, field in mailbox_fields
                if name in required_metadata_names
            ]
            if local_full is None:
                metadata_stmts.extend(mailbox_loads)
            else:
                assert dense_index is not None
                row, column = local_full.tile_coordinates(dense_index)
                dense_values = {
                    _TCGEN05_GROUPED_SELECTED_MAILBOX_CTA_M: row,
                    _TCGEN05_GROUPED_SELECTED_MAILBOX_CTA_N: column,
                    _TCGEN05_GROUPED_SELECTED_MAILBOX_METADATA_IDX: "cutlass.Int32(0)",
                    _TCGEN05_GROUPED_SELECTED_MAILBOX_PROBLEM_M: f"cutlass.Int32({local_full.m})",
                    _TCGEN05_GROUPED_SELECTED_MAILBOX_PROBLEM_N: f"cutlass.Int32({local_full.n})",
                    _TCGEN05_GROUPED_SELECTED_MAILBOX_PROBLEM_K: f"cutlass.Int32({local_full.k})",
                    _TCGEN05_GROUPED_SELECTED_MAILBOX_GLOBAL_M_START: "cutlass.Int32(0)",
                }
                required_fields = [
                    (name, field)
                    for name, field in mailbox_fields
                    if name in required_metadata_names
                ]
                assert all(field in dense_values for _name, field in required_fields)
                # CuTe staging requires typed definitions outside the dynamic
                # branch. Each is overwritten before its first per-tile use.
                dense_initializers.extend(
                    statement_from_string(f"{name} = cutlass.Int32(0)")
                    for name, _field in required_fields
                )
                metadata_stmts.append(
                    create(
                        ast.If,
                        test=expr_from_string(local_full.predicate),
                        body=[
                            statement_from_string(f"{name} = {dense_values[field]}")
                            for name, field in required_fields
                        ],
                        orelse=mailbox_loads,
                    )
                )
            metadata_stmts.extend(derived_metadata_stmts)
            pre_rows = device_function.cute_state.tcgen05.grouped_pre_rows
            if (
                pre_rows is not None
                and local_full is None
                and plan.has_grouped_a_producer_warps
                and role_block.role_predicate
                == self._tcgen05_grouped_a_producer_role_predicate()
            ):
                from .grouped_a_producer import GROUPED_A_PRODUCER_RUNTIME

                metadata_stmts.append(
                    statement_from_string(
                        f"{pre_rows.raddr_var}, {pre_rows.nbytes_var} = "
                        f"{GROUPED_A_PRODUCER_RUNTIME}.cpasync_load_prestaged_rows("
                        f"{pre_rows.source_name}, "
                        f"{pre_rows.rows_ptr} + {handshake.sched_consumer_state}.index * "
                        f"cutlass.Int32({pre_rows.cta_rows}), "
                        f"{pre_rows.warp_idx_var}, {pre_rows.lane_idx_var}, "
                        f"{pre_rows.cta_rows}, {pre_rows.num_a_warps}, "
                        f"{pre_rows.warp_begin})"
                    )
                )
            if local_full is None:
                metadata_stmts.extend(handshake.release())
            else:
                metadata_stmts.append(
                    create(
                        ast.If,
                        test=expr_from_string(f"not {local_full.predicate}"),
                        body=handshake.release(),
                        orelse=[],
                    )
                )

        if local_full is not None:
            assert dense_index is not None and dense_step is not None
            assert valid_var is not None and handshake is not None
            prelude.extend(
                [
                    statement_from_string(f"{dense_index} = cutlass.Int32(0)"),
                    statement_from_string(f"{dense_step} = cutlass.Int32(0)"),
                    statement_from_string(f"{valid_var} = cutlass.Boolean(False)"),
                    *dense_initializers,
                    create(
                        ast.If,
                        test=expr_from_string(local_full.predicate),
                        body=[
                            statement_from_string(
                                f"{dense_index} = cutlass.Int32(cute.arch.block_idx()[2])"
                            ),
                            statement_from_string(
                                f"{dense_step} = cutlass.Int32(cute.arch.grid_dim()[2])"
                            ),
                            statement_from_string(
                                f"{valid_var} = {dense_index} < cutlass.Int32({local_full.tiles})"
                            ),
                        ],
                        orelse=handshake.wait(),
                    ),
                ]
            )

        body = [*role_tile_stmts, *tile_counter.increment_stmts()]
        tail: list[ast.stmt] = []
        if handshake is not None:
            assert valid_var is not None
            if local_full is None:
                item_tail: list[ast.stmt] = handshake.wait()
                tail = handshake.release()
            else:
                assert dense_index is not None and dense_step is not None
                item_tail = [
                    create(
                        ast.If,
                        test=expr_from_string(local_full.predicate),
                        body=[
                            statement_from_string(
                                f"{dense_index} = {dense_index} + {dense_step}"
                            ),
                            statement_from_string(
                                f"{valid_var} = {dense_index} < cutlass.Int32({local_full.tiles})"
                            ),
                        ],
                        orelse=handshake.wait(),
                    )
                ]
                tail = [
                    create(
                        ast.If,
                        test=expr_from_string(f"not {local_full.predicate}"),
                        body=handshake.release(),
                        orelse=[],
                    )
                ]
            loop_test = valid_var
        else:
            assert linear_idx is not None
            assert grid_stride is not None
            assert total_clusters is not None
            item_tail = [
                statement_from_string(f"{linear_idx} = {linear_idx} + {grid_stride}")
            ]
            loop_test = f"{linear_idx} < {total_clusters}"
        tail = [
            *tail,
            *self._consume_grouped_a_producer_tail_stmts(
                device_function, plan, role_block.role_predicate
            ),
        ]
        return RoleItemLoop(
            role_block.role_predicate,
            prelude,
            loop_test,
            item_head=metadata_stmts,
            body=body,
            item_tail=item_tail,
            tail=tail,
        ).build()

    def _build_generic_grouped_static_role_local_while(
        self,
        device_function: DeviceFunction,
        role_block: Tcgen05PersistentProgramIDs._PersistentRoleBlock,
        *,
        scheduler_var_prefix: str,
        dependency_stmts: list[ast.stmt] | None,
        role_prelude_stmts: list[ast.stmt] | None = None,
        initialize_tile_counter: bool = True,
    ) -> ast.stmt:
        assert role_block.role_predicate is not None
        plan = self._tcgen05_plan()
        assert plan is not None and plan.grouped is not None
        grouped = plan.grouped
        assert plan.accumulator_view != "nm"

        sched = StaticSchedulerHandle(
            device_function.new_var(f"{scheduler_var_prefix}_grouped_sched"),
            device_function.new_var(f"{scheduler_var_prefix}_grouped_work"),
        )
        group_info_var = device_function.new_var(
            f"{scheduler_var_prefix}_group_search_result"
        )

        prelude = sched.create_stmts(
            self._tcgen05_group_search_scheduler_create_expr(plan)
        )
        tile_counter = self._finish_role_local_prelude(
            device_function,
            role_block,
            prelude,
            role_prelude_stmts=role_prelude_stmts,
            initialize_tile_counter=initialize_tile_counter,
        )

        grouped_cta_tile_idx_m = self._tcgen05_logical_m_coord_expr(
            f"{group_info_var}.cta_tile_idx_m"
        )
        grouped_cta_tile_idx_n = f"{group_info_var}.cta_tile_idx_n"
        grouped_metadata_stmts = [
            statement_from_string(
                f"{group_info_var} = {sched.work_tile_var}.group_search_result"
            ),
            statement_from_string(
                f"{grouped.metadata_idx} = {group_info_var}.group_idx"
            ),
            *(
                [
                    statement_from_string(
                        f"{grouped.group_idx} = "
                        f"({grouped.real_groups}.iterator + "
                        f"{grouped.metadata_idx} * cutlass.Int32("
                        f"{grouped.real_groups}.layout.stride[0])).load()"
                    )
                ]
                if grouped.real_groups is not None
                else [
                    statement_from_string(
                        f"{grouped.group_idx} = {grouped.metadata_idx}"
                    )
                ]
            ),
            statement_from_string(
                f"{grouped.problem_m} = {group_info_var}.problem_shape_m"
            ),
            statement_from_string(
                f"{grouped.problem_n} = {group_info_var}.problem_shape_n"
            ),
            statement_from_string(
                f"{grouped.problem_k} = {group_info_var}.problem_shape_k"
            ),
            statement_from_string(
                f"{grouped.cta_tile_idx_m} = {grouped_cta_tile_idx_m}"
            ),
            statement_from_string(
                f"{grouped.cta_tile_idx_n} = {grouped_cta_tile_idx_n}"
            ),
            statement_from_string(
                f"{grouped.global_m_start} = "
                f"({grouped.starts}.iterator + {grouped.metadata_idx} "
                f"* cutlass.Int32({grouped.starts}.layout.stride[0])).load()"
            ),
            statement_from_string(f"pid_0 = {grouped.cta_tile_idx_m}"),
            statement_from_string(f"pid_1 = {grouped.cta_tile_idx_n}"),
            statement_from_string(
                f"tile_offset_0 = {grouped.global_m_start} + "
                f"{grouped.cta_tile_idx_m} * "
                f"cutlass.Int32({plan.source_tile_m})"
            ),
            statement_from_string(
                f"tile_offset_1 = {grouped.cta_tile_idx_n} * "
                f"cutlass.Int32({plan.source_tile_n})"
            ),
        ]
        return RoleItemLoop(
            role_block.role_predicate,
            prelude,
            sched.loop_test,
            body=[
                *grouped_metadata_stmts,
                *self._grouped_static_dependency_stmts(dependency_stmts),
                *role_block.stmts,
                *tile_counter.increment_stmts(),
            ],
            item_tail=sched.advance_stmts(),
            tail=self._consume_grouped_a_producer_tail_stmts(
                device_function, plan, role_block.role_predicate
            ),
        ).build()

    def _build_role_local_while_with_scheduler(
        self,
        device_function: DeviceFunction,
        layout: Tcgen05PersistentProgramIDs._Tcgen05PersistentLayout,
        role_block: Tcgen05PersistentProgramIDs._PersistentRoleBlock,
        *,
        scheduler_var_prefix: str,
        dependency_stmts: list[ast.stmt] | None,
        role_prelude_stmts: list[ast.stmt] | None = None,
        emit_pdl_wait: bool = True,
        initialize_tile_counter: bool = True,
        store_aux_per_tile_stmts: list[ast.stmt] | None = None,
        store_aux_predicate: str | None = None,
        aux_lookahead: Tcgen05EpiAuxLookahead | None = None,
    ) -> ast.stmt:
        """``ROLE_LOCAL_WITH_SCHEDULER`` consumer-side role-local while.

        Each consumer role waits on the sched_pipeline, reads the
        published tile metadata from ``layout.work_tile_smem``, releases the
        sched stage, then runs its role block. The scheduler-warp role
        (built by ``_build_scheduler_warp_role_local_while``) owns
        the producer side: it runs ``StaticPersistentTileScheduler``
        and publishes per-tile metadata into the same SMEM mailbox.

        Cross-role producer-consumer synchronization for the *AB*
        and *acc* pipelines stays unchanged — those barriers carry
        the operand / accumulator data dependencies between the
        TMA-load, MMA-exec, and epi roles. The sched_pipeline is
        *only* used to broadcast per-tile coordinates.
        """
        assert role_block.role_predicate is not None
        plan = self._tcgen05_plan()
        assert plan is not None and plan.has_scheduler_warp

        # Per-role variable for the linearized virtual pid read out
        # of the SMEM mailbox each iteration.
        valid_var = device_function.new_var(f"{scheduler_var_prefix}_valid")

        prelude: list[ast.stmt] = []
        # ``cute_pdl``: the epilogue warps wait ahead of their first global
        # access (the row-union interval read of their prelude, the output
        # stores) like the MONOLITHIC path's ``general_pdl``; with the TMA
        # and scheduler warps' own waits every global access of the kernel
        # then follows a role wait and ``passes.pdl.pdl_applies``
        # emits no entry wait.
        epilogue_pdl = (
            device_function.config.get("cute_pdl") is True
            and not device_function.config.get("tcgen05_materialized_pdl", False)
            and cute_env_state(CompileEnvironment.current()).fission_plan is None
            # Only where the TMA-load role waits too (the two-CTA kernels):
            # the one-CTA scheduler kernel keeps its entry wait, and a role
            # wait beside it would be redundant.
            and self._tcgen05_is_two_cta()
            and role_block.role_predicate == self._tcgen05_epi_role_predicate()
        )
        if emit_pdl_wait and (
            (
                self._tcgen05_is_two_cta()
                and role_block.role_predicate == self._tcgen05_tma_load_role_predicate()
            )
            or epilogue_pdl
        ):
            # Same PDL hand-off as the MONOLITHIC path.
            prelude.append(statement_from_string("cute.arch.griddepcontrol_wait()"))

        tile_counter = self._finish_role_local_prelude(
            device_function,
            role_block,
            prelude,
            role_prelude_stmts=role_prelude_stmts,
            initialize_tile_counter=initialize_tile_counter,
        )

        # Linear virtual pid expression: the scheduler warp publishes
        # work-tile coordinates into ``layout.work_tile_smem``; we
        # reconstruct the linear pid the same way the MONOLITHIC path
        # does, just sourcing from SMEM coords instead of the
        # work_tile object.
        # A persistent split also reads the unit's split, the work tile's
        # dim 2, which the scheduler warp publishes in mailbox slot 2.
        sched_axis_count = len(self._tcgen05_scheduler_axes())
        split = self._tcgen05_persistent_split_k() > 1
        snapshot = _SchedMailboxSnapshot.create(
            device_function,
            scheduler_var_prefix,
            tuple(range(max(sched_axis_count, 3 if split else 0))),
            remote_release=self._tcgen05_sched_releases_to_leader(),
        )
        handshake = self._sched_consumer_handshake(layout, valid_var, snapshot)
        mailbox_slots = [
            snapshot.fields[i]
            if snapshot is not None
            else self._tcgen05_work_tile_slot(layout, i)
            for i in range(sched_axis_count)
        ]
        split_stmts = (
            self._tcgen05_persistent_split_k_stmts(
                snapshot.fields[2]
                if snapshot is not None
                else self._tcgen05_work_tile_slot(layout, 2)
            )
            if split
            else []
        )
        coord_terms, pair_axis = self._tcgen05_mailbox_coord_terms(mailbox_slots)
        linear_pid_expr = self._tcgen05_linear_virtual_pid_from_coords_expr(
            coord_terms,
            pair_axis=pair_axis,
            count_dtype=self.grouped_count_dtype(self.l2_group_size),
        )

        # Initial wait + valid-flag read happens in the prelude so the
        # ``while`` test can be a simple condition (CuTe DSL forbids
        # ``break`` inside ``@cute.kernel``).
        prelude.extend(handshake.wait())
        # Match Quack's TileScheduler::get_current_work ordering: after the
        # role reads the published tile metadata, release the scheduler stage
        # immediately so the scheduler warp can publish the next tile while this
        # role processes the current tile.
        item_head = [
            statement_from_string(f"{self.virtual_pid_var} = {linear_pid_expr}"),
            # (read ahead of the release, after which the scheduler warp may
            # refill the mailbox)
            *split_stmts,
            *handshake.release(),
        ]
        body: list[ast.stmt] = [*(dependency_stmts or ())]
        if aux_lookahead is not None:
            assert store_aux_per_tile_stmts is None
            # Cross-tile aux-ring lookahead over the scheduler mailbox: after
            # decoding the current tile's coordinates and releasing its
            # scheduler stage in ``item_head``, wait for the next published
            # tile (or sentinel) so this tile's trailing aux refills can
            # prefetch the next tile's initial subtiles while the current
            # epilogue and next MMA run. Liveness (static scheduler warp and
            # CLC, for any acc_stages >= 1 and sched_stage_count >= 1):
            # publishing tile t+1 depends only on the TMA-load warp's CLC
            # throttle credit (issued at the start of tile t, before its
            # K-loop; CLC only) and on every consumer releasing the mailbox
            # stage reused for t+1. The epilogue already released tile t in
            # ``item_head``, and neither condition waits on this epilogue's
            # tile-t work after the wait, so there is no cycle.
            prelude.append(
                statement_from_string(
                    f"{aux_lookahead.issued} = cutlass.Boolean(False)"
                )
            )
            body.extend(handshake.wait())
            body.append(statement_from_string(f"{aux_lookahead.valid} = {valid_var}"))
            body.extend(
                self._tcgen05_aux_lookahead_bind_stmts(
                    device_function,
                    aux_lookahead,
                    dependency_stmts=dependency_stmts or [],
                    next_linear_pid_expr=linear_pid_expr,
                )
            )
            body.extend(role_block.stmts)
            body.append(
                statement_from_string(f"{aux_lookahead.issued} = {aux_lookahead.valid}")
            )
            body.extend(tile_counter.increment_stmts())
            device_function.cute_state.tcgen05.epi_aux_lookahead = None
            item_tail: list[ast.stmt] = []
        else:
            # Cycle-94 merge: inject the store warp's aux GMEM->SMEM residual
            # producer body AFTER the tile coords are materialized and BEFORE
            # the store body (whose epi-warp consumers read the freshly staged
            # aux), gated on the store-warp predicate so only the single
            # producer warp issues the loads. The epi loop already owns the
            # per-warp sched handshake, so the injected body carries no sched
            # wait/release.
            if store_aux_per_tile_stmts is not None:
                assert store_aux_predicate is not None
                body.append(
                    create(
                        ast.If,
                        test=expr_from_string(store_aux_predicate),
                        body=[_clone_stmt(stmt) for stmt in store_aux_per_tile_stmts],
                        orelse=[],
                    )
                )
            body.extend(role_block.stmts)
            body.extend(tile_counter.increment_stmts())
            item_tail = handshake.wait()
        # Every lane releases the sentinel, matching the per-tile handshake.
        # Cycle-94 merge: no post-loop aux producer tail is injected. The store
        # warp's aux producer_state advance lives inside the per-tile store-warp
        # branch of THIS while; a post-loop ``producer_tail(state)`` would
        # reference a loop-carried value defined in that nested region (IR
        # domination error). The boundary drain is unnecessary because the
        # epi-warp consumers release every aux stage by loop exit (see
        # ``_build_c_input_warp_role_local_while(inline_aux_only=...)``).
        return RoleItemLoop(
            role_block.role_predicate,
            prelude,
            valid_var,
            item_head=item_head,
            body=body,
            item_tail=item_tail,
            tail=handshake.release(),
        ).build()

    def _sched_consumer_handshake(
        self,
        layout: Tcgen05PersistentProgramIDs._Tcgen05PersistentLayout,
        valid_var: str,
        snapshot: _SchedMailboxSnapshot | None,
        *,
        valid_slot_index: int = _TCGEN05_WORK_TILE_MAILBOX_VALID,
    ) -> SchedConsumerHandshake:
        """A consumer role's handshake on the registered sched_pipeline plan,
        reading the mailbox stage the consumer state indexes when the
        mailbox is staged."""
        sched_pipeline_plan = self._tcgen05_sched_pipeline_plan()
        assert sched_pipeline_plan is not None, (
            "a scheduler mailbox consumer requires a registered "
            "sched_pipeline plan; was cute_state.register_tcgen05_sched_pipeline_plan "
            "called by _codegen_cute_mma?"
        )
        grouped = plan.grouped if (plan := self._tcgen05_plan()) is not None else None
        return SchedConsumerHandshake(
            sched_pipeline=sched_pipeline_plan.pipeline,
            sched_consumer_state=sched_pipeline_plan.consumer_state,
            work_tile_smem=layout.work_tile_smem,
            valid_var=valid_var,
            valid_slot_index=valid_slot_index,
            work_tile_stage_index=(
                f"{sched_pipeline_plan.consumer_state}.index"
                if self._tcgen05_uses_staged_work_tile_mailbox()
                else None
            ),
            snapshot=snapshot,
            # ``GROUPED_MAILBOX`` CLC writes ``work_tile_smem`` via generic SMEM
            # stores from the scheduler warp (never through the async proxy;
            # CLC responses are fenced inside the scheduler warp before being
            # decoded), so consumer warps need no ``fence_view_async_shared``.
            fence_async_shared=not (
                self._scheduler_family() is SchedulerFamily.GROUPED_MAILBOX
                and grouped is not None
                and grouped.mailbox_clc
            ),
        )

    def _build_grouped_worklist_nm_scheduler_warp_role_local_while(
        self,
        device_function: DeviceFunction,
        layout: Tcgen05PersistentProgramIDs._Tcgen05PersistentLayout,
        *,
        required_mailbox_fields: frozenset[int] | None = None,
    ) -> ast.stmt:
        assert self._scheduler_family() is SchedulerFamily.GROUPED_MAILBOX
        plan = self._tcgen05_plan()
        assert plan is not None and plan.grouped is not None
        grouped = plan.grouped
        source_tile_m = plan.source_tile_m
        source_tile_n = plan.source_tile_n
        grouped_starts = grouped.starts
        grouped_real_groups = grouped.real_groups

        sched_plan = self._tcgen05_sched_pipeline_plan()
        assert sched_plan is not None
        publish = SchedProducerPublish(sched_plan.pipeline, sched_plan.producer_state)

        sched = StaticSchedulerHandle(
            device_function.new_var("tcgen05_grouped_selected_sched"),
            device_function.new_var("tcgen05_grouped_selected_work_tile"),
        )
        sched_var = sched.sched_var
        group_info_var = device_function.new_var(
            "tcgen05_grouped_selected_group_search_result"
        )
        metadata_idx_var = device_function.new_var(
            "tcgen05_grouped_selected_metadata_idx"
        )
        group_idx_var = device_function.new_var("tcgen05_grouped_selected_group_idx")
        cta_tile_idx_m_var = device_function.new_var(
            "tcgen05_grouped_selected_cta_tile_idx_m"
        )
        cta_tile_idx_n_var = device_function.new_var(
            "tcgen05_grouped_selected_cta_tile_idx_n"
        )
        source_n_tiles_var = device_function.new_var(
            "tcgen05_grouped_selected_source_n_tiles"
        )
        source_m_tiles_var = device_function.new_var(
            "tcgen05_grouped_selected_source_m_tiles"
        )
        source_m_fast_linear_var = device_function.new_var(
            "tcgen05_grouped_selected_source_m_fast_linear"
        )

        def slot(i: int) -> str:
            return self._tcgen05_work_tile_producer_slot(layout, i)

        mailbox_values = (
            (_TCGEN05_GROUPED_SELECTED_MAILBOX_CTA_M, cta_tile_idx_m_var),
            (_TCGEN05_GROUPED_SELECTED_MAILBOX_CTA_N, cta_tile_idx_n_var),
            (_TCGEN05_GROUPED_SELECTED_MAILBOX_VALID, "cutlass.Int32(1)"),
            (_TCGEN05_GROUPED_SELECTED_MAILBOX_METADATA_IDX, metadata_idx_var),
            (_TCGEN05_GROUPED_SELECTED_MAILBOX_GROUP_IDX, group_idx_var),
            (
                _TCGEN05_GROUPED_SELECTED_MAILBOX_PROBLEM_M,
                f"{group_info_var}.problem_shape_{'n' if plan.accumulator_view == 'nm' else 'm'}",
            ),
            (
                _TCGEN05_GROUPED_SELECTED_MAILBOX_PROBLEM_N,
                f"{group_info_var}.problem_shape_{'m' if plan.accumulator_view == 'nm' else 'n'}",
            ),
            (
                _TCGEN05_GROUPED_SELECTED_MAILBOX_PROBLEM_K,
                f"{group_info_var}.problem_shape_k",
            ),
            (
                _TCGEN05_GROUPED_SELECTED_MAILBOX_GLOBAL_M_START,
                (
                    f"({grouped_starts}.iterator + {metadata_idx_var} * "
                    f"cutlass.Int32({grouped_starts}.layout.stride[0])).load()"
                ),
            ),
        )
        if required_mailbox_fields is not None:
            assert _TCGEN05_GROUPED_SELECTED_MAILBOX_VALID in required_mailbox_fields
            assert required_mailbox_fields <= {
                field for field, _value in mailbox_values
            }
            mailbox_values = tuple(
                item for item in mailbox_values if item[0] in required_mailbox_fields
            )

        def source_m_fast_raster_stmts() -> list[ast.stmt]:
            backend = CompileEnvironment.current().backend
            source_n_tiles_expr = backend.cdiv_expr(
                f"{group_info_var}.problem_shape_m",
                f"cutlass.Int32({source_tile_n})",
                is_device=True,
            )
            source_m_tiles_expr = (
                backend.cdiv_expr(
                    f"{group_info_var}.problem_shape_n",
                    f"cutlass.Int32({source_tile_m})",
                    is_device=True,
                )
                if grouped.device_split_sizes
                else (
                    f"{group_info_var}.problem_shape_n // "
                    f"cutlass.Int32({source_tile_m})"
                )
            )
            # The scheduler's unit along the output columns: one column tile,
            # or the two that a 4-CTA cluster's pairs take.  The pairs share
            # their source-row tile, whose packed rows they multicast, so the
            # raster moves whole units and each pair keeps its column lane.
            lanes = plan.cluster_n
            if lanes > 1:
                source_n_tiles_expr = f"{source_n_tiles_expr} // cutlass.Int32({lanes})"
            tile_count_stmts = [
                statement_from_string(f"{source_n_tiles_var} = {source_n_tiles_expr}"),
                statement_from_string(f"{source_m_tiles_var} = {source_m_tiles_expr}"),
            ]
            unit_n = (
                cta_tile_idx_n_var
                if lanes == 1
                else f"({cta_tile_idx_n_var} // cutlass.Int32({lanes}))"
            )
            unit_n_slow = f"{source_m_fast_linear_var} // {source_m_tiles_var}"
            return [
                *tile_count_stmts,
                create(
                    ast.If,
                    test=expr_from_string(
                        f"cutlass.Int32(0) < {source_m_tiles_var} <= "
                        f"{source_n_tiles_var}"
                    ),
                    body=[
                        # The CUTLASS group search excludes zero-tile groups;
                        # retain an explicit positive-divisor guard so that
                        # source-M rasterization cannot regress to modulo zero.
                        # For wide compact rows, walk source-M fastest to keep
                        # adjacent CTAs on nearby packed-A rows.
                        statement_from_string(
                            f"{source_m_fast_linear_var} = "
                            f"{cta_tile_idx_m_var} * {source_n_tiles_var} + "
                            f"{unit_n}"
                        ),
                        statement_from_string(
                            f"{cta_tile_idx_m_var} = "
                            f"{source_m_fast_linear_var} % {source_m_tiles_var}"
                        ),
                        statement_from_string(
                            f"{cta_tile_idx_n_var} = "
                            + (
                                unit_n_slow
                                if lanes == 1
                                else f"({unit_n_slow}) * cutlass.Int32({lanes}) + "
                                f"{cta_tile_idx_n_var} % cutlass.Int32({lanes})"
                            )
                        ),
                    ],
                    orelse=[],
                ),
            ]

        def mn_panel_raster_stmts(swizzle: int | None = None) -> list[ast.stmt]:
            """Permute matched cluster indices without changing group search."""
            assert plan.accumulator_view == "mn"
            assert (
                grouped.device_split_sizes and grouped.device_layout_kind == "offsets"
            )
            if swizzle is None:
                swizzle = self._tcgen05_l2_swizzle_size()
            if swizzle == 1:
                # The alternate width can select the legacy AlongM order.
                return [create(ast.Pass)]
            assert swizzle > 1
            backend = CompileEnvironment.current().backend
            local_index = device_function.new_var("tcgen05_grouped_panel_local_index")
            if grouped.device_n_size is not None:
                n_clusters_value = (
                    grouped.device_n_size + plan.bn * plan.cluster_n - 1
                ) // (plan.bn * plan.cluster_n)
                if n_clusters_value <= swizzle:
                    # One full-width panel: every row walks the same fixed N
                    # cluster extent, so both divisions have a static divisor.
                    return [
                        statement_from_string(
                            f"{local_index} = {sched_var}._current_work_linear_idx - "
                            f"{sched_var}.search_state.tile_count_prev_group"
                        ),
                        statement_from_string(
                            f"{cta_tile_idx_m_var} = {local_index} // "
                            f"cutlass.Int32({n_clusters_value})"
                        ),
                        statement_from_string(
                            f"{cta_tile_idx_n_var} = ({local_index} % "
                            f"cutlass.Int32({n_clusters_value})) * cutlass.Int32({plan.cluster_n}) + "
                            f"{cta_tile_idx_n_var} % cutlass.Int32({plan.cluster_n})"
                        ),
                    ]
                if n_clusters_value <= 2 * swizzle:
                    m_clusters = device_function.new_var(
                        "tcgen05_grouped_panel_m_clusters"
                    )
                    tail_index = device_function.new_var(
                        "tcgen05_grouped_panel_tail_index"
                    )
                    tail_width = n_clusters_value - swizzle
                    return [
                        statement_from_string(
                            f"{local_index} = {sched_var}._current_work_linear_idx - "
                            f"{sched_var}.search_state.tile_count_prev_group"
                        ),
                        statement_from_string(
                            f"{m_clusters} = "
                            + backend.cdiv_expr(
                                f"{group_info_var}.problem_shape_m",
                                f"cutlass.Int32({plan.bm})",
                                is_device=True,
                            )
                        ),
                        create(
                            ast.If,
                            test=expr_from_string(
                                f"{local_index} < cutlass.Int32({swizzle}) * {m_clusters}"
                            ),
                            body=[
                                statement_from_string(
                                    f"{cta_tile_idx_m_var} = {local_index} // cutlass.Int32({swizzle})"
                                ),
                                statement_from_string(
                                    f"{cta_tile_idx_n_var} = ({local_index} % cutlass.Int32({swizzle})) * "
                                    f"cutlass.Int32({plan.cluster_n}) + {cta_tile_idx_n_var} % cutlass.Int32({plan.cluster_n})"
                                ),
                            ],
                            orelse=[
                                statement_from_string(
                                    f"{tail_index} = {local_index} - cutlass.Int32({swizzle}) * {m_clusters}"
                                ),
                                statement_from_string(
                                    f"{cta_tile_idx_m_var} = {m_clusters} - cutlass.Int32(1) - {tail_index} // cutlass.Int32({tail_width})"
                                ),
                                statement_from_string(
                                    f"{cta_tile_idx_n_var} = (cutlass.Int32({swizzle}) + {tail_index} % cutlass.Int32({tail_width})) * "
                                    f"cutlass.Int32({plan.cluster_n}) + {cta_tile_idx_n_var} % cutlass.Int32({plan.cluster_n})"
                                ),
                            ],
                        ),
                    ]
            m_clusters = device_function.new_var("tcgen05_grouped_panel_m_clusters")
            n_clusters = device_function.new_var("tcgen05_grouped_panel_n_clusters")
            panel_size = device_function.new_var("tcgen05_grouped_panel_size")
            panel_span = device_function.new_var("tcgen05_grouped_panel_span")
            panel_index = device_function.new_var("tcgen05_grouped_panel_index")
            panel_linear = device_function.new_var("tcgen05_grouped_panel_linear")
            panel_width = device_function.new_var("tcgen05_grouped_panel_width")
            return [
                statement_from_string(
                    f"{local_index} = {sched_var}._current_work_linear_idx - "
                    f"{sched_var}.search_state.tile_count_prev_group"
                ),
                statement_from_string(
                    f"{m_clusters} = "
                    + backend.cdiv_expr(
                        f"{group_info_var}.problem_shape_m",
                        f"cutlass.Int32({plan.bm})",
                        is_device=True,
                    )
                ),
                statement_from_string(
                    f"{n_clusters} = "
                    + backend.cdiv_expr(
                        f"{group_info_var}.problem_shape_n",
                        f"cutlass.Int32({plan.bn * plan.cluster_n})",
                        is_device=True,
                    )
                ),
                statement_from_string(
                    f"{panel_size} = cutlass.min(cutlass.Int32({swizzle}), {n_clusters})"
                ),
                statement_from_string(f"{panel_span} = {panel_size} * {m_clusters}"),
                statement_from_string(f"{panel_index} = {local_index} // {panel_span}"),
                statement_from_string(f"{panel_linear} = {local_index} % {panel_span}"),
                statement_from_string(
                    f"{panel_width} = cutlass.min({panel_size}, {n_clusters} - {panel_index} * {panel_size})"
                ),
                statement_from_string(
                    f"{cta_tile_idx_m_var} = {panel_linear} // {panel_width}"
                ),
                statement_from_string(
                    f"{cta_tile_idx_n_var} = ({panel_index} * {panel_size} + "
                    f"{panel_linear} % {panel_width}) * cutlass.Int32({plan.cluster_n}) + "
                    f"{cta_tile_idx_n_var} % cutlass.Int32({plan.cluster_n})"
                ),
                create(
                    ast.If,
                    test=expr_from_string(
                        f"{panel_index} % cutlass.Int32(2) == cutlass.Int32(1)"
                    ),
                    body=[
                        statement_from_string(
                            f"{cta_tile_idx_m_var} = {m_clusters} - cutlass.Int32(1) - {cta_tile_idx_m_var}"
                        )
                    ],
                    orelse=[],
                ),
            ]

        def mn_panel_choice_stmts() -> list[ast.stmt]:
            alternate = device_function.config.get(GROUPED_PANEL_ALTERNATE_KEY)
            if alternate is None:
                return mn_panel_raster_stmts()
            ratio = device_function.config.get(GROUPED_PANEL_RATIO_KEY)
            assert type(alternate) is int and type(ratio) is int
            assert grouped.device_n_size is not None
            n_clusters = (grouped.device_n_size + plan.bn * plan.cluster_n - 1) // (
                plan.bn * plan.cluster_n
            )
            m_clusters = device_function.new_var(
                "tcgen05_grouped_panel_choice_m_clusters"
            )
            backend = CompileEnvironment.current().backend
            return [
                statement_from_string(
                    f"{m_clusters} = "
                    + backend.cdiv_expr(
                        f"{group_info_var}.problem_shape_m",
                        f"cutlass.Int32({plan.bm})",
                        is_device=True,
                    )
                ),
                create(
                    ast.If,
                    test=expr_from_string(
                        f"{m_clusters} <= cutlass.Int32({ratio * n_clusters})"
                    ),
                    body=mn_panel_raster_stmts(self._tcgen05_l2_swizzle_size()),
                    orelse=mn_panel_raster_stmts(alternate),
                ),
            ]

        def mn_mixed_rows_stmts() -> list[ast.stmt]:
            """Take the panel's row index as a position in the mixed order.

            ``grouped_mixed_row_tile`` on the device: the panel above left
            the index of a row cluster of the matched group, every one of
            them once, and this maps them onto themselves.
            """
            if device_function.config.get(GROUPED_MIXED_ROWS_KEY) is not True:
                return []
            backend = CompileEnvironment.current().backend
            m_clusters = device_function.new_var("tcgen05_grouped_mixed_m_clusters")
            return [
                statement_from_string(
                    f"{m_clusters} = "
                    + backend.cdiv_expr(
                        f"{group_info_var}.problem_shape_m",
                        f"cutlass.Int32({plan.bm})",
                        is_device=True,
                    )
                ),
                statement_from_string(
                    f"{cta_tile_idx_m_var} = "
                    f"({cta_tile_idx_m_var} >> cutlass.Int32(1)) + "
                    f"({cta_tile_idx_m_var} & cutlass.Int32(1)) * "
                    f"(({m_clusters} + cutlass.Int32(1)) >> cutlass.Int32(1))"
                ),
            ]

        pre_rows = device_function.cute_state.tcgen05.grouped_pre_rows

        def publish_current_tile_body_stmts() -> list[ast.stmt]:
            return [
                statement_from_string(
                    f"{group_info_var} = {sched.work_tile_var}.group_search_result"
                ),
                statement_from_string(
                    f"{metadata_idx_var} = {group_info_var}.group_idx"
                ),
                *(
                    [
                        statement_from_string(
                            f"{group_idx_var} = "
                            f"({grouped_real_groups}.iterator + "
                            f"{metadata_idx_var} * cutlass.Int32("
                            f"{grouped_real_groups}.layout.stride[0])).load()"
                        )
                    ]
                    if grouped_real_groups
                    else [
                        statement_from_string(f"{group_idx_var} = {metadata_idx_var}")
                    ]
                ),
                statement_from_string(
                    f"{cta_tile_idx_m_var} = "
                    + (
                        f"{group_info_var}.cta_tile_idx_n"
                        if plan.accumulator_view == "nm"
                        else self._tcgen05_logical_m_coord_expr(
                            f"{group_info_var}.cta_tile_idx_m"
                        )
                    )
                ),
                statement_from_string(
                    f"{cta_tile_idx_n_var} = "
                    + (
                        self._tcgen05_logical_m_coord_expr(
                            f"{group_info_var}.cta_tile_idx_m"
                        )
                        if plan.accumulator_view == "nm"
                        else f"{group_info_var}.cta_tile_idx_n"
                    )
                ),
                *(
                    source_m_fast_raster_stmts()
                    if plan.accumulator_view == "nm"
                    else []
                ),
                *(
                    [*mn_panel_choice_stmts(), *mn_mixed_rows_stmts()]
                    if plan.accumulator_view == "mn"
                    and (
                        self._tcgen05_l2_swizzle_size() > 1
                        or device_function.config.get(GROUPED_PANEL_ALTERNATE_KEY)
                        is not None
                    )
                    else []
                ),
                *[
                    statement_from_string(f"{slot(field)} = {value}")
                    for field, value in mailbox_values
                ],
            ]

        def publish_current_tile_stmts() -> list[ast.stmt]:
            body_stmts = publish_current_tile_body_stmts()
            if pre_rows is None:
                return publish.publish(publish.leader_stmts(body_stmts))
            from .grouped_a_producer import GROUPED_A_PRODUCER_RUNTIME

            return [
                create(
                    ast.If,
                    test=expr_from_string(_LEADER_PREDICATE),
                    body=[
                        statement_from_string(
                            f"{publish.sched_pipeline}.producer_acquire("
                            f"{publish.sched_producer_state})"
                        ),
                        *body_stmts,
                    ],
                    orelse=[],
                ),
                statement_from_string("cute.arch.sync_warp()"),
                statement_from_string(
                    f"{GROUPED_A_PRODUCER_RUNTIME}.sched_preload_gathered_rows("
                    f"{pre_rows.index_name}, {pre_rows.keep_name}, "
                    f"{pre_rows.rows_ptr} + {publish.sched_producer_state}.index * "
                    f"cutlass.Int32({pre_rows.cta_rows}), "
                    f"{slot(_TCGEN05_GROUPED_SELECTED_MAILBOX_CTA_M)}, "
                    f"{slot(_TCGEN05_GROUPED_SELECTED_MAILBOX_PROBLEM_M)}, "
                    f"{slot(_TCGEN05_GROUPED_SELECTED_MAILBOX_GLOBAL_M_START)}, "
                    f"cutlass.Int32({pre_rows.x_rows}), "
                    f"{pre_rows.cta_rows}, {pre_rows.source_m_tile}, "
                    f"{pre_rows.cluster_m}, {pre_rows.index_div}, "
                    f"{pre_rows.has_keep!s}, {pre_rows.keep_bound})"
                ),
                statement_from_string("cute.arch.sync_warp()"),
                create(
                    ast.If,
                    test=expr_from_string(_LEADER_PREDICATE),
                    body=[
                        statement_from_string(
                            f"{publish.sched_pipeline}.producer_commit("
                            f"{publish.sched_producer_state})"
                        )
                    ],
                    orelse=[],
                ),
                statement_from_string(
                    emit_pipeline_advance(publish.sched_producer_state)
                ),
                statement_from_string("cute.arch.sync_warp()"),
            ]

        if grouped.mailbox_clc:
            bidx_var = device_function.new_var("tcgen05_grouped_clc_bidx")
            bidy_var = device_function.new_var("tcgen05_grouped_clc_bidy")
            bidz_var = device_function.new_var("tcgen05_grouped_clc_bidz")
            clc_valid_var = device_function.new_var("tcgen05_grouped_clc_valid")
            clc_init_stmts: list[ast.stmt] = [
                statement_from_string("cute.arch.griddepcontrol_wait()")
            ]
            clc_tail_stmts: list[ast.stmt] = []
            if layout.cluster_m > 1:
                assert sched_plan.clc_fetch_pipeline
                clc_pipe = sched_plan.clc_fetch_pipeline
                clc_p = sched_plan.clc_fetch_producer_state
                clc_c = sched_plan.clc_fetch_consumer_state
                clc_resp = sched_plan.clc_fetch_response_smem_ptr
                leader_cta_test = (
                    "cute.arch.make_warp_uniform("
                    "cute.arch.block_idx_in_cluster()) == cutlass.Int32(0)"
                )
                clc_query_stmts: list[ast.stmt] = [
                    create(
                        ast.If,
                        test=expr_from_string(leader_cta_test),
                        body=[
                            statement_from_string(
                                f"{clc_pipe}.producer_acquire({clc_p})"
                            ),
                            statement_from_string("cute.arch.sync_warp()"),
                            statement_from_string(
                                "with cute.arch.elect_one():\n"
                                f"    cute.arch.issue_clc_query("
                                f"{clc_pipe}.producer_get_barrier({clc_p}), "
                                f"{clc_resp} + {clc_p}.index, "
                                "multicast=True)"
                            ),
                        ],
                        orelse=[],
                    ),
                    # Advance the register-only producer cursor outside the
                    # leader-CTA branch so its SSA state dominates the loop
                    # yield and post-loop producer_tail on both peers.
                    statement_from_string(emit_pipeline_advance(clc_p)),
                    statement_from_string(f"{clc_pipe}.consumer_wait({clc_c})"),
                    statement_from_string(
                        f"({bidx_var}, {bidy_var}, {bidz_var}, {clc_valid_var}) = "
                        f"cute.arch.clc_response({clc_resp} + {clc_c}.index)"
                    ),
                    statement_from_string("cute.arch.fence_view_async_shared()"),
                    statement_from_string(
                        f"with cute.arch.elect_one():\n"
                        f"    {clc_pipe}.consumer_release({clc_c})"
                    ),
                    statement_from_string(emit_pipeline_advance(clc_c)),
                ]
                clc_tail_stmts = [
                    create(
                        ast.If,
                        test=expr_from_string(leader_cta_test),
                        body=[
                            statement_from_string(
                                f"{clc_pipe}.producer_tail({clc_p}.clone())"
                            ),
                        ],
                        orelse=[],
                    ),
                ]
            else:
                assert (
                    sched_plan.clc_mbar_smem_ptr
                    and sched_plan.clc_response_smem_ptr
                    and sched_plan.clc_mbar_phase
                )
                clc_mbar = sched_plan.clc_mbar_smem_ptr
                clc_resp = sched_plan.clc_response_smem_ptr
                clc_phase = sched_plan.clc_mbar_phase
                clc_init_stmts.extend(
                    [
                        create(
                            ast.If,
                            test=expr_from_string(_LEADER_PREDICATE),
                            body=[
                                statement_from_string(
                                    f"cute.arch.mbarrier_init({clc_mbar}, 1)"
                                ),
                            ],
                            orelse=[],
                        ),
                        statement_from_string("cute.arch.mbarrier_init_fence()"),
                        statement_from_string("cute.arch.sync_warp()"),
                    ]
                )
                clc_query_stmts = [
                    statement_from_string("cute.arch.sync_warp()"),
                    create(
                        ast.If,
                        test=expr_from_string(_LEADER_PREDICATE),
                        body=[
                            statement_from_string(
                                f"cute.arch.mbarrier_arrive_and_expect_tx("
                                f"{clc_mbar}, 16)"
                            ),
                            statement_from_string(
                                f"_cute_issue_clc_query_nomulticast("
                                f"{clc_mbar}, {clc_resp})"
                            ),
                        ],
                        orelse=[],
                    ),
                    statement_from_string("cute.arch.sync_warp()"),
                    statement_from_string(
                        f"cute.arch.mbarrier_wait({clc_mbar}, {clc_phase})"
                    ),
                    statement_from_string(
                        f"{clc_phase} = {clc_phase} ^ cutlass.Int32(1)"
                    ),
                    statement_from_string(
                        f"({bidx_var}, {bidy_var}, {bidz_var}, {clc_valid_var}) = "
                        f"cute.arch.clc_response({clc_resp})"
                    ),
                    statement_from_string("cute.arch.fence_view_async_shared()"),
                ]
            prelude: list[ast.stmt] = [
                *clc_init_stmts,
                *sched.create_stmts(
                    self._tcgen05_group_search_scheduler_create_expr(plan)
                ),
                statement_from_string(f"{clc_valid_var} = cutlass.Int32(1)"),
                create(
                    ast.While,
                    test=expr_from_string(f"{clc_valid_var} != cutlass.Int32(0)"),
                    body=[
                        create(
                            ast.While,
                            test=expr_from_string(sched.loop_test),
                            body=[
                                *publish_current_tile_stmts(),
                                statement_from_string(
                                    f"{sched_var}._current_work_linear_idx = "
                                    f"{sched_var}._current_work_linear_idx + "
                                    "cutlass.Int32(cute.arch.grid_dim()[2])"
                                ),
                                statement_from_string(
                                    f"{sched.work_tile_var} = {sched_var}.get_current_work()"
                                ),
                            ],
                            orelse=[],
                        ),
                        *clc_query_stmts,
                        create(
                            ast.If,
                            test=expr_from_string(
                                f"{clc_valid_var} != cutlass.Int32(0)"
                            ),
                            body=[
                                create(
                                    ast.If,
                                    test=expr_from_string(
                                        f"{bidz_var} < {sched_var}.search_state.tile_count_prev_group"
                                    ),
                                    body=[
                                        statement_from_string(
                                            f"{sched_var}.search_state = "
                                            "cutlass.utils.create_initial_search_state()"
                                        )
                                    ],
                                    orelse=[],
                                ),
                                statement_from_string(
                                    f"{sched_var}._current_work_linear_idx = {bidz_var}"
                                ),
                                statement_from_string(
                                    f"{sched.work_tile_var} = {sched_var}.get_current_work()"
                                ),
                            ],
                            orelse=[],
                        ),
                    ],
                    orelse=[],
                ),
                *clc_tail_stmts,
            ]
        else:
            prelude = [
                *sched.create_stmts(
                    self._tcgen05_group_search_scheduler_create_expr(plan)
                ),
                create(
                    ast.While,
                    test=expr_from_string(sched.loop_test),
                    body=[
                        *publish_current_tile_stmts(),
                        *sched.advance_stmts(),
                    ],
                    orelse=[],
                ),
            ]

        if (
            grouped.full_coverage is not None
            and not grouped.full_coverage.consumer_local
        ):
            full = grouped.full_coverage
            assert source_tile_m == full.tile_m and source_tile_n == full.tile_n
            dense_index = device_function.new_var("tcgen05_grouped_dense_index")
            dense_step = device_function.new_var("tcgen05_grouped_dense_step")
            row, column = full.tile_coordinates(dense_index)
            dense_values = {
                _TCGEN05_GROUPED_SELECTED_MAILBOX_CTA_M: row,
                _TCGEN05_GROUPED_SELECTED_MAILBOX_CTA_N: column,
                _TCGEN05_GROUPED_SELECTED_MAILBOX_VALID: "cutlass.Int32(1)",
                _TCGEN05_GROUPED_SELECTED_MAILBOX_METADATA_IDX: "cutlass.Int32(0)",
                _TCGEN05_GROUPED_SELECTED_MAILBOX_PROBLEM_M: f"cutlass.Int32({full.m})",
                _TCGEN05_GROUPED_SELECTED_MAILBOX_PROBLEM_N: f"cutlass.Int32({full.n})",
                _TCGEN05_GROUPED_SELECTED_MAILBOX_PROBLEM_K: f"cutlass.Int32({full.k})",
                _TCGEN05_GROUPED_SELECTED_MAILBOX_GLOBAL_M_START: "cutlass.Int32(0)",
            }
            # The shared-RHS identity contraction consumes no group-id slot.
            # Retain exactly the fields selected by the ordinary dependency proof.
            assert all(field in dense_values for field, _value in mailbox_values)
            dense = [
                statement_from_string(
                    f"{dense_index} = cutlass.Int32(cute.arch.block_idx()[2])"
                ),
                statement_from_string(
                    f"{dense_step} = cutlass.Int32(cute.arch.grid_dim()[2])"
                ),
                create(
                    ast.While,
                    test=expr_from_string(
                        f"{dense_index} < cutlass.Int32({full.tiles})"
                    ),
                    body=[
                        *publish.publish(
                            publish.leader_stmts(
                                [
                                    statement_from_string(
                                        f"{slot(field)} = {dense_values[field]}"
                                    )
                                    for field, _value in mailbox_values
                                ]
                            )
                        ),
                        statement_from_string(
                            f"{dense_index} = {dense_index} + {dense_step}"
                        ),
                    ],
                    orelse=[],
                ),
            ]
            prelude = [
                create(
                    ast.If,
                    test=expr_from_string(full.predicate),
                    body=dense,
                    orelse=prelude,
                )
            ]

        prelude.extend(
            publish.publish(
                publish.leader_stmts(
                    [
                        statement_from_string(
                            f"{slot(_TCGEN05_GROUPED_SELECTED_MAILBOX_VALID)} = "
                            "cutlass.Int32(0)"
                        )
                    ]
                )
            )
        )
        if grouped.full_coverage is not None and grouped.full_coverage.consumer_local:
            # Dense consumers have no scheduler waiter, including at the final
            # token. Keep the complete original producer/sentinel for fallback.
            prelude = [
                create(
                    ast.If,
                    test=expr_from_string(f"not {grouped.full_coverage.predicate}"),
                    body=prelude,
                    orelse=[],
                )
            ]
        return RoleItemLoop(self._tcgen05_scheduler_role_predicate(), prelude).build()

    def _build_scheduler_warp_role_local_while(
        self,
        device_function: DeviceFunction,
        layout: Tcgen05PersistentProgramIDs._Tcgen05PersistentLayout,
        *,
        required_mailbox_fields: frozenset[int] | None = None,
    ) -> ast.stmt:
        """Build the scheduler-warp's role-local while.

        Active only under ``ROLE_LOCAL_WITH_SCHEDULER``. The scheduler
        warp owns the persistent tile scheduler and publishes
        per-tile metadata + a sentinel via the broadcast pipeline.
        Consumer warps (TMA-load, MMA-exec, epi) wait on the same
        pipeline and read from ``layout.work_tile_smem``.

        The body is constructed *here* rather than extracted from
        device IR because the scheduler-warp work has no source
        statements in the user kernel — it is pure scheduling
        infrastructure.

        Dispatches by persistence model:

        - ``STATIC_PERSISTENT`` (default): emits
          ``StaticPersistentTileScheduler.create`` + the static
          persistent loop.
        - ``CLC_PERSISTENT`` (G2-H, cute_plan.md): emits
          ``nvvm.clusterlaunchcontrol_try_cancel`` per persistent-loop
          iteration; the response decoder unpacks the next cluster's
          CTA id (or a "canceled" sentinel) into the SMEM mailbox the
          consumer warps already read from. Active only on arch >= 100
          per ``validate_tcgen05_strategy_invariants``.
        """
        plan = self._tcgen05_plan()
        assert plan is not None and plan.has_scheduler_warp
        family = self._scheduler_family()
        if family.uses_clc:
            return self._build_scheduler_warp_role_local_while_clc(
                device_function, layout
            )
        if family is SchedulerFamily.GROUPED_MAILBOX:
            return self._build_grouped_worklist_nm_scheduler_warp_role_local_while(
                device_function,
                layout,
                required_mailbox_fields=required_mailbox_fields,
            )
        sched_plan = self._tcgen05_sched_pipeline_plan()
        assert sched_plan is not None
        publish = SchedProducerPublish(sched_plan.pipeline, sched_plan.producer_state)

        sched_params_var = device_function.new_var(
            "tcgen05_scheduler_warp_tile_sched_params"
        )
        sched = StaticSchedulerHandle(
            device_function.new_var("tcgen05_scheduler_warp_tile_sched"),
            device_function.new_var("tcgen05_scheduler_warp_work_tile"),
        )
        work_tile_var = sched.work_tile_var

        # ``PipelineAsync`` producer/consumer mbarrier ops are
        # per-thread; with ``producer_arrive_count = 1`` only one
        # thread should arrive on the full barrier per stage.
        # Gate the producer ops + SMEM writes on lane 0 of the
        # scheduler warp. ``mbarrier.wait`` (used by
        # ``producer_acquire``) is fine to call from any thread —
        # PTX semantics stall the thread until the phase flips —
        # but I keep the leader-only gate for it too, paired with
        # a ``sync_warp`` after, so the SMEM write order vs the
        # warp's other 31 lanes is well-defined. The 31 non-leader
        # lanes do nothing per iteration; ``advance_to_next_work``
        # mutates register-resident state that all 32 threads
        # share via warp-uniform reads.

        def publish_current_tile_stmts() -> list[ast.stmt]:
            return publish.publish(
                publish.leader_stmts(
                    [
                        statement_from_string(
                            f"{layout.work_tile_smem}[cutlass.Int32({i})] = "
                            f"{work_tile_var}.tile_idx[{i}]"
                        )
                        for i in range(3)
                    ]
                    + [
                        statement_from_string(
                            f"{layout.work_tile_smem}[cutlass.Int32(3)] = "
                            f"(cutlass.Int32(1) if {work_tile_var}.is_valid_tile "
                            f"else cutlass.Int32(0))"
                        ),
                    ]
                )
            )

        # Sentinel publish after the loop exits: producer-only writes
        # gated on lane 0, then the producer arrive on the full
        # barrier (so the last consumer iteration sees an invalid
        # tile and exits the consumer loop).
        def sentinel_publish_stmts() -> list[ast.stmt]:
            return publish.publish(
                publish.leader_stmts(
                    [
                        statement_from_string(
                            f"{layout.work_tile_smem}[cutlass.Int32({i})] = "
                            "cutlass.Int32(0)"
                        )
                        for i in range(4)
                    ]
                )
            )

        def per_tile_body(*, publish_if: str | None = None) -> list[ast.stmt]:
            if publish_if is None:
                return [
                    *self._tcgen05_guard_logical_work(
                        work_tile_var, publish_current_tile_stmts()
                    ),
                    *sched.advance_stmts(),
                ]
            return [
                *self._tcgen05_guard_logical_work(
                    work_tile_var,
                    [
                        create(
                            ast.If,
                            test=expr_from_string(publish_if),
                            body=publish_current_tile_stmts(),
                            orelse=[],
                        )
                    ],
                ),
                *sched.advance_stmts(),
            ]

        # Producer loop: while the current work tile is valid, publish
        # it and advance to the next. The final sentinel publish (with
        # ``is_valid=False``) happens *outside* the loop so the
        # consumer warps see exactly one trailing invalid arrival
        # after the last valid tile. CuTe DSL forbids ``break`` inside
        # ``@cute.kernel`` so the loop test runs on the
        # freshly-fetched ``work_tile_var``.
        prelude: list[ast.stmt] = [
            persistent_tile_scheduler_params_stmt(
                sched_params_var,
                self._tcgen05_persistent_tile_sched_params_args(
                    cluster_m=layout.cluster_m, cluster_n=layout.cluster_n
                ),
            ),
            *sched.create_static_stmts(sched_params_var),
        ]

        full_edge_split = (
            plan.tma_store_full_tiles_only
            and device_function.cute_state.has_tcgen05_epi_role_full_edge_split
        )
        if full_edge_split:
            full_tile_var = device_function.new_var("tcgen05_scheduler_warp_full_tile")
            full_tile_expr = self._tcgen05_output_full_tile_expr_for_work_tile(
                work_tile_var
            )
            # The split scheduler scans the same static tile space twice:
            # first publishing interior full tiles (that pass, its sentinel
            # and the scheduler reset are the role's prelude), then
            # publishing fringe edge tiles.
            prelude.extend(
                [
                    create(
                        ast.While,
                        test=expr_from_string(sched.loop_test),
                        body=[
                            statement_from_string(
                                f"{full_tile_var} = {full_tile_expr}"
                            ),
                            *per_tile_body(publish_if=full_tile_var),
                        ],
                        orelse=[],
                    ),
                    *sentinel_publish_stmts(),
                    *sched.create_static_stmts(sched_params_var),
                ]
            )
            item = [
                statement_from_string(f"{full_tile_var} = {full_tile_expr}"),
                *per_tile_body(publish_if=f"not {full_tile_var}"),
            ]
        else:
            item = per_tile_body()
        return RoleItemLoop(
            self._tcgen05_scheduler_role_predicate(),
            prelude,
            sched.loop_test,
            body=item,
            tail=sentinel_publish_stmts(),
        ).build()

    def _build_scheduler_warp_role_local_while_clc(
        self,
        device_function: DeviceFunction,
        layout: Tcgen05PersistentProgramIDs._Tcgen05PersistentLayout,
    ) -> ast.stmt:
        """G2-H: CLC-driven scheduler-warp body (cute_plan.md).

        Replaces the ``StaticPersistentTileScheduler.create`` +
        ``advance_to_next_work``/``get_current_work`` pattern with a
        ``nvvm.clusterlaunchcontrol_try_cancel`` query per
        persistent-loop iteration. The CLC instruction asynchronously
        writes a 4 × Int32 response to the SMEM buffer allocated by
        ``_emit_clc_smem_setup`` (in ``cute_mma._codegen_cute_mma``);
        each response slot decodes to ``(bidx, bidy, bidz, valid)``
        via ``cute.arch.clc_response``.

        Topology:

        - ``clc_direct_multicast`` (unpadded, ungrouped, unbatched
          ``CtaGroup.TWO`` kernels): consumer roles start Tile 0 directly from
          ``StaticPersistentTileScheduler.initial_work_tile_info()``; CTA 0's
          scheduler warp issues hardware multicast
          ``cute.arch.issue_clc_query(..., multicast=True)`` on a
          ``PipelineClcFetchAsync`` pipeline so hardware delivers each
          16-byte response directly into every CTA's local ``Uint128`` slot
          without a work-tile mailbox or ``_cute_store_shared_remote_x4``, and
          consumer warps release via ``elect_one()`` (arrival count =
          ``consumer_warps * cluster_size``).
        - Mailbox fallback (``cluster_m == 1``, grouped/row-union/padded
          schedules, C-input/store warps, or ``warp_leader`` wait mode):
          mirrors Quack's ``_fetch_next_work_idx`` CLC branch — for
          ``cluster_m == 1`` each CTA queries and publishes locally; for
          ``cluster_m > 1`` only the leader CTA queries ``nomulticast`` and
          broadcasts to peer mailboxes via ``_cute_store_shared_remote_x4``
          while all consumer lanes release to the leader's empty barrier.

        cluster_m collapse: the publish writes the per-CTA M
        coordinate into each peer's mailbox by adding
        ``peer_cta_rank_in_cluster_m`` to the CLC response's
        ``bidx`` (which encodes the *first* CTA of the next
        cluster). The consumer's ``// cluster_m`` collapse in
        ``_tcgen05_logical_m_coord_expr`` then converts back to
        the cluster-level virtual_pid for tile distribution.
        """
        plan = self._tcgen05_plan()
        assert plan is not None and plan.has_scheduler_warp and plan.is_clc_persistent
        row_union_clc = plan.row_union is not None and plan.row_union.linear_record_clc
        linear_record_clc = (
            self._scheduler_family() is SchedulerFamily.GROUPED_RUNTIME_CLC
            or row_union_clc
        )
        sched_plan = self._tcgen05_sched_pipeline_plan()
        assert sched_plan is not None
        if device_function.cute_state.tcgen05.clc_direct_multicast:
            assert self._scheduler_family() is SchedulerFamily.CLC
            assert not self.tcgen05_swizzle_pads_dim1(
                self._tcgen05_l2_swizzle_size(),
                cluster_n=self._tcgen05_cluster_n(),
            ), (
                "clc_direct_multicast requires an unpadded CLC grid so every "
                "launched cluster has a valid Tile 0"
            )
            assert sched_plan.clc_multicast and sched_plan.clc_response_smem_ptr
            clc_pipeline = sched_plan.pipeline
            clc_producer_state = sched_plan.producer_state
            clc_consumer_state = sched_plan.consumer_state
            clc_response_ptr = sched_plan.clc_response_smem_ptr
            clc_throttle_barrier = (
                device_function.cute_state.tcgen05.clc_throttle_barrier
            )
            bidx_var = device_function.new_var("tcgen05_clc_bidx")
            bidy_var = device_function.new_var("tcgen05_clc_bidy")
            bidz_var = device_function.new_var("tcgen05_clc_bidz")
            valid_var = device_function.new_var("tcgen05_clc_valid")
            scheduler_predicate = (
                f"({self._tcgen05_scheduler_role_predicate()}) "
                "and cute.arch.make_warp_uniform("
                "cute.arch.block_idx_in_cluster()) == cutlass.Int32(0)"
            )
            # Invariant: on an unpadded dense CLC grid (`grid_z ==
            # num_work_clusters`), every launched cluster has a valid Tile 0,
            # so consumers always enter their loop and consume at least one
            # CLC query (Tile 1 or the exit sentinel).
            mcast_prelude: list[ast.stmt] = [
                statement_from_string("cute.arch.griddepcontrol_wait()"),
                statement_from_string(f"{valid_var} = cutlass.Int32(1)"),
            ]
            mcast_body: list[ast.stmt] = [
                *(
                    [statement_from_string(f"{clc_throttle_barrier}.arrive_and_wait()")]
                    if clc_throttle_barrier
                    else []
                ),
                statement_from_string(
                    f"{clc_pipeline}.producer_acquire({clc_producer_state})"
                ),
                statement_from_string("cute.arch.sync_warp()"),
                statement_from_string(
                    "with cute.arch.elect_one():\n"
                    f"    cute.arch.issue_clc_query("
                    f"{clc_pipeline}.producer_get_barrier({clc_producer_state}), "
                    f"{clc_response_ptr} + {clc_producer_state}.index, "
                    "multicast=True)"
                ),
                statement_from_string(
                    f"{clc_pipeline}.consumer_wait({clc_consumer_state})"
                ),
                statement_from_string(
                    f"({bidx_var}, {bidy_var}, {bidz_var}, {valid_var}) = "
                    f"cute.arch.clc_response({clc_response_ptr} + {clc_consumer_state}.index)"
                ),
                statement_from_string("cute.arch.fence_view_async_shared()"),
                statement_from_string(emit_pipeline_advance(clc_consumer_state)),
                statement_from_string(emit_pipeline_advance(clc_producer_state)),
            ]
            mcast_tail: list[ast.stmt] = [
                statement_from_string(
                    f"{clc_pipeline}.producer_tail({clc_producer_state})"
                ),
                statement_from_string("cute.arch.sync_warp()"),
            ]
            return RoleItemLoop(
                scheduler_predicate,
                mcast_prelude,
                f"{valid_var} != cutlass.Int32(0)",
                body=mcast_body,
                tail=mcast_tail,
            ).build()
        sched_pipeline = sched_plan.pipeline
        sched_producer_state = sched_plan.producer_state
        sched_consumer_state = sched_plan.consumer_state
        clc_response_smem_ptr = sched_plan.clc_response_smem_ptr
        clc_mbar_smem_ptr = sched_plan.clc_mbar_smem_ptr
        clc_mbar_phase = sched_plan.clc_mbar_phase
        assert clc_response_smem_ptr and clc_mbar_smem_ptr and clc_mbar_phase, (
            "CLC scheduler-warp body requires sched plan SMEM/mbarrier "
            "names; was _new_tcgen05_sched_pipeline_plan called with "
            "use_clc=True?"
        )

        # Per-iteration response decoded into named locals so the
        # publish writes are linear and easy to read in generated
        # code.
        bidx_var = device_function.new_var("tcgen05_clc_bidx")
        bidy_var = device_function.new_var("tcgen05_clc_bidy")
        bidz_var = device_function.new_var("tcgen05_clc_bidz")
        valid_var = device_function.new_var("tcgen05_clc_valid")
        # Initial work-tile coordinates come from the launcher's
        # ``block_idx()`` so the first iteration runs the cluster
        # the launcher placed this CTA in. Subsequent iterations
        # come from the CLC response, with the per-CTA offset added
        # back in the publish step.
        cluster_bidx_var = device_function.new_var("tcgen05_clc_cluster_bidx")
        cluster_bidy_var = device_function.new_var("tcgen05_clc_cluster_bidy")
        cluster_bidz_var = device_function.new_var("tcgen05_clc_cluster_bidz")

        # CLC mbarrier init: ``mbarrier_init(addr, 1)`` arms the
        # barrier with arrival count 1 (only the CLC issuer arrives).
        # Followed by ``mbarrier_init_fence`` + ``sync_warp`` per
        # Quack's ``_init_clc_mbarrier`` pattern. Gate on lane 0 so
        # only one thread runs the init op; the fence/sync make the
        # init visible to the other 31 lanes.
        clc_init_block: list[ast.stmt] = [
            create(
                ast.If,
                test=expr_from_string(_LEADER_PREDICATE),
                body=[
                    statement_from_string(
                        f"cute.arch.mbarrier_init({clc_mbar_smem_ptr}, 1)"
                    ),
                ],
                orelse=[],
            ),
            statement_from_string("cute.arch.mbarrier_init_fence()"),
            statement_from_string("cute.arch.sync_warp()"),
        ]

        # Initial cluster coordinates: decode block_idx[2] -> tile_idx
        # via ``StaticPersistentTileScheduler.create``. This matches
        # the persistent-grid encoding the launch grid uses
        # (``(cluster_m, 1, num_clusters)``) — block_idx[0] is the
        # CTA-in-cluster offset and block_idx[2] is the linear
        # cluster id, so the static scheduler's
        # ``_get_current_work_for_linear_idx`` is the right decoder.
        # CLC's response also returns CTAIDs in this coordinate
        # system (``bidz`` is the cluster id, ``bidx`` is the CTA
        # within cluster), so we can use the same decoder for
        # subsequent CLC responses by setting up a fresh
        # ``StaticPersistentTileScheduler`` from the CLC bidx/bidy/bidz.
        #
        # ``valid_var`` is Int32 because ``cute.arch.clc_response``
        # returns Int32 for the valid flag. The CuTe DSL's while-region
        # type-checker rejects type changes between iterations.
        initial_sched: StaticSchedulerHandle | None = None
        if linear_record_clc:
            clc_initial_block = [
                # The runtime table has exactly one row per launched cluster.
                # Keep the raw z CTAID as the record index; the x CTAID differs
                # between the two peers and must not participate in table lookup.
                statement_from_string(f"{cluster_bidx_var} = cutlass.Int32(0)"),
                statement_from_string(f"{cluster_bidy_var} = cutlass.Int32(0)"),
                statement_from_string(
                    f"{cluster_bidz_var} = cutlass.Int32(cute.arch.block_idx()[2])"
                ),
                statement_from_string(f"{valid_var} = cutlass.Int32(1)"),
            ]
        else:
            sched_params_var = device_function.new_var(
                "tcgen05_clc_initial_sched_params"
            )
            initial_sched = StaticSchedulerHandle(
                device_function.new_var("tcgen05_clc_initial_sched"),
                device_function.new_var("tcgen05_clc_initial_work_tile"),
            )
            work_tile_var = initial_sched.work_tile_var
            clc_initial_block = [
                # Build the persistent tile-scheduler params for the
                # initial decode. ``layout.cluster_m/n`` agrees with the
                # launch grid's cluster shape ``(cluster_m, cluster_n, 1)``.
                persistent_tile_scheduler_params_stmt(
                    sched_params_var,
                    self._tcgen05_persistent_tile_sched_params_args(
                        cluster_m=layout.cluster_m, cluster_n=layout.cluster_n
                    ),
                ),
                *initial_sched.create_static_stmts(sched_params_var),
                # Bind the initial cluster coords from the static
                # scheduler's decode. ``tile_idx[0]`` is already the
                # per-CTA M coordinate (= cluster_id_m * cluster_m +
                # cta_in_cluster_m) since the static scheduler folds the
                # cta_in_cluster offset in via
                # ``_get_current_work_for_linear_idx``.
                statement_from_string(
                    f"{cluster_bidx_var} = {work_tile_var}.tile_idx[0]"
                ),
                statement_from_string(
                    f"{cluster_bidy_var} = {work_tile_var}.tile_idx[1]"
                ),
                statement_from_string(
                    f"{cluster_bidz_var} = {work_tile_var}.tile_idx[2]"
                ),
                # Initial valid flag: the scheduler warp only runs if
                # the launcher placed it on a valid cluster. The CLC
                # query handles invalidation for subsequent waves.
                statement_from_string(
                    f"{valid_var} = cutlass.Int32(1) "
                    f"if {work_tile_var}.is_valid_tile else cutlass.Int32(0)"
                ),
            ]

        # Per-tile publish: write (bidx, bidy, bidz, valid) into the
        # work-tile mailbox.
        #
        # cluster_m == 1: leader writes its own local mailbox; consumer
        # waits on local empty mbar (per-CTA pipeline).
        # cluster_m  > 1: leader broadcasts to every peer CTA's mailbox
        # via ``_cute_store_shared_remote_x4`` and arms each peer's
        # full mbar with ``mbarrier_arrive_and_expect_tx``. Consumer
        # arrivals are routed to leader's empty mbar via
        # ``consumer_mask=Int32(0)`` (the cluster-leader topology set
        # up in ``cute_mma._codegen_cute_mma`` for the CLC path).
        #
        # ``producer_acquire`` is **per-thread** (its underlying
        # ``mbarrier.wait`` PTX stalls each issuing thread until the
        # phase flips), so every lane of the scheduler warp must call
        # it; gating it under a ``if lane_idx == 0`` would only stall
        # lane 0 and let the other 31 lanes race ahead, breaking the
        # producer/consumer handshake. Mirrors Quack's
        # ``write_work_tile_to_smem`` in
        # ``quack/quack/tile_scheduler.py`` which calls
        # ``producer_acquire`` on the full warp before the per-lane
        # ``if lane_idx < cluster_size`` branch.
        # Pre-declare the cluster-broadcast variable names so pyrefly
        # sees them defined unconditionally; their usage stays inside
        # ``if layout.cluster_m > 1`` branches below.
        sched_barrier_ptr = ""
        sched_peer_rank = ""
        sched_peer_m = ""
        staged_work_tile_mailbox = self._tcgen05_uses_staged_work_tile_mailbox()
        producer_barrier_state = (
            sched_producer_state if staged_work_tile_mailbox else sched_consumer_state
        )
        producer_smem_ptr = self._tcgen05_work_tile_producer_smem_ptr(layout)
        # Full cluster size for the leader broadcast: with cluster_n > 1 the
        # CLC leader must feed every CTA in the (cluster_m x cluster_n)
        # cluster, publishing each peer's own (M, N) tile coordinates.
        # CUDA cluster ranks are x-fastest, so peer rank r sits at
        # ``(r % cluster_m, r // cluster_m)`` in the cluster.
        sched_cluster_size = layout.cluster_m * layout.cluster_n
        # A fallback pair's leader feeds its own two CTAs (``fallback_cluster``).
        sched_fan_out = fallback_cluster_select(
            device_function, sched_cluster_size, layout.cluster_m
        )
        if layout.cluster_m > 1:
            sched_barrier_ptr = device_function.new_var("tcgen05_clc_sched_barrier_ptr")
            sched_peer_rank = device_function.new_var("tcgen05_clc_sched_peer_rank")
            sched_peer_m = device_function.new_var("tcgen05_clc_sched_peer_m")
            if layout.cluster_n > 1:
                sched_peer_n = device_function.new_var("tcgen05_clc_sched_peer_n")
                peer_coord_stmts = [
                    statement_from_string(
                        f"{sched_peer_m} = "
                        f"{sched_peer_rank} % cutlass.Int32({layout.cluster_m})"
                    ),
                    statement_from_string(
                        f"{sched_peer_n} = "
                        f"{sched_peer_rank} // cutlass.Int32({layout.cluster_m})"
                    ),
                ]
                publish_bidy_expr = f"{cluster_bidy_var} + {sched_peer_n}"
            else:
                peer_coord_stmts = [
                    statement_from_string(f"{sched_peer_m} = {sched_peer_rank}")
                ]
                publish_bidy_expr = cluster_bidy_var
            publish_bidx_expr = (
                "cutlass.Int32(0)"
                if row_union_clc
                else f"{cluster_bidx_var} + {sched_peer_m}"
            )
            if row_union_clc:
                publish_bidy_expr = "cutlass.Int32(0)"
        else:
            peer_coord_stmts = []
            publish_bidx_expr = cluster_bidx_var
            publish_bidy_expr = cluster_bidy_var

        def publish_warp_stmts(
            values: tuple[str, str, str, str], peer_coord_stmts: list[ast.stmt]
        ) -> list[ast.stmt]:
            """Publish ``values`` (bidx, bidy, bidz, valid) into the mailbox.

            Every lane runs ``producer_acquire`` (its ``mbarrier.wait`` must
            stall the whole warp).  cluster_m > 1: the warp computes the
            uniform barrier pointer and its lane id, then lanes
            ``< cluster_size`` each arm one peer CTA's full barrier and
            broadcast the values into that peer's mailbox
            (``_cute_store_shared_remote_x4``); lanes ``cluster_size..31``
            no-op past the branch.  cluster_m == 1: lane 0 writes the local
            mailbox and commits.
            """
            acquire = statement_from_string(
                f"{sched_pipeline}.producer_acquire({sched_producer_state})"
            )
            if layout.cluster_m > 1:
                return [
                    acquire,
                    # Remote stores arm the current full barrier, matching
                    # Quack's PipelineState pairing and the clustered static
                    # mailbox bridge.
                    statement_from_string(
                        f"{sched_barrier_ptr} = "
                        f"{sched_pipeline}.producer_get_barrier({producer_barrier_state})"
                    ),
                    statement_from_string(f"{sched_peer_rank} = cute.arch.lane_idx()"),
                    create(
                        ast.If,
                        test=expr_from_string(
                            f"{sched_peer_rank} < cutlass.Int32({sched_fan_out})"
                        ),
                        body=[
                            *peer_coord_stmts,
                            statement_from_string(
                                "cute.arch.mbarrier_arrive_and_expect_tx("
                                f"{sched_barrier_ptr}, 16, {sched_peer_rank})"
                            ),
                            statement_from_string(
                                f"_cute_store_shared_remote_x4({', '.join(values)}, "
                                f"smem_ptr={producer_smem_ptr}, "
                                f"mbar_ptr={sched_barrier_ptr}, "
                                f"peer_cta_rank_in_cluster={sched_peer_rank})"
                            ),
                        ],
                        orelse=[],
                    ),
                ]
            return [
                acquire,
                create(
                    ast.If,
                    test=expr_from_string(_LEADER_PREDICATE),
                    body=[
                        *(
                            statement_from_string(
                                f"{self._tcgen05_work_tile_producer_slot(layout, i)} = "
                                f"{value}"
                            )
                            for i, value in enumerate(values)
                        ),
                        statement_from_string(
                            f"{sched_pipeline}.producer_commit({sched_producer_state})"
                        ),
                    ],
                    orelse=[],
                ),
            ]

        per_tile_publish_warp = publish_warp_stmts(
            (publish_bidx_expr, publish_bidy_expr, cluster_bidz_var, valid_var),
            peer_coord_stmts,
        )

        # CLC query block: arm + issue + wait + decode. Quack's
        # pattern: lane 0 of the leader CTA's scheduler warp issues
        # the query, all 32 lanes of that warp wait, then
        # ``cute.arch.clc_response`` reads back from SMEM. ``try_cancel``
        # cancels exactly one cluster per call, so issuance is gated
        # to leader CTA only for ``cluster_m > 1``.
        # Update cluster coordinate locals so the next iteration's
        # publish uses the just-decoded response.
        #
        # CLC returns the CTAID of the canceled cluster's first CTA
        # in (bidx, bidy, bidz). With Helion's launch grid
        # ``(cluster_m, 1, num_clusters)`` the first CTA of cluster N
        # has CTAID ``(0, 0, N)``, so ``bidz`` IS the cluster id.
        # Reuse the existing ``StaticPersistentTileScheduler`` to
        # decode that cluster id back to per-CTA tile coordinates by
        # writing ``_current_work_linear_idx`` and calling
        # ``get_current_work()``. This matches what the static path
        # would have computed for the same cluster id, so the
        # consumer's ``virtual_pid = work_tile_smem[0] // cluster_m``
        # collapse continues to work.
        clc_helper_call = "_cute_issue_clc_query_nomulticast"
        # Throttled pacing: wait for the TMA-load warp's per-tile credit
        # (``cute_mma._tcgen05_clc_throttle_credit``) before each query.
        clc_throttle_barrier = device_function.cute_state.tcgen05.clc_throttle_barrier
        clc_query_preamble = [
            statement_from_string("cute.arch.sync_warp()"),
            *(
                [statement_from_string(f"{clc_throttle_barrier}.arrive_and_wait()")]
                if clc_throttle_barrier
                else []
            ),
        ]
        clc_query_block = [
            create(
                ast.If,
                test=expr_from_string(_LEADER_PREDICATE),
                body=[
                    statement_from_string(
                        f"cute.arch.mbarrier_arrive_and_expect_tx("
                        f"{clc_mbar_smem_ptr}, 16)"
                    ),
                    statement_from_string(
                        f"{clc_helper_call}("
                        f"{clc_mbar_smem_ptr}, {clc_response_smem_ptr})"
                    ),
                ],
                orelse=[],
            ),
            statement_from_string("cute.arch.sync_warp()"),
            statement_from_string(
                f"cute.arch.mbarrier_wait({clc_mbar_smem_ptr}, {clc_mbar_phase})"
            ),
            statement_from_string(
                f"{clc_mbar_phase} = {clc_mbar_phase} ^ cutlass.Int32(1)"
            ),
            statement_from_string(
                f"({bidx_var}, {bidy_var}, {bidz_var}, {valid_var}) = "
                f"cute.arch.clc_response({clc_response_smem_ptr})"
            ),
            statement_from_string("cute.arch.fence_view_async_shared()"),
        ]
        if linear_record_clc:
            clc_query_block.extend(
                [
                    statement_from_string(f"{cluster_bidx_var} = {bidx_var}"),
                    statement_from_string(f"{cluster_bidy_var} = {bidy_var}"),
                    statement_from_string(f"{cluster_bidz_var} = {bidz_var}"),
                ]
            )
        else:
            assert initial_sched is not None
            next_work_tile_var = device_function.new_var("tcgen05_clc_next_work_tile")
            clc_query_block.extend(
                [
                    statement_from_string(
                        f"{initial_sched.sched_var}._current_work_linear_idx = "
                        f"{bidz_var}"
                    ),
                    *(
                        # The cancelled unit's N lane: a fallback pair takes
                        # one lane of a 2x2 slot (``block_idx.y``); a
                        # 4-CTA cluster's response names lane 0.
                        [
                            statement_from_string(
                                f"{initial_sched.sched_var}.cta_id_in_cluster = ("
                                f"cutlass.Int32(0), {bidy_var} % cutlass.Int32({layout.cluster_n}), "
                                "cutlass.Int32(0))"
                            )
                        ]
                        if self._tcgen05_fallback_cluster()
                        else []
                    ),
                    statement_from_string(
                        f"{next_work_tile_var} = "
                        f"{initial_sched.sched_var}.get_current_work()"
                    ),
                    statement_from_string(
                        f"{cluster_bidx_var} = {next_work_tile_var}.tile_idx[0]"
                    ),
                    statement_from_string(
                        f"{cluster_bidy_var} = {next_work_tile_var}.tile_idx[1]"
                    ),
                    statement_from_string(
                        f"{cluster_bidz_var} = {next_work_tile_var}.tile_idx[2]"
                    ),
                ]
            )

        # ``per_tile_publish_warp`` already does its own per-lane
        # gating internally (lane-0-only commit for cluster_m=1, the
        # ``lane_idx < cluster_m`` per-peer broadcast for cluster_m>1).
        # Inserting another leader-only ``if`` around it would gate
        # the entire publish to lane 0 and either skip the broadcast
        # to peer CTAs or stall only lane 0 on ``producer_acquire``.
        publish_and_pace = [
            *per_tile_publish_warp,
            statement_from_string(emit_pipeline_advance(sched_producer_state)),
            *clc_query_preamble,
        ]
        padding = self._tcgen05_clc_padding_predicate(cluster_bidy_var)
        if padding is not None:
            # Publish only logical tiles (``_tcgen05_clc_padding_predicate``)
            # and query straight past a padding slot: the warp-uniform test
            # skips the throttle wait with the publish, since the TMA-load
            # warp arrives once per tile it receives.
            #
            #     if tcgen05_clc_cluster_bidy < (50272 + 255) // 256:
            #         <publish, advance, throttle wait>
            #     <try_cancel query, decode the next cluster>
            publish_and_pace = [
                create(
                    ast.If,
                    test=expr_from_string(padding),
                    body=publish_and_pace,
                    orelse=[],
                )
            ]
        per_tile_body = [
            *publish_and_pace,
            *clc_query_block,
            statement_from_string("cute.arch.sync_warp()"),
        ]

        # PDL (programmatic dependent launch) hand-off: the scheduler
        # warp must wait for the prior kernel before reading CLC state.
        # ``cute.arch.clc_response`` returns ``valid=0`` if the
        # ``griddepcontrol`` chain isn't established. Quack calls this
        # in the scheduler-warp body (see
        # ``quack/quack/gemm_sm100.py``: ``if const_expr(self.use_pdl):
        # cute.arch.griddepcontrol_wait()`` inside
        # ``if warp_idx == self.scheduler_warp_id:``). Without this the
        # CLC query reliably returns invalid on the very first call,
        # so the persistent loop terminates after iteration 0 and the
        # kernel produces only the initial-tile output.
        prelude: list[ast.stmt] = [
            statement_from_string("cute.arch.griddepcontrol_wait()"),
            *clc_init_block,
            *clc_initial_block,
        ]
        # Sentinel publish after the loop exits so the consumer warps'
        # last-iteration wait sees an invalid tile and exits. The
        # sentinel mirrors the in-loop publish exactly: cluster_m>1
        # broadcasts ``(0, 0, 0, valid=0)`` to every peer CTA via
        # ``_cute_store_shared_remote_x4``; cluster_m=1 writes
        # locally. ``producer_acquire`` runs on every lane.
        sentinel_warp = publish_warp_stmts(("cutlass.Int32(0)",) * 4, [])
        tail = [
            *sentinel_warp,
            statement_from_string(emit_pipeline_advance(sched_producer_state)),
            # Quack drains the scheduler pipeline from the whole scheduler
            # warp after publishing the invalid work tile. Helion's
            # scheduler warp does not consume its own mailbox, so tail here
            # waits for consumer roles to release the sentinel before the
            # scheduler role exits.
            statement_from_string(
                f"{sched_pipeline}.producer_tail({sched_producer_state})"
            ),
            statement_from_string("cute.arch.sync_warp()"),
        ]

        # cluster_m>1: gate the CLC body to leader CTA only (Quack
        # pattern). Non-leader CTAs' scheduler warps idle while the
        # leader broadcasts to every peer's mailbox via
        # ``_cute_store_shared_remote_x4``. The non-leader scheduler
        # warps' consumer-side wait/release is unaffected because the
        # leader's broadcast arms each peer's full mbar via cross-CTA
        # ``mbarrier_arrive_and_expect_tx``, and the leader's
        # ``producer_acquire`` waits on the cluster-routed empty mbar
        # (set up via ``consumer_mask_to_leader=True`` in
        # ``cute_mma._codegen_cute_mma`` for the CLC path).
        scheduler_predicate = self._tcgen05_scheduler_role_predicate()
        if layout.cluster_m > 1:
            scheduler_predicate = (
                f"({scheduler_predicate}) "
                "and cute.arch.make_warp_uniform("
                "cute.arch.block_idx_in_cluster()) == cutlass.Int32(0)"
            )
        # Producer loop: publish the current tile and then query the next one.
        # CuTe DSL forbids ``break`` so the loop test is on the
        # dynamically-updated ``valid_var``.
        # ``valid_var`` is Int32 because ``cute.arch.clc_response``
        # returns Int32 for the valid flag — comparing against 0
        # keeps the test type-stable across iterations.
        return RoleItemLoop(
            scheduler_predicate,
            prelude,
            f"{valid_var} != cutlass.Int32(0)",
            body=per_tile_body,
            tail=tail,
        ).build()

    def _build_c_input_warp_role_local_while(
        self,
        device_function: DeviceFunction,
        layout: Tcgen05PersistentProgramIDs._Tcgen05PersistentLayout,
        *,
        shared_body_extracted: list[ast.stmt] | None = None,
        tile_phase: str = "all",
        inline_aux_only: bool = False,
    ) -> ast.stmt | list[ast.stmt]:
        """Build the C-input warp's role-local while
        (``cute_plan.md`` §7.5.3.2 producer-body split).

        Workstream A Stage 5 (cycle 94, the merge): when ``inline_aux_only`` is
        set, this does NOT build a self-contained role-local while (which would
        be a second sched-pipeline consumer on the warp). Instead it returns the
        per-tile aux GMEM->SMEM producer body (``list[ast.stmt]``) for the
        CALLER to inject into the (widened) epilogue role-local while on the
        STORE warp, which already owns the single per-warp sched-pipeline
        handshake. This is how the store/epi-load warp does BOTH the early
        residual load and the late TMA-D store drain in one loop at 8 warps. No
        post-loop producer tail is returned (the aux producer_state advance is
        inside the shared loop's store-warp branch, so a post-loop tail would
        hit an IR domination error; the boundary drain is unnecessary because
        the consumers release all stages by loop exit). ``inline_aux_only`` uses
        the post-L2 ``tile_offset_0/1`` coords (always present in the epi loop's
        dependency stmts), so it asserts the post-L2 path.

        Active when the matmul plan has ``c_input_warp_count > 0``
        AND the forward FX walker discovered one or more
        auxiliary-tensor descriptors. The C-input warp participates
        in the scheduler-broadcast pipeline as a *consumer* of
        ``sched_pipeline`` (per-tile coord broadcast) and as a
        *producer* of the ``c_pipeline_aux`` SMEM aux ring
        (one cooperative ``cute.copy(GMEM_aux, SMEM_aux[stage])``
        per output tile per descriptor).

        Per-tile body:

        1. ``sched_pipeline.consumer_wait`` + valid-flag read
           (shared with ``_build_role_local_while_with_scheduler``
           via ``_build_sched_pipeline_consumer_{wait,release}_block``).
        2. ``virtual_pid_var`` write decomposed from
           ``work_tile_smem`` (downstream M / N tile coords used
           by the per-descriptor aux GMEM-tile builder).
        3. On the production post-L2 path,
           ``sched_pipeline.consumer_release`` runs after those
           coordinates are materialized, before aux staging, so the
           scheduler warp can run ahead. The defensive no-post-L2
           fallback keeps the release at the bottom because that path
           still reads the scheduler SMEM mailbox in the aux setup.
        4. Per output tile, build the per-CTA aux GMEM region:
           ``cute.local_tile(host_aux, (bm_per_cta, bn),
           (tile_m, tile_n))`` where
           ``bm_per_cta = bm // cluster_m`` under
           ``use_2cta_instrs`` (otherwise ``bm``). For rank-1
           trailing-axis broadcast aux the M extent is also
           ``bm_per_cta``. ``flat_divide(epi_tile)`` +
           ``group_modes(2, rank)`` to expose a flat subtile
           axis whose extent matches the consumer's per-CTA
           subtile count.
        5. Build the SIMT cooperative ``TiledCopy`` once per
           descriptor, deriving a 32-thread ordered layout from the actual
           epilogue tile and dtype (preferring M4/N8 only when it fits), with a
           ``(1, vector_elements)`` value layout (up to 128 bits, reduced
           when the tile requires it) and a
           ``CopyUniversalOp`` atom. ``get_slice(lane_idx)``
           per lane.
        6. Per subtile (``cutlass.range(subtile_count,
           unroll_full=True)``): ``producer_acquire(state)`` →
           per descriptor build the per-subtile GMEM slice and
           SMEM stage slice and issue
           ``cute.copy(tiled_copy, gmem_part, smem_part)`` →
           ``cute.arch.sync_warp()`` → ``cute.arch.fence_acq_rel_cta()``
           (so the consumer's generic SMEM reads after
           ``consumer_wait`` see the producer's stores —
           ``mbarrier.arrive`` from ``AsyncThread`` has relaxed
           memory semantics and does not fence by itself) →
           ``c_pipeline_aux.producer_commit(state)`` →
           ``state.advance()``.
        7. The sentinel-publish wait remains at the bottom. On the
           defensive no-post-L2 fallback, the delayed
           ``sched_pipeline.consumer_release`` runs just before this
           wait.

        The producer-side and consumer-side flip
        (in ``memory_ops._aux_subtile_load_source`` /
        ``_aux_tile_setup_lines``) MUST land in the same commit:
        a partial-handshake state deadlocks once a CTA wraps the
        pipeline depth (an early-2a variant of this builder
        emitted producer barriers without consumer releases; with
        ``num_stages=2`` the third ``producer_acquire`` blocks
        forever — see the cycle-2a docstring in
        ``TestCuteTcgen05AuxPipelineCycle2a``).
        """
        plan = self._tcgen05_plan()
        # The aux producer runs on the C-input warp normally; under the cycle-94
        # merge (``inline_aux_only``) it runs on the store warp instead, so the
        # producer-warp invariant is "C-input OR store warp present".
        assert plan is not None and (plan.has_c_input_warp or plan.has_store_warp), (
            "aux producer body requires a matmul plan with a C-input or store warp"
        )
        c_input_aux_tensor_descriptors = plan.c_input_aux_tensor_descriptors
        assert c_input_aux_tensor_descriptors, (
            "C-input role-local while requires non-empty exact-shape aux "
            "descriptors (producer-body split gate must be open)"
        )
        # Aux pipeline plan: the matmul-plan gate that admits this
        # builder also fires the pipeline allocation in
        # ``cute_mma._codegen_cute_mma``, so a non-None plan is
        # the invariant we rely on once the gate is open. The
        # assert catches a future gate-skew between
        # ``has_c_input_warp + c_input_aux_tensor_descriptors`` and the
        # cute_mma allocator rather than producing a half-allocated
        # kernel.
        aux_pipeline_plan = device_function.cute_state.tcgen05.aux_pipeline_plan
        assert aux_pipeline_plan is not None, (
            "C-input role-local while requires a registered "
            "aux pipeline plan; was cute_state.register_tcgen05_aux_pipeline_plan "
            "called by _codegen_cute_mma?"
        )
        assert len(aux_pipeline_plan.rings) == len(c_input_aux_tensor_descriptors), (
            "C-input role-local while: aux pipeline plan must have one "
            "ring per staged matmul-plan aux descriptor"
        )
        aux_requires_full_tile = plan.tma_store_full_tiles_only

        valid_var = device_function.new_var("tcgen05_c_input_warp_valid")
        c_input_axis_count = len(self._tcgen05_scheduler_axes())
        snapshot = (
            None
            if inline_aux_only
            else _SchedMailboxSnapshot.create(
                device_function,
                "tcgen05_c_input_warp",
                ()
                if aux_requires_full_tile and tile_phase == "edge"
                else tuple(range(c_input_axis_count)),
                remote_release=self._tcgen05_sched_releases_to_leader(),
            )
        )
        handshake = self._sched_consumer_handshake(layout, valid_var, snapshot)

        if aux_requires_full_tile and tile_phase == "edge":
            # Edge epilogues use the SIMT direct-GMEM aux path. The C-input
            # warp still participates in the scheduler pipeline so the
            # producer's consumer-arrival count remains balanced, but each
            # edge iteration is purely the sched-pipeline handshake: wait for
            # the broadcast, release it, then wait for the next one.
            return RoleItemLoop(
                self._tcgen05_c_input_role_predicate(),
                handshake.wait(),
                valid_var,
                item_head=handshake.release(),
                item_tail=handshake.wait(),
                tail=handshake.release(),
            ).build()

        mailbox_slots = [
            snapshot.fields[i]
            if snapshot is not None
            else self._tcgen05_work_tile_slot(layout, i)
            for i in range(c_input_axis_count)
        ]
        coord_terms, pair_axis = self._tcgen05_mailbox_coord_terms(mailbox_slots)
        linear_pid_expr = self._tcgen05_linear_virtual_pid_from_coords_expr(
            coord_terms,
            pair_axis=pair_axis,
            count_dtype=self.grouped_count_dtype(self.l2_group_size),
        )
        sched_coord_0 = coord_terms[0] if len(coord_terms) > 0 else "cutlass.Int32(0)"
        sched_coord_1 = coord_terms[1] if len(coord_terms) > 1 else "cutlass.Int32(0)"

        assert plan.output_offsets is not None
        m_offset_var, n_offset_var = plan.output_offsets
        # Extract the same post-remap coordinates used by the MMA and store
        # roles. Block IDs need not start at zero (independent materialized
        # regions have disjoint IDs), and launch order may interchange M/N.
        # The matmul plan carries the actual names instead of assuming axes 0/1.
        synthetic_reads_for_l2 = [
            statement_from_string(
                f"_tcgen05_aux_l2_anchor = {m_offset_var} + {n_offset_var}"
            )
        ]
        l2_dependency_stmts: list[ast.stmt] = []
        if shared_body_extracted is not None:
            l2_dependency_stmts = self._role_local_dependency_stmts(
                shared_body_extracted, synthetic_reads_for_l2
            )
        l2_dependency_writes: set[str] = set()
        for stmt in l2_dependency_stmts:
            _, writes = _stmt_name_uses(stmt)
            l2_dependency_writes.update(writes)
        has_post_l2_coords = (
            m_offset_var in l2_dependency_writes
            and n_offset_var in l2_dependency_writes
        )
        aux = plan_aux_producer_body(
            device_function,
            plan,
            aux_pipeline_plan,
            m_offset_var=m_offset_var,
            n_offset_var=n_offset_var,
            has_post_l2_coords=has_post_l2_coords,
            sched_coord_0=sched_coord_0,
            sched_coord_1=sched_coord_1,
            is_two_cta=self._tcgen05_is_two_cta(),
            cluster_m=self._tcgen05_cluster_m(),
            logical_m_coord_expr=self._tcgen05_logical_m_coord_expr,
        )

        if inline_aux_only:
            # Cycle-94 merge: return the per-tile aux producer body for injection
            # into the store warp's branch of the (widened) epilogue role-local
            # while. The epi loop owns the sched handshake and materializes the
            # post-L2 tile coords, so no sched wait/release is emitted here. The
            # full-tile guard mirrors the standalone builder so edge tiles (SIMT
            # aux) commit no aux stages the consumer never releases.
            #
            # No post-loop ``producer_tail`` is returned: the aux producer_state
            # is advanced inside the store-warp branch of the SHARED epilogue
            # while, so a post-loop ``producer_tail(state)`` would reference a
            # loop-carried value defined in that nested region (IR domination
            # error). The tail is only a boundary drain for the TMA-load empty
            # barriers, and the epi-warp consumers have already released every
            # aux stage by loop exit, so it is safely omitted on the merge path.
            assert has_post_l2_coords, (
                "inline_aux_only merge requires post-L2 tile coords "
                "(tile_offset_0/1) from the epilogue loop's dependency stmts"
            )
            if aux_requires_full_tile:
                return aux.emit_full_tiles_only()
            return aux.emit()

        # Emit the L2-grouping decomposition chain right after
        # ``virtual_pid`` is bound, so the aux producer body can
        # reference the post-L2 ``tile_offset_0`` / ``tile_offset_1``
        # names. Mirrors the consumer role-local while body's
        # placement of ``dependency_stmts`` (see
        # ``_build_role_local_while_with_scheduler``).
        item_head: list[ast.stmt] = [
            statement_from_string(f"{self.virtual_pid_var} = {linear_pid_expr}"),
            *l2_dependency_stmts,
        ]
        early_sched_release = has_post_l2_coords
        if early_sched_release:
            # After the post-L2 coordinate chain has materialized tile_offset_*
            # locals, the aux producer no longer needs the scheduler SMEM
            # mailbox for this tile. Release here so the scheduler warp can run
            # ahead while aux GMEM->SMEM staging is in flight.
            item_head.extend(handshake.release())
        if aux_requires_full_tile and tile_phase == "all":
            # Hybrid full-tile TMA store with a SIMT edge fallback uses the aux
            # SMEM ring only on full tiles. Edge tiles take direct-GMEM aux
            # loads, so the producer must skip them; otherwise it commits aux
            # stages that no consumer will release.
            body = aux.emit_full_tiles_only()
        else:
            assert tile_phase in ("all", "full"), f"unexpected tile_phase={tile_phase}"
            body = aux.emit()
        if not early_sched_release:
            body.extend(handshake.release())
        tail = handshake.release()
        if aux.use_tma_load:
            tail.append(
                statement_from_string(
                    f"{aux.pipeline}.producer_tail({aux.producer_state})"
                )
            )
        return RoleItemLoop(
            self._tcgen05_c_input_role_predicate(),
            handshake.wait(),
            valid_var,
            item_head=item_head,
            body=body,
            item_tail=handshake.wait(),
            tail=tail,
        ).build()

    def _role_local_dependency_stmts(
        self, shared_body: list[ast.stmt], role_stmts: list[ast.stmt]
    ) -> list[ast.stmt]:
        """Return shared per-tile statements needed by an extracted role.

        Extracted TMA-load statements still read tile-local names such as
        ``offset_0`` / ``offset_1`` that are normally produced by the shared
        PID-decomposition prefix. Walk the shared body backwards from the
        role's reads and pull in the nearest definitions, adding their reads
        transitively. The returned statements preserve source order and run
        immediately after the role-local ``virtual_pid`` binding.

        This intentionally simple pass assumes the dependency prefix is made
        of flat, unconditional per-tile assignments (PID decomposition,
        offsets, TMA tensor partitions). ``ast.walk`` treats writes inside
        compound statements as unconditional; if conditional prefix defines
        become necessary, this helper needs control-flow-aware dominance.
        """
        needed: set[str] = set()
        internal_writes: set[str] = set()
        for stmt in role_stmts:
            reads, writes = _stmt_name_uses(stmt)
            needed.update(reads)
            internal_writes.update(writes)
        needed.difference_update(internal_writes)

        selected_reversed: list[ast.stmt] = []
        for stmt in reversed(shared_body):
            reads, writes = _stmt_name_uses(stmt)
            if not writes or not (writes & needed):
                continue
            selected_reversed.append(stmt)
            needed.difference_update(writes)
            needed.update(reads)
        selected_reversed.reverse()
        return selected_reversed

    @staticmethod
    def _tcgen05_is_local_assignment_target(target: ast.AST) -> bool:
        if isinstance(target, ast.Name):
            return isinstance(target.ctx, ast.Store)
        if isinstance(target, ast.Tuple | ast.List):
            return all(
                Tcgen05PersistentProgramIDs._tcgen05_is_local_assignment_target(elt)
                for elt in target.elts
            )
        return False

    _TCGEN05_OMIT_SHARED_PURE_CALLS: ClassVar[frozenset[str]] = frozenset(
        {
            "range",
            "max",
            "min",
            "cutlass.BFloat16",
            "cutlass.Boolean",
            "cutlass.Float16",
            "cutlass.Float32",
            "cutlass.Float8E4M3FN",
            "cutlass.Int32",
            "cutlass.Int64",
            "cutlass.Uint8",
            # Scalar fallback loads left behind after all work-producing
            # statements move into role-local tcgen05 loops are side-effect
            # free. They may be discarded when none of their results feed
            # post-loop cleanup; stores and pipeline operations remain unsafe.
            "cute.arch.load",
            # Reading a thread coordinate has no observable side effect.
            "cute.arch.thread_idx",
            # Scalar arithmetic and comparisons the FX lowering spells as
            # ``operator`` calls (``group_id >= 0``) are pure as well.
            "operator.add",
            "operator.sub",
            "operator.mul",
            "operator.floordiv",
            "operator.mod",
            # Floor-mode integer remainder (``integer_helpers.python_mod``):
            # a batched store's index arithmetic on the batch coordinate
            # (``z % 16`` of ``out[z // 16, y, (z % 16) * 64 + x]``), which a
            # proved mixed-radix TMA store no longer reads.
            "_cute_python_mod",
            "operator.neg",
            "operator.eq",
            "operator.ne",
            "operator.lt",
            "operator.le",
            "operator.gt",
            "operator.ge",
        }
    )

    @staticmethod
    def _tcgen05_call_path(func: ast.AST) -> str | None:
        if isinstance(func, ast.Name):
            return func.id
        if isinstance(func, ast.Attribute):
            base = Tcgen05PersistentProgramIDs._tcgen05_call_path(func.value)
            if base is None:
                return None
            return f"{base}.{func.attr}"
        return None

    @staticmethod
    def _tcgen05_is_iterator_load(expr: ast.Call) -> bool:
        return (
            isinstance(expr.func, ast.Attribute)
            and expr.func.attr == "load"
            and not expr.args
            and not expr.keywords
            and any(
                isinstance(node, ast.Attribute) and node.attr == "iterator"
                for node in ast.walk(expr.func.value)
            )
        )

    @classmethod
    def _tcgen05_expr_safe_to_omit(cls, expr: ast.AST) -> bool:
        if isinstance(expr, ast.Constant):
            return True
        if isinstance(expr, ast.Name):
            return isinstance(expr.ctx, ast.Load)
        if isinstance(expr, ast.Attribute):
            return cls._tcgen05_expr_safe_to_omit(expr.value)
        if isinstance(expr, ast.BinOp):
            return cls._tcgen05_expr_safe_to_omit(
                expr.left
            ) and cls._tcgen05_expr_safe_to_omit(expr.right)
        if isinstance(expr, ast.UnaryOp):
            return cls._tcgen05_expr_safe_to_omit(expr.operand)
        if isinstance(expr, ast.BoolOp):
            return all(cls._tcgen05_expr_safe_to_omit(value) for value in expr.values)
        if isinstance(expr, ast.Compare):
            return cls._tcgen05_expr_safe_to_omit(expr.left) and all(
                cls._tcgen05_expr_safe_to_omit(comparator)
                for comparator in expr.comparators
            )
        if isinstance(expr, ast.IfExp):
            return (
                cls._tcgen05_expr_safe_to_omit(expr.test)
                and cls._tcgen05_expr_safe_to_omit(expr.body)
                and cls._tcgen05_expr_safe_to_omit(expr.orelse)
            )
        if isinstance(expr, ast.Tuple | ast.List | ast.Set):
            return all(cls._tcgen05_expr_safe_to_omit(elt) for elt in expr.elts)
        if isinstance(expr, ast.Dict):
            return all(
                key is not None and cls._tcgen05_expr_safe_to_omit(key)
                for key in expr.keys
            ) and all(cls._tcgen05_expr_safe_to_omit(value) for value in expr.values)
        if isinstance(expr, ast.Subscript):
            return cls._tcgen05_expr_safe_to_omit(
                expr.value
            ) and cls._tcgen05_expr_safe_to_omit(expr.slice)
        if isinstance(expr, ast.Slice):
            return all(
                part is None or cls._tcgen05_expr_safe_to_omit(part)
                for part in (expr.lower, expr.upper, expr.step)
            )
        if isinstance(expr, ast.Call):
            # Generated scalar fallback loads can appear either as the
            # canonical ``cute.arch.load(...)`` helper or as a zero-argument
            # ``iterator.load()`` method call. Both are side-effect free; the
            # surrounding residual-body and post-loop dependency checks still
            # retain the shared loop whenever the loaded value is observed.
            if cls._tcgen05_is_iterator_load(expr):
                assert isinstance(expr.func, ast.Attribute)
                return cls._tcgen05_expr_safe_to_omit(expr.func.value)
            call_path = cls._tcgen05_call_path(expr.func)
            if call_path in {"max", "min"} and expr.keywords:
                return False
            return (
                call_path in cls._TCGEN05_OMIT_SHARED_PURE_CALLS
                and all(cls._tcgen05_expr_safe_to_omit(arg) for arg in expr.args)
                and all(
                    keyword.arg is not None
                    and cls._tcgen05_expr_safe_to_omit(keyword.value)
                    for keyword in expr.keywords
                )
            )
        return False

    @classmethod
    def _tcgen05_is_bare_sync_threads_call(cls, expr: ast.AST) -> bool:
        return (
            isinstance(expr, ast.Call)
            and cls._tcgen05_call_path(expr.func) == "cute.arch.sync_threads"
            and not expr.args
            and not expr.keywords
        )

    @staticmethod
    def _tcgen05_single_name_assignment(
        stmt: ast.stmt,
    ) -> tuple[str, ast.expr] | None:
        if (
            isinstance(stmt, ast.Assign)
            and len(stmt.targets) == 1
            and isinstance(stmt.targets[0], ast.Name)
        ):
            return stmt.targets[0].id, stmt.value
        return None

    @staticmethod
    def _tcgen05_numbered_name(name: str, base: str) -> bool:
        prefix = f"{base}_"
        return name.startswith(prefix) and name[len(prefix) :].isdecimal()

    @classmethod
    def _tcgen05_grouped_stmt_safe_to_omit(
        cls,
        stmt: ast.stmt,
        *,
        allowed_coord_writes: set[str],
        worklist_metadata: bool,
    ) -> bool:
        if isinstance(stmt, ast.Pass):
            return True
        if isinstance(stmt, ast.Expr):
            return cls._tcgen05_is_bare_sync_threads_call(stmt.value)
        assignment = cls._tcgen05_single_name_assignment(stmt)
        if assignment is not None:
            name, value = assignment
            if (
                name in allowed_coord_writes
                or name == "safe_group_id"
                or cls._tcgen05_numbered_name(name, "tile_begin")
            ):
                # The scalar tile-origin lowering may materialize a separate
                # coordinate assignment before grouped role extraction. It
                # is dependency-only like tile_offset: used definitions are
                # cloned into their roles, and post-loop uses still retain
                # the shared loop. Keep the same expression-effects proof.
                return cls._tcgen05_expr_safe_to_omit(value)
            if name == "group_id":
                return cls._tcgen05_expr_safe_to_omit(value) or (
                    isinstance(value, ast.Call)
                    and isinstance(value.func, ast.Attribute)
                    and value.func.attr == "load"
                    and not value.args
                    and not value.keywords
                    and cls._tcgen05_expr_safe_to_omit(value.func.value)
                )
            return (
                isinstance(value, ast.Call)
                and cls._tcgen05_call_path(value.func) == "operator.ge"
                and len(value.args) == 2
                and not value.keywords
                and isinstance(value.args[0], ast.Name)
                and value.args[0].id == "group_id"
                and cls._tcgen05_expr_safe_to_omit(value.args[1])
            )
        if (
            not isinstance(stmt, ast.For)
            or not isinstance(stmt.target, ast.Name)
            or not cls._tcgen05_numbered_name(stmt.target.id, "tile_offset")
            or stmt.orelse
            or not cls._tcgen05_expr_safe_to_omit(stmt.iter)
        ):
            return False
        allowed_names = {"acc_copy", "safe_group_id_copy"}
        allowed_bases = {"indices", "mask", *allowed_names}
        if worklist_metadata:
            allowed_names.update({"group_id_copy", "v_0_copy", "v_1_copy"})
            allowed_bases.update(allowed_names)
        for child in stmt.body:
            if isinstance(child, ast.Pass):
                continue
            assignment = cls._tcgen05_single_name_assignment(child)
            if assignment is None:
                return False
            name, value = assignment
            if (
                name != stmt.target.id
                and name not in allowed_names
                and not any(
                    cls._tcgen05_numbered_name(name, base) for base in allowed_bases
                )
            ):
                return False
            if not cls._tcgen05_expr_safe_to_omit(value):
                return False
        return True

    @classmethod
    def _tcgen05_shared_stmt_safe_to_omit(cls, stmt: ast.stmt) -> bool:
        """Return whether a removed shared stmt is dependency-only setup.

        Fully role-local codegen intentionally omits the residual shared
        ``while``. The remaining shared view may still contain scalar
        PID/offset/view setup that role-local loops clone through dependency
        extraction, plus legacy bare ``sync_threads`` barriers that no longer
        bracket shared work after every role has moved out. Other observable
        operations such as copies, pipeline calls, or stores must remain
        rejected so future shared-body work is not silently discarded.
        """
        if isinstance(stmt, ast.Assign):
            return all(
                cls._tcgen05_is_local_assignment_target(t) for t in stmt.targets
            ) and cls._tcgen05_expr_safe_to_omit(stmt.value)
        if isinstance(stmt, ast.AnnAssign):
            return cls._tcgen05_is_local_assignment_target(stmt.target) and (
                stmt.value is None or cls._tcgen05_expr_safe_to_omit(stmt.value)
            )
        if isinstance(stmt, ast.For):
            return (
                cls._tcgen05_is_local_assignment_target(stmt.target)
                and cls._tcgen05_expr_safe_to_omit(stmt.iter)
                and all(
                    cls._tcgen05_shared_stmt_safe_to_omit(child) for child in stmt.body
                )
                and all(
                    cls._tcgen05_shared_stmt_safe_to_omit(child)
                    for child in stmt.orelse
                )
            )
        if isinstance(stmt, ast.If):
            return (
                cls._tcgen05_expr_safe_to_omit(stmt.test)
                and all(
                    cls._tcgen05_shared_stmt_safe_to_omit(child) for child in stmt.body
                )
                and all(
                    cls._tcgen05_shared_stmt_safe_to_omit(child)
                    for child in stmt.orelse
                )
            )
        if isinstance(stmt, ast.Expr):
            return cls._tcgen05_is_bare_sync_threads_call(stmt.value)
        return isinstance(stmt, ast.Pass)

    def _assert_tcgen05_omit_shared_loop_safe(
        self,
        partition: Tcgen05PersistentProgramIDs._PartitionedRoleBody,
        post_loop_stmts: list[ast.stmt] | None = None,
    ) -> None:
        unsafe = self._tcgen05_unsafe_shared_stmts(partition)
        assert not unsafe, (
            "tcgen05 fully role-local codegen would discard observable shared "
            "statement(s) while omitting the residual shared loop: "
            + "; ".join(ast.unparse(stmt) for stmt in unsafe)
        )
        dependencies = self._tcgen05_shared_post_loop_dependencies(
            partition, post_loop_stmts
        )
        assert not dependencies, (
            "tcgen05 fully role-local codegen would discard shared definition(s) "
            "used by post-loop cleanup: " + ", ".join(sorted(dependencies))
        )

    def _tcgen05_unsafe_shared_stmts(
        self, partition: Tcgen05PersistentProgramIDs._PartitionedRoleBody
    ) -> list[ast.stmt]:
        return [
            stmt
            for stmt in partition.shared_body_extracted
            if not self._tcgen05_shared_stmt_safe_to_omit(stmt)
        ]

    def _tcgen05_shared_post_loop_dependencies(
        self,
        partition: Tcgen05PersistentProgramIDs._PartitionedRoleBody,
        post_loop_stmts: list[ast.stmt] | None,
    ) -> set[str]:
        shared_writes: set[str] = set()
        for stmt in partition.shared_body_extracted:
            _, writes = _stmt_name_uses(stmt)
            shared_writes.update(writes)
        post_loop_reads: set[str] = set()
        for stmt in post_loop_stmts or ():
            reads, _ = _stmt_name_uses(stmt)
            post_loop_reads.update(reads)
        return shared_writes & post_loop_reads

    def _tcgen05_shared_loop_has_meaningful_work(
        self,
        partition: Tcgen05PersistentProgramIDs._PartitionedRoleBody,
        post_loop_stmts: list[ast.stmt],
    ) -> bool:
        """Return whether the residual shared loop must be emitted.

        This is deliberately fail-closed: any statement outside the narrow
        side-effect-free allowlist, or any definition consumed by post-loop
        cleanup, makes the shared loop meaningful. Kernel-family admission
        only establishes that independent role schedulers are available; the
        actual residual body decides whether codegen may omit the loop.
        """
        unsafe = (
            self._tcgen05_grouped_unsafe_shared_stmts(partition)
            if self._tcgen05_uses_grouped_static_persistent()
            else self._tcgen05_unsafe_shared_stmts(partition)
        )
        return bool(
            unsafe
            or self._tcgen05_shared_post_loop_dependencies(partition, post_loop_stmts)
        )

    def _assert_tcgen05_grouped_omit_shared_loop_safe(
        self, partition: Tcgen05PersistentProgramIDs._PartitionedRoleBody
    ) -> None:
        unsafe = self._tcgen05_grouped_unsafe_shared_stmts(partition)
        assert not unsafe, (
            "tcgen05 grouped static scheduler would discard observable shared "
            "statement(s) while omitting the residual shared loop: "
            + "; ".join(ast.unparse(stmt) for stmt in unsafe)
        )

    def _tcgen05_grouped_unsafe_shared_stmts(
        self, partition: Tcgen05PersistentProgramIDs._PartitionedRoleBody
    ) -> list[ast.stmt]:
        plan = self._tcgen05_plan()
        device_split_sizes = bool(
            plan is not None
            and plan.grouped is not None
            and plan.grouped.device_split_sizes
        )
        if device_split_sizes:
            # Device-split N,M derives group coordinates from the runtime split
            # tensor rather than replacing a host segment-worklist scaffold.
            # Keep the original fail-closed omission allowlist for this path;
            # only host worklists/runtime tables may discard the extra segment
            # coordinate writes below.
            return self._tcgen05_unsafe_shared_stmts(partition)
        worklist_metadata = bool(
            plan is not None
            and plan.grouped is not None
            and plan.accumulator_view == "nm"
        )
        allowed_coord_writes = {
            "virtual_pid",
            "pid_0",
            "pid_1",
            "tile_offset_0",
            "tile_offset_1",
        }
        if worklist_metadata:
            # Generated segment worklists re-express the original
            # parser-order work row as the grouped scheduler's pseudo-group.
            # Once the scheduler metadata statements are injected, the old
            # segment-loop coordinate and scalar scaffolding is dependency-only.
            allowed_coord_writes.update(
                {
                    "pid_2",
                    "tile_offset_2",
                    "tile_offset_3",
                    "indices_2",
                    "indices_3",
                    "mask_2",
                    "mask_3",
                }
            )
        return [
            stmt
            for stmt in partition.shared_body_extracted
            if not self._tcgen05_grouped_stmt_safe_to_omit(
                stmt,
                allowed_coord_writes=allowed_coord_writes,
                worklist_metadata=worklist_metadata,
            )
        ]

    def _build_tcgen05_persistent_tile_body_role_local(
        self,
        device_function: DeviceFunction,
        layout: _Tcgen05PersistentLayout,
        partition: Tcgen05PersistentProgramIDs._PartitionedRoleBody,
        *,
        build_shared_tile_body: bool = True,
        epi_role_prelude_stmts: list[ast.stmt] | None = None,
        post_loop_stmts: list[ast.stmt] | None = None,
    ) -> tuple[list[ast.stmt], list[ast.stmt]]:
        """Build the per-tile body in role-local-while form.

        Returns ``(role_local_whiles, shared_tile_body)`` where:

        - ``role_local_whiles`` is a list of role-local ``while`` siblings
          -- one per unique ``role_predicate`` in
          ``partition.role_blocks_extracted``. Multiple extracted role
          blocks sharing the same predicate are merged into a single
          role-local loop/body with their statements concatenated in the
          order they appear in the source body, so per-tile ordering
          across the role's statements is preserved (otherwise tile 0's
          first chunk would run for every tile before tile 0's second
          chunk ran, breaking the AB-pipeline ordering). Each loop is
          wrapped in ``if {role_predicate}:`` so only the matching
          warps enter.
        - ``shared_tile_body`` is the optional per-tile body for the shared
          ``while`` (the work-tile body without the extracted role blocks).
          Built via :meth:`_build_tcgen05_persistent_tile_body` with existing
          ``cute.arch.sync_threads()`` calls preserved. The caller omits this
          loop only when the residual statements are dependency-only setup or
          legacy barriers that no longer protect shared work.

        Caller wires both into the persistent kernel as siblings of
        each other inside the same setup list when the residual shared loop
        is needed. Each role-local ``while`` runs only on its predicated warps.

        **Current limitation.** The TMA-load, MMA-exec, and TMA-store
        epilogue roles are extracted today. Single-root static full-tile
        multi-tile correctness is validated for ``cluster_m == 1`` and for
        role-local CtaGroup.TWO ``cluster_m == 2`` up to the validated K-tile
        cap, using role-local scheduler loops over the capped persistent grid.
        Partial fallback shapes, CtaGroup.TWO shapes above the K-tile cap, and
        multi-root ForEach kernels remain guarded for runtime execution, and
        autotune keeps cluster_m=2 out of the search until the G3 ownership path
        is benchmarked.
        """
        if build_shared_tile_body:
            # Wrap the shared body's tagged-removed view in the standard
            # per-tile shape. ``shared_role_blocks`` reuses the
            # inline-weave block structure but only over the
            # extracted-shared statements; tagged stmts have been pulled
            # out into ``role_blocks_extracted``.
            shared_role_blocks = [
                self._PersistentRoleBlock(
                    role_predicate=None, stmts=list(partition.shared_body_extracted)
                )
            ]
            shared_tile_body = self._build_tcgen05_persistent_tile_body(
                layout, shared_role_blocks
            )
        else:
            assert post_loop_stmts is not None, (
                "omitting the tcgen05 shared loop requires explicit post-loop "
                "dependency validation"
            )
            if self._tcgen05_uses_grouped_static_persistent():
                self._assert_tcgen05_grouped_omit_shared_loop_safe(partition)
                dependencies = self._tcgen05_shared_post_loop_dependencies(
                    partition, post_loop_stmts
                )
                assert not dependencies, (
                    "tcgen05 grouped static scheduler would discard shared "
                    "definition(s) used by post-loop cleanup: "
                    + ", ".join(sorted(dependencies))
                )
            else:
                self._assert_tcgen05_omit_shared_loop_safe(partition, post_loop_stmts)
            shared_tile_body = []
        # Merge extracted blocks by ``role_predicate`` so each predicate
        # gets one role-local loop carrying all of its per-tile
        # statements in source order. Emit the loops in explicit role
        # order instead of first-seen source order: TMA-load publishes
        # operands, MMA-exec consumes them and publishes accumulator stages,
        # then epi consumes those stages. Adding another role must update
        # ``role_order`` so omitted predicates fail loudly.
        merged: dict[str, list[ast.stmt]] = {}
        for role_block in partition.role_blocks_extracted:
            assert role_block.role_predicate is not None
            merged.setdefault(role_block.role_predicate, []).extend(role_block.stmts)
        role_local_whiles: list[ast.stmt] = []
        role_order = {
            self._tcgen05_tma_load_role_predicate(): 0,
            self._tcgen05_mma_exec_role_predicate(): 1,
            self._tcgen05_epi_role_predicate(): 2,
        }
        if (plan_for_order := self._tcgen05_plan()) is not None:
            if plan_for_order.has_grouped_a_producer_warps:
                role_order[self._tcgen05_grouped_a_producer_role_predicate()] = 5
            if plan_for_order.has_grouped_a_coop_fwd_warp:
                role_order[self._tcgen05_grouped_a_coop_fwd_role_predicate()] = 6
            if plan_for_order.has_prologue_xform_warps:
                role_order[self._tcgen05_prologue_xform_role_predicate()] = 3
            if plan_for_order.has_prologue_coop_fwd_warp:
                role_order[self._tcgen05_prologue_coop_fwd_role_predicate()] = 4
        unknown_predicates = set(merged) - set(role_order)
        assert not unknown_predicates, (
            "tcgen05 role-local order missing predicate(s): "
            + ", ".join(sorted(unknown_predicates))
        )
        ordered_predicates = sorted(merged, key=lambda predicate: role_order[predicate])
        cute_state = device_function.cute_state
        uses_grouped_scheduler_mailbox = (
            self._scheduler_family() is SchedulerFamily.GROUPED_MAILBOX
        )
        use_full_edge_scheduler_split = (
            self._tcgen05_has_scheduler_warp()
            and cute_state.has_tcgen05_epi_role_full_edge_split
        )
        # Cycle-94 merge gate: the store warp is the aux residual producer when
        # there is a store warp, NO C-input warp, and a single-store-value
        # exact-shape aux ring exists. In that case the aux GMEM->SMEM producer
        # body is injected into the (widened) epilogue role-local while on the
        # store warp rather than emitted as a standalone C-input role-local
        # while (which would be a second per-warp sched consumer). The standalone
        # C-input while below stays gated on ``has_c_input_warp`` and does not
        # fire in the merge.
        #
        # TMA-ONLY: the merge injects a TMA bulk producer body; there is no SIMT
        # store-warp producer. ``cute_mma._emit_mma_pipeline`` only allocates the
        # aux pipeline for the store warp when ``aux_load_mode=tma``, so for
        # ``store_warps=1 + SIMT aux`` the pipeline plan is absent and the gate
        # closes (the kernel falls back to direct-GMEM aux). The
        # ``use_tma_load`` check below makes that requirement explicit and
        # defends against a future SIMT-producing aux plan reaching this path.
        store_merge_plan = self._tcgen05_plan()
        aux_plan_for_merge = device_function.cute_state.tcgen05.aux_pipeline_plan
        store_aux_merge_active = (
            store_merge_plan is not None
            and store_merge_plan.has_store_warp
            and not store_merge_plan.has_c_input_warp
            and bool(store_merge_plan.c_input_aux_tensor_descriptors)
            and one_store_reads(store_merge_plan.c_input_aux_tensor_descriptors)
            and aux_plan_for_merge is not None
            and aux_plan_for_merge.use_tma_load
        )
        xform_reg_budget: tuple[int, int, int] | None = None
        if (
            plan_for_order is not None
            and plan_for_order.has_prologue_xform_warps
            and plan_for_order.epi_warp_count == 4
            and not plan_for_order.tmem_a_two_cta_per_sm
        ):
            xform_reg_budget = prologue_register_budget(
                plan_for_order.prologue_xform_warp_count,
                is_side_k=plan_for_order.has_side_k_reduction,
            )
        for i, predicate in enumerate(ordered_predicates):
            stmts = merged[predicate]
            split_epi_role = (
                use_full_edge_scheduler_split
                and predicate == self._tcgen05_epi_role_predicate()
            )
            if split_epi_role:
                unclassified = [
                    stmt
                    for stmt in stmts
                    if not cute_state.is_tcgen05_epi_role_full_tile(stmt)
                    and not cute_state.is_tcgen05_epi_role_edge_tile(stmt)
                ]
                assert not unclassified, (
                    "scheduler full/edge split found unclassified epilogue "
                    "role statement(s): "
                    + "; ".join(ast.unparse(stmt) for stmt in unclassified)
                )

            # Under a scheduler full/edge split, non-epi roles keep the same
            # body for both phases so they consume both scheduler streams in
            # order; only the epi role swaps in phase-specific store bodies.
            phase_names = ("full", "edge") if use_full_edge_scheduler_split else ("",)
            for phase in phase_names:
                if not split_epi_role:
                    current_stmts = stmts
                elif phase == "full":
                    current_stmts = [
                        stmt
                        for stmt in stmts
                        if cute_state.is_tcgen05_epi_role_full_tile(stmt)
                    ]
                else:
                    current_stmts = [
                        stmt
                        for stmt in stmts
                        if cute_state.is_tcgen05_epi_role_edge_tile(stmt)
                    ]
                if not current_stmts:
                    continue
                if use_full_edge_scheduler_split:
                    # Each phase needs a distinct AST body; reusing nodes would
                    # let later dependency extraction mutate shared structure.
                    current_stmts = [_clone_stmt(stmt) for stmt in current_stmts]
                merged_block = self._PersistentRoleBlock(
                    role_predicate=predicate, stmts=current_stmts
                )
                dependency_stmts = self._role_local_dependency_stmts(
                    partition.shared_body_extracted, current_stmts
                )
                if use_full_edge_scheduler_split:
                    dependency_stmts = [_clone_stmt(stmt) for stmt in dependency_stmts]
                role_prelude_stmts: list[ast.stmt] | None = None
                if (
                    predicate == self._tcgen05_epi_role_predicate()
                    and phase != "edge"
                    and epi_role_prelude_stmts
                ):
                    role_prelude_stmts = [
                        _clone_stmt(stmt) for stmt in epi_role_prelude_stmts
                    ]
                if (
                    predicate == self._tcgen05_tma_load_role_predicate()
                    and cute_state.tcgen05.ab_startup_prefill is not None
                ):
                    assert role_prelude_stmts is None and not phase
                    role_prelude_stmts = ast.parse(
                        cute_state.tcgen05.ab_startup_prefill.role_prelude()
                    ).body
                if xform_reg_budget is not None and phase != "edge":
                    epi_regs, ctrl_regs, xform_regs = xform_reg_budget
                    if predicate == self._tcgen05_epi_role_predicate():
                        reg_stmt = statement_from_string(
                            f"cute.arch.setmaxregister_increase({epi_regs})"
                        )
                    elif (
                        plan_for_order is not None
                        and plan_for_order.has_prologue_xform_warps
                        and predicate == self._tcgen05_prologue_xform_role_predicate()
                    ):
                        reg_stmt = statement_from_string(
                            f"cute.arch.setmaxregister_increase({xform_regs})"
                        )
                    else:
                        reg_stmt = statement_from_string(
                            f"cute.arch.setmaxregister_decrease({ctrl_regs})"
                        )
                    role_prelude_stmts = [reg_stmt, *(role_prelude_stmts or ())]
                if (
                    plan_for_order is not None
                    and plan_for_order.has_prologue_xform_warps
                    and predicate == self._tcgen05_prologue_xform_role_predicate()
                    and phase != "edge"
                    and reads_need_a_wait(device_function)
                    and not waits_cover_global_reads(
                        [*dependency_stmts, *current_stmts],
                        global_names(device_function),
                    )
                ):
                    # These warps wait once, ahead of their loop. In
                    # (x / norm) @ w they load norm, and with a stats cache its
                    # flags, which the launch before may still write:
                    #     if warp_idx() >= 8 and warp_idx() < 16:
                    #         cute.arch.griddepcontrol_wait()
                    #         scale = cutlass.Float32(in1[cutlass.min(row, 255)])
                    # The operand x itself comes from the TMA-load warp, which
                    # waits, so relu(x) @ w needs no wait here.
                    role_prelude_stmts = [
                        *(role_prelude_stmts or []),
                        statement_from_string("cute.arch.griddepcontrol_wait()"),
                    ]
                tma_role_prelude_stmts = self._tcgen05_tma_role_prelude_stmts
                if (
                    predicate == self._tcgen05_tma_load_role_predicate()
                    and tma_role_prelude_stmts
                    and phase != "edge"
                ):
                    # The once-per-CTA TMA partitions (``cute_mma``), ahead of
                    # the role's loop (and of its cluster join on the static
                    # persistent builder).
                    role_prelude_stmts = [
                        *(role_prelude_stmts or []),
                        *(_clone_stmt(stmt) for stmt in tma_role_prelude_stmts),
                    ]
                suffix = f"_{phase}" if phase else ""
                # Cycle-94 merge: build the store warp's aux producer body for
                # injection into the epilogue role-local while. Only on the epi
                # predicate, and (under a full/edge split) only the full-tile
                # phase stages the aux ring — the edge phase uses SIMT direct
                # GMEM aux, like the standalone C-input builder.
                store_aux_per_tile_stmts: list[ast.stmt] | None = None
                store_aux_predicate: str | None = None
                if (
                    store_aux_merge_active
                    and predicate == self._tcgen05_epi_role_predicate()
                    and phase != "edge"
                ):
                    aux_inline = self._build_c_input_warp_role_local_while(
                        device_function,
                        layout,
                        shared_body_extracted=partition.shared_body_extracted,
                        tile_phase="all",
                        inline_aux_only=True,
                    )
                    assert isinstance(aux_inline, list)
                    store_aux_per_tile_stmts = aux_inline
                    assert store_merge_plan is not None
                    store_aux_predicate = (
                        "cute.arch.make_warp_uniform(cute.arch.warp_idx()) "
                        f"== cutlass.Int32({store_merge_plan.store_warp_id})"
                    )
                role_local_whiles.append(
                    self._build_role_local_while(
                        device_function,
                        layout,
                        merged_block,
                        scheduler_var_prefix=f"tcgen05_role_local_{i}{suffix}",
                        dependency_stmts=dependency_stmts,
                        role_prelude_stmts=role_prelude_stmts,
                        emit_pdl_wait=phase != "edge",
                        initialize_tile_counter=phase != "edge",
                        store_aux_per_tile_stmts=store_aux_per_tile_stmts,
                        store_aux_predicate=store_aux_predicate,
                    )
                )
                side_block = cute_state.tcgen05.side_operand_l2_prefetch_block
                if side_block is not None and not any(
                    block is side_block for block in role_local_whiles
                ):
                    role_local_whiles.append(side_block)
        # The operand L2 prefetch an epilogue warp issues was rendered
        # (``_tcgen05_side_l2_prefetch_block``): left behind, the kernel
        # would run without the prefetch ``cute_mma`` took off its TMA-load
        # warp.
        assert cute_state.tcgen05.side_operand_l2_prefetch is None, (
            "the epilogue warp's operand L2 prefetch was not rendered by the "
            "TMA-load role loop"
        )
        # Every staged-row lookahead the store lowering handed over was
        # rendered (``_tcgen05_row_lookahead_stmts``): its tiles only wait
        # for the copies, so one left behind would read stale rows.
        assert not cute_state.tcgen05.epi_row_prefetches, (
            "a staged-row lookahead was not rendered by the epilogue role loop"
        )
        assert cute_state.tcgen05.epi_aux_lookahead is None, (
            "the epilogue-issued aux ring's lookahead was not rendered by the "
            "epilogue role loop"
        )
        assert not cute_state.tcgen05.epi_last_tile_next_work, (
            "the last-tile staging's lookahead was not rendered by the epilogue role loop"
        )
        assert not cute_state.tcgen05.grouped_a_producer_role_tail_stmts, (
            "grouped A-producer tail drain was not rendered by the producer role loop"
        )
        # Analyze after building every consumer, then restore the producer's
        # original position before any optional C-input role.
        scheduler_insert_index = len(role_local_whiles)
        scheduler_role_emitted = False
        if self._tcgen05_has_scheduler_warp() and not uses_grouped_scheduler_mailbox:
            sched_while = self._build_scheduler_warp_role_local_while(
                device_function, layout
            )
            if xform_reg_budget is not None and plan_for_order is not None:
                # Emit ``setmaxregister_decrease`` on the scheduler warp on ALL
                # CTAs of a cluster, not only CTA 0 (``sched_while`` is gated by
                # ``block_idx_in_cluster() == 0`` on 2-CTA clusters, and
                # Blackwell requires every warp in warpgroup 1 to execute
                # ``setmaxnreg.dec`` on every CTA).
                w_expr = "cute.arch.make_warp_uniform(cute.arch.warp_idx())"
                sched_while = create(
                    ast.If,
                    test=expr_from_string(
                        f"{w_expr} == cutlass.Int32({plan_for_order.scheduler_warp_id})"
                    ),
                    body=[
                        statement_from_string(
                            f"cute.arch.setmaxregister_decrease({xform_reg_budget[1]})"
                        ),
                        sched_while,
                    ],
                    orelse=[],
                )
            role_local_whiles.append(sched_while)
            scheduler_role_emitted = True
        # ``c_input_warp_count > 0`` AND a non-empty
        # ``aux_tensor_descriptors`` adds a fifth role-local while for
        # the C-input warp (``cute_plan.md`` §7.5.3.2 producer-body
        # split). Post-cycle-2a the role body has the
        # consumer_wait / valid-read / release machinery so the
        # warp participates as a sched-pipeline consumer and
        # publishes ``virtual_pid_var`` for cycle 2b. The aux
        # pipeline storage (SMEM ring + ``c_pipeline_aux``) is
        # allocated alongside but the
        # producer/consumer barrier handshake stays dormant until
        # cycle 2b (producer side + cooperative copy) and cycle 3
        # (consumer-side SMEM read flip) land together. Gating on
        # the descriptors being non-empty preserves byte identity
        # for every ``c_input_warps=0`` config (today's default)
        # and for ``c_input_warps=1`` configs that don't have a
        # residual epilogue (the walker returns an empty tuple in
        # that case).
        plan = self._tcgen05_plan()
        # Multi-store fan-out guard mirrors the same check in
        # ``cute_mma._emit_mma_pipeline``: the productive body
        # only emits when every aux descriptor for this matmul
        # comes from a single store (``one_store_reads``). The
        # cute_mma path uses the same predicate to gate the
        # ``c_pipeline_aux`` allocation; both must agree or the
        # role-local while will try to access a missing
        # pipeline plan.
        if (
            plan is not None
            and plan.has_c_input_warp
            and plan.c_input_aux_tensor_descriptors
            and one_store_reads(plan.c_input_aux_tensor_descriptors)
        ):
            c_input_phases = (
                ("full", "edge") if use_full_edge_scheduler_split else ("all",)
            )
            for c_input_phase in c_input_phases:
                c_input_while = self._build_c_input_warp_role_local_while(
                    device_function,
                    layout,
                    # ``shared_body_extracted`` carries the post-PID-
                    # decomposition statements (incl. the L2-grouping
                    # ``pid_0`` / ``pid_1`` / ``tile_offset_0`` /
                    # ``tile_offset_1`` chain). The C-input producer
                    # body needs the same chain so its per-CTA aux
                    # GMEM tile coords match the consumer's
                    # post-L2-remapped tile coords — without this
                    # the producer fetches a misaligned aux tile
                    # under ``l2_groupings=[g>1]`` and the residual
                    # add reads wrong rows / columns of the
                    # auxiliary tensor (cycle 2i: 60-69% mismatched
                    # elements vs eager).
                    shared_body_extracted=partition.shared_body_extracted,
                    tile_phase=c_input_phase,
                )
                # ``inline_aux_only`` is False here, so the builder returns the
                # full role-local while statement (not the merge tuple).
                assert isinstance(c_input_while, ast.stmt)
                if (
                    isinstance(c_input_while, ast.If)
                    and c_input_phase != "edge"
                    and reads_need_a_wait(device_function)
                ):
                    # In a @ b + r this warp copies r into shared memory for the
                    # warps that store the result. The launch before may still
                    # write r:
                    #     if warp_idx() == 7:
                    #         cute.arch.griddepcontrol_wait()
                    #         while tcgen05_c_input_warp_valid:
                    #             cute.copy(copy_atom, r_gmem, r_smem)
                    c_input_while.body.insert(
                        0, statement_from_string("cute.arch.griddepcontrol_wait()")
                    )
                if xform_reg_budget is not None and isinstance(c_input_while, ast.If):
                    c_input_while.body.insert(
                        0,
                        statement_from_string(
                            f"cute.arch.setmaxregister_decrease({xform_reg_budget[1]})"
                        ),
                    )
                role_local_whiles.append(c_input_while)
        if uses_grouped_scheduler_mailbox:
            required_mailbox_fields, mailbox_writes = _literal_mailbox_access_fields(
                ast.Module(body=role_local_whiles, type_ignores=[]),
                layout.work_tile_smem,
            )
            assert not mailbox_writes
            if cute_state.tcgen05.grouped_pre_rows is not None:
                required_mailbox_fields = required_mailbox_fields | {
                    _TCGEN05_GROUPED_SELECTED_MAILBOX_CTA_M,
                    _TCGEN05_GROUPED_SELECTED_MAILBOX_PROBLEM_M,
                    _TCGEN05_GROUPED_SELECTED_MAILBOX_GLOBAL_M_START,
                }
            sched_grp_while = self._build_scheduler_warp_role_local_while(
                device_function,
                layout,
                required_mailbox_fields=frozenset(required_mailbox_fields),
            )
            if xform_reg_budget is not None and plan_for_order is not None:
                w_expr = "cute.arch.make_warp_uniform(cute.arch.warp_idx())"
                sched_grp_while = create(
                    ast.If,
                    test=expr_from_string(
                        f"{w_expr} == cutlass.Int32({plan_for_order.scheduler_warp_id})"
                    ),
                    body=[
                        statement_from_string(
                            f"cute.arch.setmaxregister_decrease({xform_reg_budget[1]})"
                        ),
                        sched_grp_while,
                    ],
                    orelse=[],
                )
            role_local_whiles.insert(scheduler_insert_index, sched_grp_while)
            scheduler_role_emitted = True
        if xform_reg_budget is not None and plan_for_order is not None:
            # Every idle warp in the control warpgroup (4..7) must also execute
            # ``setmaxregister_decrease`` so the warpgroup meets Blackwell's
            # uniform register-budget contract.
            active_ctrl = {plan_for_order.exec_warp_id, plan_for_order.tma_warp_id}
            if scheduler_role_emitted:
                active_ctrl.add(plan_for_order.scheduler_warp_id)
            if (
                plan_for_order.has_c_input_warp
                and plan_for_order.c_input_aux_tensor_descriptors
                and one_store_reads(plan_for_order.c_input_aux_tensor_descriptors)
            ):
                active_ctrl.add(plan_for_order.c_input_warp_id)
            if plan_for_order.has_prologue_coop_fwd_warp:
                active_ctrl.add(plan_for_order.prologue_coop_fwd_warp_id)
            idle_ctrl = sorted(
                set(
                    range(
                        plan_for_order.epi_warp_count,
                        plan_for_order.epi_warp_count + 4,
                    )
                )
                - active_ctrl
            )
            if idle_ctrl:
                w_expr = "cute.arch.make_warp_uniform(cute.arch.warp_idx())"
                cond = " or ".join(
                    f"{w_expr} == cutlass.Int32({wid})" for wid in idle_ctrl
                )
                role_local_whiles.append(
                    statement_from_string(
                        f"if {cond}:\n    cute.arch.setmaxregister_decrease({xform_reg_budget[1]})"
                    )
                )
        return role_local_whiles, shared_tile_body

    def setup_persistent_kernel(
        self, device_function: DeviceFunction, total_pids_expr: str | None = None
    ) -> list[ast.stmt] | None:
        return self._setup_tcgen05_persistent_kernel(device_function)
