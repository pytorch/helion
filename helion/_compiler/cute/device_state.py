"""``CuteDeviceFunctionState``: the per-``DeviceFunction`` state of the CuTe backend.

Role: state.  ``Backend.new_device_state(config)`` builds one per kernel
render (``state.new_device_state``); the fields are grouped into the
namespaces defined in ``state.py`` (``tcgen05``, ``flash``, ``lanes``,
``root_plans``); every reader names the namespace through
``DeviceFunction.cute_state`` (the core object carries no flat names).  The
tcgen05 plan records the pipeline emitters read live here too:
``CuteTcgen05MatmulPlan`` (the kernel-wide collective contract),
``CuteTcgen05GroupedPlan``, ``CuteTcgen05StoreValue`` and the vloop-sink facts.
"""

from __future__ import annotations

import dataclasses
import enum
from typing import TYPE_CHECKING
from typing import Literal
from typing import Protocol
from typing import cast

from ... import exc
from .state import CuteFlashState
from .state import CuteLaneState
from .state import CuteRootPlans
from .state import CuteTcgen05State
from .tcgen05_constants import TCGEN05_TWO_CTA_MAX_K_TILES

if TYPE_CHECKING:
    import ast
    from collections.abc import Callable
    from collections.abc import Sequence

    import torch
    from torch.fx import Graph
    from torch.fx.node import Node

    from ..device_ir import GraphInfo
    from .aux_tensor import Tcgen05AuxTensorDescriptor
    from .cache_policy_loads import CachePolicy
    from .cute_epilogue import Tcgen05GroupedTailEpilogueMatch
    from .cute_mma import _Tcgen05AuxPipelinePlan
    from .cute_mma import _Tcgen05SchedPipelinePlan
    from .epilogue_fanout import FanoutStore
    from .fragment_epilogue import Tcgen05EpilogueDecline
    from .fragment_epilogue import Tcgen05FragmentEpiloguePlan
    from .fragment_shared_arena import SharedArenaRequest
    from .grouped_balanced_workers import GroupedBalancedWorkersPlan
    from .grouped_full_coverage import Tcgen05GroupedFullCoveragePlan
    from .grouped_row_placement import GroupedRowPlacement
    from .grouped_row_union import GroupedRowUnionPlan
    from .grouped_uncovered_rows import GroupedUncoveredRowsPlan
    from .published_scalars import PublishedScalarRequest
    from .register_producers import RegisterProducerRequest
    from .signed_bitfield import SignedBytePacket
    from .tcgen05.epilogue_dag import Tcgen05StagedEpilogue
    from .tcgen05.grouped_a_producer import GroupedAProducerPlan
    from .tcgen05.grouped_epilogue import GroupedWorklistEpiloguePlan
    from .tcgen05.row_reduction import Tcgen05RowReductionSink
    from .tcgen05.row_scatter import Tcgen05RowScatterSink
    from .tcgen05_lifecycle import Tcgen05LifecycleContext


@dataclasses.dataclass(frozen=True)
class Tcgen05AbStartupPrefill:
    """Exactly S initial packets, carried into the normal producer state.

    The startup guard uses a private clone. Only the later producer role
    advances the original state, before consuming its first scheduler record.
    """

    stages: int
    producer_state: str
    first_record: str

    def role_prelude(self) -> str:
        return (
            f"{self.first_record} = cutlass.Boolean(True)\n"
            f"for _tcgen05_prefill_resume in cutlass.range({self.stages}, unroll_full=True):\n"
            f"    {self.producer_state}.advance()"
        )


class Tcgen05Orientation(enum.Enum):
    MN = enum.auto()
    NM = enum.auto()


class Tcgen05GroupedDMode(enum.Enum):
    NONE = enum.auto()
    ALL_TILES = enum.auto()
    EDGE_ONLY = enum.auto()


class Tcgen05GroupedSchedulerMode(enum.Enum):
    """How a grouped persistent kernel selects its next logical tile."""

    DEVICE_GROUP_SEARCH = "device_group_search"
    RUNTIME_DIRECT = "runtime_direct"
    RUNTIME_CLC = "runtime_clc"


@dataclasses.dataclass(frozen=True)
class CuteTcgen05GroupedPlan:
    orientation: Tcgen05Orientation
    layout: str
    count: str
    sched_params: str
    problem_sizes: str
    starts: str
    metadata_idx: str
    group_idx: str
    cta_tile_idx_m: str
    cta_tile_idx_n: str
    problem_m: str
    problem_n: str
    problem_k: str
    global_m_start: str
    scheduler_mode: Tcgen05GroupedSchedulerMode = (
        Tcgen05GroupedSchedulerMode.DEVICE_GROUP_SEARCH
    )
    # Host-expanded per-logical-tile records for the runtime N,M worklist
    # direct scheduler.  Unlike ``static_problem_shapes``, this table is built
    # from the current worklist values by the launcher and is therefore reusable
    # by one compiled kernel across routing vectors.  ``total_clusters`` is a
    # runtime scalar because the table row count is launch metadata, not an AOT
    # problem signature.
    runtime_tile_records: str | None = None
    runtime_total_clusters: str | None = None
    static_problem_shapes: tuple[tuple[int, int, int], ...] | None = None
    static_group_quota_args: tuple[str, ...] = ()
    real_groups: str | None = None
    valid_m: str | None = None
    store_m: str | None = None
    direct_pointers: str | None = None
    direct_strides: str | None = None
    d_mode: Tcgen05GroupedDMode = Tcgen05GroupedDMode.NONE
    d_tensormap: str | None = None
    fixed_tensormaps: bool = False
    # N,M worklists carry their source-row tile explicitly so runtime metadata
    # validation and launch bounds consume the exact schedule selected by the
    # compiler.  For compact device layouts, ``layout`` names either the
    # ``split_sizes[G]`` or ``offsets[G + 1]`` tensor while ``problem_sizes``
    # and ``starts`` are kernel-local SMEM tensors.  ``m_size`` lets the
    # launcher derive a safe static cluster bound without reading layout
    # values on the host.
    source_m_tile: int | None = None
    m_size: int | None = None
    # The typed device-layout initializer writes this guarded input feature
    # extent into every group's N column. None keeps the generic panel decoder.
    device_n_size: int | None = None
    device_layout_kind: Literal["split_sizes", "offsets"] | None = None
    # The source program drops negative-address rows before applying its
    # static M cap; its original signed offset difference remains unchanged.
    clipped_negative_start: bool = False
    # Unpadded cumulative offsets of length G (no leading zero entry): group 0
    # starts at 0 and group g > 0 starts at ``offsets[g - 1]`` with end
    # ``offsets[g]``.
    offsets_implicit_zero: bool = False
    # A fixed rank-3 S2G descriptor encodes the clipped row interval through
    # coordinates. It retains ALL_TILES tail semantics without a mutable map.
    bounded_output_shift: bool = False
    worker_balance: GroupedBalancedWorkersPlan | None = None
    # A worklist whose program stores into rows of a flat buffer keeps every
    # row of the source's row loop, the rows ahead of the packed operand and
    # behind it among them (``worklist_program_store``).  The kernel's name
    # of a second SMEM table beside ``starts``: the source's first row of
    # each group, a 64-bit integer, which the prologue writes once.  The
    # schedule's own start of a group is where its tiles read the operand.
    source_starts: str | None = None
    full_coverage: Tcgen05GroupedFullCoveragePlan | None = None
    # Hardware CLC work stealing over the device-offset scheduler mailbox
    # (``SchedulerFamily.GROUPED_MAILBOX`` with ``is_clc_persistent=True``).
    mailbox_clc: bool = False
    # Optional gathered-A or pointwise-prologue producer plan (``cpasync``,
    # ``gather4``, or ``ldst``) for grouped worklists.
    a_producer_kind: str | None = None
    a_producer_plan: GroupedAProducerPlan | None = None
    # The device table's row intervals that start where the one before them
    # ends are folded into that one before the scheduler reads the table, so
    # a run of adjacent groups is tiled as one interval and only its end is a
    # padded tile.  Legal where a row's result depends on its group through
    # the group's interval alone.
    merge_adjacent_rows: bool = False
    # The output is a host zero fill that only this worklist's store touches:
    # the kernel zeroes the rows outside the device table's intervals and the
    # host fill becomes ``empty`` (``grouped_uncovered_rows``).  Under the
    # proof of ``merge_adjacent_rows``: the table's intervals are the rows
    # the kernel stores.
    zero_uncovered_rows: GroupedUncoveredRowsPlan | None = None

    def __post_init__(self) -> None:
        assert (self.valid_m is None) == (self.store_m is None)
        assert (self.orientation is Tcgen05Orientation.NM) == (self.valid_m is not None)
        assert (
            self.orientation is Tcgen05Orientation.NM or self.device_split_sizes
        ) == (self.source_m_tile is not None)
        assert (self.direct_pointers is None) == (self.direct_strides is None)
        assert (
            self.d_mode is Tcgen05GroupedDMode.NONE or self.bounded_output_shift
        ) == (self.d_tensormap is None)
        if self.bounded_output_shift:
            assert self.device_split_sizes
            assert self.d_mode is Tcgen05GroupedDMode.ALL_TILES
            assert not self.fixed_tensormaps
            assert self.direct_pointers is None
        if self.worker_balance is not None:
            assert (
                self.orientation is Tcgen05Orientation.NM
            ) == self.worker_balance.retire_idle
            assert self.device_split_sizes
            assert (
                self.scheduler_mode is Tcgen05GroupedSchedulerMode.DEVICE_GROUP_SEARCH
            )
            assert self.direct_pointers is None
            assert not self.fixed_tensormaps
            assert self.full_coverage is None
        assert not self.device_split_sizes or self.source_m_tile is not None
        if self.merge_adjacent_rows or self.zero_uncovered_rows is not None:
            assert self.device_split_sizes
            assert self.worker_balance is None
            assert not self.bounded_output_shift
            # (``cute_mma._grouped_table_holds_the_stored_rows``)
            assert not self.mailbox_clc
            assert self.a_producer_plan is None
            assert self.source_starts is None
            assert not self.offsets_implicit_zero
        if self.zero_uncovered_rows is not None:
            assert self.full_coverage is None
        assert self.device_n_size is None or (
            self.device_split_sizes and self.device_n_size > 0
        )
        assert self.device_layout_kind in (None, "split_sizes", "offsets")
        assert not self.clipped_negative_start or self.device_layout_kind == "offsets"
        assert (self.device_layout_kind is not None) == self.device_split_sizes
        assert (self.runtime_tile_records is None) == (
            self.runtime_total_clusters is None
        )
        if self.scheduler_mode is Tcgen05GroupedSchedulerMode.DEVICE_GROUP_SEARCH:
            assert self.runtime_tile_records is None
            assert self.runtime_total_clusters is None
        elif self.scheduler_mode in (
            Tcgen05GroupedSchedulerMode.RUNTIME_DIRECT,
            Tcgen05GroupedSchedulerMode.RUNTIME_CLC,
        ):
            assert self.runtime_tile_records is not None
            assert self.runtime_total_clusters is not None
            assert self.orientation is Tcgen05Orientation.NM
            assert not self.device_split_sizes
            assert self.static_problem_shapes is None
            if self.scheduler_mode is Tcgen05GroupedSchedulerMode.RUNTIME_CLC:
                assert self.fixed_tensormaps
        else:
            raise AssertionError(
                f"unhandled grouped scheduler mode: {self.scheduler_mode!r}"
            )
        if self.orientation is Tcgen05Orientation.NM:
            assert (
                self.uses_runtime_tile_table
                or self.real_groups is not None
                or self.device_split_sizes
            )
            assert self.fixed_tensormaps == (self.d_mode is Tcgen05GroupedDMode.NONE)
        if self.fixed_tensormaps:
            assert self.orientation is Tcgen05Orientation.NM
            assert not self.device_split_sizes
            assert self.direct_pointers is None
        if self.full_coverage is not None:
            assert self.orientation is Tcgen05Orientation.NM
            assert self.device_layout_kind == "offsets"
            assert self.clipped_negative_start
            assert not self.fixed_tensormaps
            assert self.direct_pointers is None
            assert self.d_mode is Tcgen05GroupedDMode.ALL_TILES
            assert (
                self.scheduler_mode is Tcgen05GroupedSchedulerMode.DEVICE_GROUP_SEARCH
            )
            assert self.source_m_tile == self.full_coverage.tile_m
            assert self.m_size == self.full_coverage.m
            assert int(self.count) == self.full_coverage.groups
        if self.static_problem_shapes is not None:
            assert self.orientation is Tcgen05Orientation.MN
            assert self.real_groups is None
        if self.static_group_quota_args:
            assert self.static_problem_shapes is not None
            assert len(self.static_group_quota_args) == len(self.static_problem_shapes)

    @property
    def device_split_sizes(self) -> bool:
        return self.m_size is not None

    @property
    def uses_runtime_tile_table(self) -> bool:
        return self.scheduler_mode in (
            Tcgen05GroupedSchedulerMode.RUNTIME_DIRECT,
            Tcgen05GroupedSchedulerMode.RUNTIME_CLC,
        )


class _CuteTcgen05Orientation(Protocol):
    @property
    def bm(self) -> int: ...

    @property
    def bn(self) -> int: ...

    @property
    def orientation(self) -> Tcgen05Orientation: ...


class _CuteTcgen05OrientationMixin:
    def _orientation(self) -> _CuteTcgen05Orientation:
        return cast("_CuteTcgen05Orientation", self)

    def _is_nm(self) -> bool:
        return self._orientation().orientation is Tcgen05Orientation.NM

    @property
    def source_tile_m(self) -> int:
        orientation = self._orientation()
        return orientation.bn if self._is_nm() else orientation.bm

    @property
    def source_tile_n(self) -> int:
        orientation = self._orientation()
        return orientation.bm if self._is_nm() else orientation.bn

    @property
    def accumulator_view(self) -> str:
        return "nm" if self._is_nm() else "mn"

    @property
    def output_view(self) -> str:
        return self.accumulator_view

    @property
    def d_store_view(self) -> str:
        return "nm_transposed" if self._is_nm() else "normal"

    @property
    def d_store_layout(self) -> str:
        layout = "COL_MAJOR" if self._is_nm() else "ROW_MAJOR"
        return f"cutlass.utils.layout.LayoutEnum.{layout}"


@dataclasses.dataclass(frozen=True)
class CuteTcgen05StoreValue(_CuteTcgen05OrientationMixin):
    lifecycle_context: Tcgen05LifecycleContext
    output_block_ids: tuple[int, ...]
    output_stores: tuple[Node, ...] | None = None
    # The stores that take one loop, which loads what all of them need before it
    # stores anything (``overwritten_inputs.one_store_loop``).
    one_store_loop: tuple[Node, ...] = ()
    bm: int = 0
    bn: int = 0
    bk: int = 0
    # Shared memory the A/B and C rings leave in the one CTA that a tile
    # renders as when it cannot keep the cluster its config names
    # (``cute_mma``'s ``_decline_demoted_cluster_rings``); ``None`` on every
    # other tile. The store lowering holds the row stages that the
    # accumulator's stores allocate against it
    # (``stage_tcgen05_demoted_rows``).
    demoted_cta_smem_left: int | None = None
    tiled_mma: str = ""
    thr_mma: str = ""
    # Epilogue warps per warp group (the four TMEM datapath warps the CUTLASS
    # partition helpers address through ``epi_tidx``).
    epi_warp_count: int = 0
    # Epilogue warp groups (``tcgen05_epi_warp_groups``): ``epi_group`` /
    # ``epi_leader`` are the per-warp group index and leader-warp predicate
    # the role prefix defines when there are several groups ("" otherwise).
    epi_warp_groups: int = 1
    epi_group: str = ""
    epi_leader: str = ""
    epi_acc_frag_base: str = ""
    epi_tidx: str = ""
    warp_idx: str = ""
    epi_tile: str = ""
    # Stages of each output's TMA-store C ring: ``c_stages_per_group`` per
    # epilogue warp group, ``c_stage_count`` in total.
    c_stage_count: int = 0
    c_stages_per_group: int = 0
    epilog_sync_barrier_id: int = 0
    tmem_load_atom: str = ""
    epilogue_rest_mode: str = ""
    tma_store_atom: str = ""
    tma_store_tensor: str = ""
    tail_tma_store_atom: str = ""
    tail_tma_store_tensor: str = ""
    role_local_tile_counter: str = ""
    # The CTA's last output tile stages its subtiles in the drained A ring
    # (``cute_mma``'s ``tcgen05_last_tile_staging``): the A ring's SMEM pointer
    # and the work tile one step ahead of the epilogue role's, which the
    # role's scheduler lookahead binds (the tile is the last when that one is
    # not valid); "" on every other store.
    last_tile_smem: str = ""
    # Second drained staging ring (``smem_b``) for N-paired last-tile staging
    # (subtile 0 stages in ``smem_a``, subtile 1 in ``smem_b``); "" otherwise.
    last_tile_smem_sub1: str = ""
    last_tile_next_work: str = ""
    # The K-split cluster's partial exchange (``tcgen05_cluster_split_k``):
    # the pair's split index, the receive buffer and its transaction mbarrier
    # (``split_k_exchange.render_split_k_cluster_exchange``); "" on every other
    # store. The buffer holds fp32 partials, or the 16-bit output dtype's
    # (``split_k_cluster_exchange_dtype``, ``tcgen05_split_k_exchange="output"``).
    split_k_cluster_idx: str = ""
    split_k_cluster_recv: str = ""
    split_k_cluster_recv_bar: str = ""
    split_k_cluster_exchange_dtype: torch.dtype | None = None
    # The cluster's K splits (lanes) and whether they are the CTAs of a
    # one-CTA tile's ``(1, S, 1)`` cluster (``tcgen05_split_k_cluster``)
    # rather than the 4-CTA cluster's two pairs.
    split_k_cluster_splits: int = 2
    split_k_cluster_one_cta: bool = False
    use_role_local_epi: bool = False
    use_tma_store_epilogue: bool = False
    tma_store_full_tiles_only: bool = False
    partial_output_tma_store: bool = False
    # The partial-output store's staged rows load one tile ahead
    # (``cute_mma``'s ``tcgen05_partial_output_row_lookahead``).
    partial_output_row_lookahead: bool = False
    partial_output_row_lookahead_promote_f32: bool = False
    # The epilogue-issued aux ring refills across the role's tiles
    # (``cute_mma``'s ``tcgen05_epi_tma_cross_tile``).
    epi_tma_cross_tile: bool = False
    # Element dtype the tcgen05 epilogue tile is sized by (the matmul plan's:
    # the widest output store's); ``None`` sizes it by the store's own dtype.
    epi_elem_dtype: torch.dtype | None = None
    explicit_epi_tile_m: int | None = None
    explicit_epi_tile_n: int | None = None
    explicit_d_store_box_n: int | None = None
    shifted_root: bool = False
    contiguous_output_begin: int | None = None
    segment_store_m_offset: str = ""
    segment_store_start: str = ""
    segment_store_actual_m: str = ""
    segment_store_valid_m_bound: str = ""
    segment_store_uses_load_mask: bool = False
    segment_store_node: Node | None = None
    segment_store_row_index: Node | None = None
    segment_store_valid_m: Node | None = None
    orientation: Tcgen05Orientation = Tcgen05Orientation.MN
    output_column_major: bool = False
    row_union: GroupedRowUnionPlan | None = None
    # The worklist's rows go to table-read destinations
    # (``grouped_row_placement``): the epilogue stores each row itself
    # (``tcgen05/row_placement_store.py``) and no TMA store is issued.
    row_placement: GroupedRowPlacement | None = None
    # ``tcgen05_split_k``: CTA-uniform predicate naming the tile's last
    # arriving split (the only CTA that runs the output stores).
    split_k_last: str = ""
    # A members loop's store (``cute_mma._mma_member_chains``): the member
    # whose columns it drains, the member count and the member tile's N.
    # The accumulator holds ``member_count * member_bn`` columns (``bn``).
    member_index: int = 0
    member_count: int = 1
    member_bn: int = 0
    # Whether a CTA pair splits every member's rows in halves, one per CTA
    # (the accumulator's columns then run half 0 of each member, then half 1).
    member_halves: bool = False
    # Member-major tiles (``cute_mma._tcgen05_member_major_tiles``: required,
    # ``cute_mma.tcgen05_member_major``, or picked by the
    # ``tcgen05_member_major`` knob): the accumulator is one member's tile,
    # and only the store of the tile's member runs
    # (``if <member_index_var> == member_index``).
    member_major: bool = False
    member_index_var: str | None = None
    # The accumulator is the program's output tile transposed (a swapped
    # GEMM, ``cute_mma._MmaOperandAnalysis.swapped``): the epilogue stores
    # it through the destination's transposed view, whose (rows, columns)
    # are the MMA's (M, N), the program's (N, M).
    transposed_output: bool = False
    # Number of leading passthrough (block_size=1) batch axes on the output
    # store (0 for rank-2, 1 for rank-3, 2 for rank-4 nested [1, 1] batches).
    leading_passthrough_count: int = 0
    # Row-group factor ``g > 1`` when ``tma_shifted`` groups contiguous odd-K
    # rows of A as ``(M // g, g * K)`` and stores D as ``(M // g, N, g)``.
    tma_shifted_row_group: int = 1
    tma_shifted_m_size: int | None = None
    # Hybrid ``(128, 32) x 2 + (128, 16) x 1`` column-major TMA-store epilogue
    # for 16-bit CtaGroup.TWO tiles with ``bn % 32 == 16`` (``bn >= 48``).
    col_major_hybrid_32_16: bool = False
    mma_slice_tidx: str = ""

    @property
    def source_tile_n(self) -> int:
        # a member store's or grouped dual-B store's destination tile is its logical N
        if self.member_count > 1 or self.grouped_dual_b:
            return self.member_bn
        return super().source_tile_n

    def member_acc_subtile(self, subtile: str, count: str) -> str:
        """The accumulator subtile that destination subtile ``subtile`` of a
        member store reads, of the ``count`` its member owns (a members
        loop, ``cute_mma._mma_member_chains``); ``subtile`` itself
        otherwise. On a CTA pair each CTA's B stage stacks half of every
        member, so member ``g``'s columns are ``[v * G * h + g * h, ... + h)``
        for halves ``v = 0, 1`` of ``h = count // 2`` subtiles each.
        """
        if self.member_count <= 1 or self.member_major:
            return f"cutlass.Int32({subtile})"
        g, members = self.member_index, self.member_count
        if self.member_halves:
            half = f"({count} // 2)"
            return (
                f"cutlass.Int32(({subtile} // {half}) * ({members} * {half}) "
                f"+ {g} * {half} + {subtile} % {half})"
            )
        return f"cutlass.Int32({g} * {count} + {subtile})"

    # The persistent split's partial exchange (rendered source,
    # ``split_k_exchange.render_split_k_exchange_persistent``): the epilogue
    # role runs it ahead of each unit's store, which it then guards with
    # ``split_k_last``.  Empty on the flat split, whose exchange the
    # pipeline emits in the shared tile body.
    split_k_exchange: str = ""
    # The reducer's sum of the other splits' slabs into each subtile's
    # TMEM read (``split_k_exchange.render_split_k_store_addend``, with its
    # subtile and fragment placeholders), which the store renders after the
    # read; empty without a persistent split.
    split_k_addend: str = ""
    # Dual-accumulator stacked-B (``tcgen05/dual_b.py``): two contractions
    # sharing A lowered into one ``2 * dual_b_source_bn``-wide UMMA, or
    # swapped 1-CTA dual-A (``dual_b_swapped=True``) sharing B.
    dual_b: bool = False
    dual_b_source_bn: int = 0
    dual_b_swapped: bool = False
    # Grouped worklist pointwise epilogue (store or D-less scatter-add sink)
    # composed directly over ``lower_fx_dag_to_tensorssa`` / ``emit_fx_dag``.
    grouped_epilogue: GroupedWorklistEpiloguePlan | None = None
    # Grouped dual-B shared-A worklist: TMEM holds ``[acc_0 | acc_1]`` across
    # ``2 * source_tile_n`` columns while the single output store writes
    # ``source_tile_n`` columns via ``grouped_epilogue``.
    grouped_dual_b: bool = False
    grouped_dual_b_tiled_mma: str = ""

    @property
    def d_store_layout(self) -> str:
        if self.output_column_major:
            return "cutlass.utils.layout.LayoutEnum.COL_MAJOR"
        return super().d_store_layout

    def __post_init__(self) -> None:
        explicit_tile_values = (
            self.explicit_epi_tile_m,
            self.explicit_epi_tile_n,
            self.explicit_d_store_box_n,
        )
        assert all(value is None for value in explicit_tile_values) or all(
            value is not None for value in explicit_tile_values
        )
        if self.explicit_d_store_box_n is not None:
            assert self.explicit_epi_tile_n == self.explicit_d_store_box_n
        if self.c_stages_per_group == 0:
            object.__setattr__(self, "c_stages_per_group", self.c_stage_count)
        assert self.epi_warp_groups >= 1
        assert self.c_stage_count == self.c_stages_per_group * self.epi_warp_groups
        assert (
            (self.epi_warp_groups > 1) == bool(self.epi_group) == bool(self.epi_leader)
        )

    @property
    def has_explicit_epilogue_tile(self) -> bool:
        return self.explicit_epi_tile_m is not None


def tcgen05_store_site_key(value: CuteTcgen05StoreValue) -> int:
    """The key of an accumulator's store sites: its pipeline's lifecycle,
    which the store values of one accumulator share (the members loop's
    per-member values, ``cute_mma._mma_member_chains``)."""
    return id(value.lifecycle_context)


@dataclasses.dataclass(frozen=True)
class CuteTcgen05MatmulPlan(_CuteTcgen05OrientationMixin):
    """Kernel-wide tcgen05 collective contract selected by CuTe matmul codegen.

    The warp-role order is part of the codegen contract: epilogue warps occupy
    the low warp IDs, then one MMA-exec warp, AB/TMA-load warps, optional
    scheduler warps, and optional C-input/aux warps. Predicate builders,
    pipeline arrive counts, and generated launch metadata all derive from this
    layout, so changes here are behavioral changes.
    """

    bm: int
    bn: int
    bk: int
    k_tile_count: int
    cluster_m: int
    is_two_cta: bool
    uses_role_local_persistent_body: bool
    cta_thread_count: int
    physical_m_threads: int
    acc_stage_count: int
    ab_stage_count: int
    c_stage_count: int
    epi_warp_count: int
    # The actual logical M/N offset names, independent of block numbering
    # and launch-axis ordering. Auxiliary producers share these coordinates
    # with the MMA and epilogue roles after PID remapping.
    output_offsets: tuple[str, str] | None = None
    ab_load_warp_count: int = 1
    # Operand element size in bytes (1 for FP8, 2 for FP16/BF16, 4 for TF32).
    input_dtype_bytes: int = 2
    # The K tiles the role-local pair runs (``tcgen05_two_cta_max_k_tiles`` of
    # the operand dtype).
    max_two_cta_k_tiles: int = TCGEN05_TWO_CTA_MAX_K_TILES
    one_shot_role_scheduler: bool = False
    # Dedicated scheduler warp count for ROLE_LOCAL_WITH_SCHEDULER. Default
    # zero keeps MONOLITHIC's historical role IDs; one adds a scheduler warp
    # after the AB-load warp that publishes work-tile metadata through the
    # scheduler pipeline.
    scheduler_warp_count: int = 0
    sched_stage_count: int = 0
    # Optional C-input / auxiliary-tensor warp. WITH_SCHEDULER may lift this
    # to one warp; launched_warp_count still rounds to a warpgroup-aligned
    # envelope, so the lifted warp occupies the previous inert padding slot.
    # The scheduler-pipeline arrive count includes this warp only when the
    # productive aux-body gate is open.
    c_input_warp_count: int = 0
    # Optional epilogue store/drain warp (Workstream A Stage 3, cycle 91).
    # WITH_SCHEDULER may lift this to one warp; like ``c_input_warp_count`` the
    # lifted warp occupies the previous inert padding slot so
    # ``launched_warp_count`` stays warpgroup-aligned (no extra warp launched).
    # The store warp's body is inert in cycle 91 (the TMA-D store still runs on
    # warp 0); Stage 4 moves the R2S->TMA-D drain onto it. It sits at the END of
    # the warp-id order (after the C-input warp) so existing warp ids do not
    # shift.
    store_warp_count: int = 0
    # Warpgroup-aligned grouped A-producer warps (4, 8, or 16) at warp 8+ so
    # ``setmaxregister`` stays warpgroup-uniform across epi / ctrl / a_producer.
    grouped_a_producer_warp_count: int = 0
    # Cooperative N-cluster A-sharing factor for grouped ldst prologues (1 =
    # per-CTA, 2 = cluster_n=2 half-row split + DSMEM peer broadcast with warp 7
    # forwarding a_coop_rx -> M-pair leader a_full).
    grouped_a_coop_n: int = 1
    # Dedicated transform warps (4 or 8, starting at warp 8) for unified
    # operand-A / operand-B prologues, plus optional cooperative N-cluster
    # DSMEM A-sharing (``prologue_coop_n == 2``) using an idle control warp.
    prologue_xform_warp_count: int = 0
    prologue_coop_n: int = 1
    # True when a 1-CTA TMEM-A launch allocates 256 TMEM columns and runs
    # without ``setmaxregister`` so 2 CTAs co-reside per SM.
    tmem_a_two_cta_per_sm: bool = False
    has_side_k_reduction: bool = False
    persistence_model: str = "static_persistent"
    cluster_n: int = 1
    # K splits per output tile on the cluster's N lanes
    # (``tcgen05_cluster_split_k``): 2 makes the two CTA pairs of a
    # ``cluster_n=2`` cluster split one tile's K instead of taking two N
    # tiles; the scheduler then counts ``cluster_split_k`` virtual N tiles
    # per output tile.
    cluster_split_k: int = 1
    # ``tcgen05_split_k`` on the persistent role-local pipeline: the
    # scheduler's dim 2 (the L extent of an unbatched kernel) carries
    # ``persistent_split_k`` K splits per output tile, so each split is a
    # work unit of its own.  Every role decodes the unit's split index from
    # its work tile and walks that split's K range
    # (``split_k_exchange.render_split_k_prologue_persistent`` over
    # ``persistent_split_k_names``: split index, K-tile begin / end, K begin /
    # end; ``persistent_split_k_geometry``: K tiles, block K, K extent); the
    # epilogue role exchanges the partials (``render_split_k_exchange_persistent``).
    persistent_split_k: int = 1
    persistent_split_k_names: tuple[str, ...] = ()
    persistent_split_k_geometry: tuple[int, int, int] | None = None
    # ``tcgen05_split_k_cluster`` on a one-CTA tile: the ``cluster_split_k``
    # splits run on a ``(1, S, 1)`` cluster of CTA-local pipelines, whose N
    # extent the scheduler reads (``_tcgen05_cluster_n``).
    cluster_split_k_one_cta: bool = False
    # ``tcgen05_fallback_cluster``: the 4-CTA cluster launches with its pair
    # as the fallback; both bodies walk this (2, 2, 1) schedule, and a
    # static grid launches a slot per four SMs instead of per co-resident
    # 4-CTA cluster.
    fallback_cluster: bool = False
    l2_swizzle_size: int = 1
    tma_store_full_tiles_only: bool = False
    # M-paired tiles: number of 256-row UMMA subtiles per work tile along M
    # (block_m // mma tile M). 2 stages B once per K stage and shares it
    # across both subtiles, with one TMEM accumulator stage per subtile.
    m_subtile_count: int = 1
    # N-paired tiles: number of UMMA subtiles per work tile along N
    # (block_n // mma tile N). 2 stages A once per K stage and shares it
    # across both subtiles, with one TMEM accumulator stage per subtile.
    n_subtile_count: int = 1
    # Swapped operand orientation (``tcgen05_swap_ab=True``): logical N is the
    # MMA's physical M axis and logical M is its physical N axis.
    swap_ab: bool = False
    flat_role_launch_warp_count: int | None = None
    grouped: CuteTcgen05GroupedPlan | None = None
    row_union: GroupedRowUnionPlan | None = None
    # Per-anchor auxiliary descriptors discovered by the forward FX walker. This
    # is store-fusion metadata, not a collective compatibility field:
    # two matmuls with identical collective parameters but different downstream
    # aux tensors must share one collective plan. compare=False is also required
    # because descriptor equality reaches tensor-valued fields whose ``==`` does
    # not produce a scalar bool suitable for dataclass equality.
    aux_tensor_descriptors: tuple[Tcgen05AuxTensorDescriptor, ...] = dataclasses.field(
        default=(), compare=False
    )
    allow_c_input_aux: bool = True

    def __post_init__(self) -> None:
        if self.row_union is not None:
            assert self.grouped is None
            assert self.uses_role_local_persistent_body
            if self.row_union.linear_record_clc:
                assert self.has_scheduler_warp and self.is_clc_persistent
                protocol = self.row_union.paired_protocol
                assert protocol is not None
                assert self.sched_stage_count == protocol.scheduler_stages
                assert self.c_input_warp_count == self.store_warp_count == 0
                assert self.epi_warp_count == 4 and self.ab_load_warp_count == 1
            else:
                assert not self.has_scheduler_warp
                assert not self.is_clc_persistent
            if self.row_union.schedule is None:
                assert not self.is_two_cta and self.cluster_m == self.cluster_n == 1
            else:
                schedule = self.row_union.schedule
                assert self.is_two_cta
                assert (self.bm, self.bn, self.bk) == (
                    schedule.mma_m,
                    schedule.mma_n,
                    schedule.block_k,
                )
                assert (self.cluster_m, self.cluster_n) == (
                    schedule.cluster_m,
                    schedule.cluster_n,
                )
        if self.grouped is None:
            return
        scheduler_mode = self.grouped.scheduler_mode
        if scheduler_mode is Tcgen05GroupedSchedulerMode.DEVICE_GROUP_SEARCH:
            if self.grouped.mailbox_clc:
                assert self.uses_role_local_persistent_body
                assert self.has_scheduler_warp
                assert self.is_clc_persistent
                assert self.grouped.device_split_sizes
                assert self.grouped.device_layout_kind == "offsets"
                return
            if self.grouped.orientation is Tcgen05Orientation.NM:
                assert self.uses_role_local_persistent_body
                assert self.has_scheduler_warp
                assert not self.is_clc_persistent
            return
        if scheduler_mode is Tcgen05GroupedSchedulerMode.RUNTIME_DIRECT:
            assert self.uses_role_local_persistent_body
            assert not self.has_scheduler_warp
            assert not self.is_clc_persistent
            return
        if scheduler_mode is Tcgen05GroupedSchedulerMode.RUNTIME_CLC:
            assert self.uses_role_local_persistent_body
            assert self.has_scheduler_warp
            assert self.is_clc_persistent
            return
        raise AssertionError(f"unhandled grouped scheduler mode: {scheduler_mode!r}")

    @property
    def orientation(self) -> Tcgen05Orientation:
        if self.row_union is not None and self.row_union.schedule is not None:
            return Tcgen05Orientation.NM
        return self.grouped.orientation if self.grouped else Tcgen05Orientation.MN

    @property
    def c_input_aux_tensor_descriptors(self) -> tuple[Tcgen05AuxTensorDescriptor, ...]:
        """Aux descriptors staged by the C-input warp
        (``Tcgen05AuxTensorDescriptor.stages_through_smem_ring``).

        The producer scheduler is 2-D only: broadcast row vectors,
        leading-passthrough rank-3 residuals, boolean masks, multi-member
        loops, and swapped plans stay on the direct per-thread load path.
        So do the operands of an output that threads store in partial tiles.
        """
        if not self.allow_c_input_aux:
            return ()
        return tuple(
            d for d in self.aux_tensor_descriptors if d.stages_through_smem_ring
        )

    @property
    def epi_tma_aux_tensor_descriptors(self) -> tuple[Tcgen05AuxTensorDescriptor, ...]:
        """Aux descriptors staged by the epilogue-issued ``epi_tma`` ring
        (``Tcgen05AuxTensorDescriptor.stages_through_epi_tma_ring``):
        exact-shape rank-2 or rank-3 non-bool operands."""
        return tuple(
            d for d in self.aux_tensor_descriptors if d.stages_through_epi_tma_ring
        )

    @property
    def is_clc_persistent(self) -> bool:
        # Lazy import keeps this CuTe state module out of strategy import cycles
        # and compares against the enum value, so an enum rename does not leave a
        # stale string literal silently evaluating false.
        from .strategies import Tcgen05PersistenceModel

        return self.persistence_model == Tcgen05PersistenceModel.CLC_PERSISTENT.value

    @property
    def exec_warp_id(self) -> int:
        # Epilogue warps are first so the historical MONOLITHIC role predicates
        # and accumulator partitioning stay stable.
        return self.epi_warp_count

    @property
    def ab_load_warp_begin(self) -> int:
        return self.exec_warp_id + 1

    @property
    def ab_load_warp_end(self) -> int:
        return self.ab_load_warp_begin + self.ab_load_warp_count

    @property
    def tma_warp_id(self) -> int:
        return self.ab_load_warp_begin

    @property
    def has_scheduler_warp(self) -> bool:
        return self.scheduler_warp_count > 0

    @property
    def scheduler_warp_id(self) -> int:
        # Dedicated scheduler warps sit after AB/TMA-load warps. Callers must
        # guard this read because MONOLITHIC has no scheduler warp.
        assert self.has_scheduler_warp, (
            "scheduler_warp_id is only valid when scheduler_warp_count > 0"
        )
        return self.ab_load_warp_end

    @property
    def persistent_scheduler_owner_warp_id(self) -> int:
        # MONOLITHIC scheduling rides on the TMA warp. WITH_SCHEDULER moves
        # ownership to the dedicated scheduler warp that broadcasts work tiles.
        if self.has_scheduler_warp:
            return self.scheduler_warp_id
        return self.tma_warp_id

    @property
    def has_c_input_warp(self) -> bool:
        return self.c_input_warp_count > 0

    @property
    def c_input_warp_id(self) -> int:
        # The C-input warp is only valid in scheduler-backed role-local kernels;
        # it sits after the scheduler warp and consumes the aux pipeline.
        assert self.has_c_input_warp, (
            "c_input_warp_id is only valid when c_input_warp_count > 0"
        )
        return self.scheduler_warp_id + self.scheduler_warp_count

    @property
    def has_store_warp(self) -> bool:
        return self.store_warp_count > 0

    @property
    def store_warp_id(self) -> int:
        # The store warp is only valid in scheduler-backed role-local kernels;
        # it sits at the END of the warp-id order — after the C-input warp (if
        # present) — so adding it never shifts existing warp ids. With sched=1
        # and no C-input that puts it at warp id 7 (warpgroup 1, warps 4-7),
        # which is the former inert padding slot.
        assert self.has_store_warp, (
            "store_warp_id is only valid when store_warp_count > 0"
        )
        return (
            self.scheduler_warp_id + self.scheduler_warp_count + self.c_input_warp_count
        )

    @property
    def has_grouped_a_coop_fwd_warp(self) -> bool:
        return self.grouped_a_coop_n > 1

    @property
    def grouped_a_coop_fwd_warp_id(self) -> int:
        assert self.has_grouped_a_coop_fwd_warp
        assert (
            self.epi_warp_count == 4
            and self.ab_load_warp_count == 1
            and self.scheduler_warp_count <= 1
            and self.c_input_warp_count == 0
            and self.store_warp_count == 0
        )
        return 7

    @property
    def has_grouped_a_producer_warps(self) -> bool:
        return self.grouped_a_producer_warp_count > 0

    @property
    def grouped_a_producer_warp_begin(self) -> int:
        base_warps = (
            self.epi_warp_count
            + 1
            + self.ab_load_warp_count
            + self.scheduler_warp_count
            + self.c_input_warp_count
            + self.store_warp_count
            + (1 if self.has_grouped_a_coop_fwd_warp else 0)
        )
        return ((base_warps + 3) // 4) * 4

    @property
    def grouped_a_producer_warp_end(self) -> int:
        return self.grouped_a_producer_warp_begin + self.grouped_a_producer_warp_count

    @property
    def _base_ctrl_warp_end(self) -> int:
        return (
            self.epi_warp_count
            + 1
            + self.ab_load_warp_count
            + self.scheduler_warp_count
            + self.c_input_warp_count
            + self.store_warp_count
        )

    @property
    def has_prologue_coop_fwd_warp(self) -> bool:
        return self.prologue_coop_n > 1

    @property
    def prologue_coop_fwd_warp_id(self) -> int:
        assert self.has_prologue_coop_fwd_warp, (
            "prologue_coop_fwd_warp_id requires prologue_coop_n > 1"
        )
        ctrl_end = self._base_ctrl_warp_end
        assert ctrl_end < self.epi_warp_count + 4, (
            "prologue_coop_fwd_warp_id requires a free slot in the control warpgroup"
        )
        return ctrl_end

    @property
    def has_prologue_xform_warps(self) -> bool:
        return self.prologue_xform_warp_count > 0

    @property
    def prologue_xform_warp_begin(self) -> int:
        base_ctrl = self._base_ctrl_warp_end + (
            1 if self.has_prologue_coop_fwd_warp else 0
        )
        return ((base_ctrl + 3) // 4) * 4

    @property
    def prologue_xform_warp_end(self) -> int:
        return self.prologue_xform_warp_begin + self.prologue_xform_warp_count

    @property
    def role_warp_count(self) -> int:
        return (
            self._base_ctrl_warp_end
            + (1 if self.has_grouped_a_coop_fwd_warp else 0)
            + self.grouped_a_producer_warp_count
            + (1 if self.has_prologue_coop_fwd_warp else 0)
            + self.prologue_xform_warp_count
        )

    @property
    def launched_warp_count(self) -> int:
        if self.has_prologue_xform_warps:
            return self.prologue_xform_warp_end
        # ``setmaxregister`` is warpgroup-uniform on Blackwell: all 4 warps in a
        # warpgroup must request a compatible register budget. Scheduler-backed
        # kernels therefore round the role count up to a full warpgroup. With
        # the default C-input / store counts this pads 7 role warps to 8; with
        # one C-input OR one store warp (cycle 91, Workstream A Stage 3), that
        # warp occupies the former padding slot and the launch stays at 8.
        # MONOLITHIC keeps its historical 6-warp launch because generated-code
        # golden pins and validated runtime behavior depend on that shape.
        if self.has_grouped_a_producer_warps:
            return self.grouped_a_producer_warp_end
        if self.has_scheduler_warp:
            warpgroup = 4
            return (self.role_warp_count + warpgroup - 1) // warpgroup * warpgroup
        return self.role_warp_count

    @property
    def block_shape(self) -> tuple[int, int, int]:
        if self.flat_role_launch_warp_count is not None:
            assert self.flat_role_launch_warp_count >= self.role_warp_count
            return (self.physical_m_threads * self.flat_role_launch_warp_count, 1, 1)
        return (self.physical_m_threads, self.launched_warp_count, 1)


@dataclasses.dataclass(frozen=True)
class Tcgen05EpiRowPrefetch:
    """A staged row-vector operand the epilogue role loads one tile ahead.

    ``program_id``'s static role-local while renders ``issue(translate,
    slot, suffix)`` ahead of its loop for the role's first tile and at the
    top of every iteration for the next one, on a lookahead copy of the
    role's tile scheduler: ``translate`` maps each of ``coordinates`` (the
    store lowering's expressions over the current tile's coordinates) onto
    the lookahead tile's, ``slot`` is the SMEM row slot the asynchronous copy
    fills and ``suffix`` keeps the two renderings' locals apart. The store
    lowering then waits for the current tile's copy (``cp.async.wait_group
    1``) where it used to copy the row synchronously.
    """

    coordinates: tuple[str, ...]
    issue: Callable[[Callable[[str], str], str, str], str]


@dataclasses.dataclass(frozen=True)
class Tcgen05EpiAuxLookahead:
    """The next tile's partition of the epilogue-issued aux ring.

    ``scheduler_pids`` renders this at the top of each iteration — from a
    lookahead copy of the tile scheduler one step ahead on the static
    role-local walk, or by peeking the next scheduler-mailbox entry after
    releasing the current tile on the scheduler-warp and CLC role-local walks
    (``_build_role_local_while_with_scheduler``) — setting
    ``valid = <the next work tile is a logical tile>`` and emitting
    ``bind(translate)``: the next tile's TMA partitions of the staged
    operands, ``translate`` mapping each of ``coordinates`` (the store
    lowering's expressions over the current tile's coordinates) onto the next
    tile's. The tile's own epilogue issues the next tile's first ring stages
    in its last subtiles' refills when ``valid``; the loop then sets
    ``issued = valid`` behind the tile's body (``issued`` starts False), and
    the next tile skips the prefetch those stages replaced.
    """

    coordinates: tuple[str, ...]
    valid: str
    issued: str
    bind: Callable[[Callable[[str], str]], str]


@dataclasses.dataclass(frozen=True)
class CuteVloopWrapperFact:
    """A grid tile axis partitioned into an outer lane loop x constexpr V-loop.

    Recorded by ``PerThreadNDTileStrategy.codegen_grid`` for every
    ``VecLaneWrapper`` so the late vector-loop sinking pass can identify the
    V-loop by its constexpr lane variable and reason about the per-element
    index (``index_var = base_index_var + vec_lane_var``) and bounds mask.
    """

    block_id: int
    vec_width: int
    lane_var: str
    vec_lane_var: str
    base_index_var: str
    index_var: str
    # The block's bounds mask variable, or None when the strategy elided it.
    mask_var: str | None
    # The tile extent is a proven multiple of ``vec_width`` and the tile
    # starts at zero, so every V-wide chunk lies entirely inside or entirely
    # outside the extent: a bound on the per-element index is equivalent to
    # the same bound on the chunk base.
    uniform_vector_mask: bool
    # The tile starts at zero with a unit step, so every per-thread chunk
    # base is a multiple of ``vec_width`` (the extent may still be dynamic:
    # a jagged tile's chunks can straddle it).
    chunk_base_aligned: bool = False


@dataclasses.dataclass(frozen=True)
class CuteVloopLoadFact:
    """A scalar tile load that a sunk V-loop may turn into one vector load.

    Recorded by the load lowering (keyed by the scalar pointer expression)
    when the site addresses the vectorized grid axis at its stride-1 dim with
    the plain per-element index but sits inside loops nested in the V-loop,
    where the ordinary hoist above the V-loop cannot reach it.
    """

    vec_lane_var: str
    tensor_name: str
    vec_width: int
    dtype: torch.dtype
    # The site's cache-policy marker, applied to the vector form of the load.
    eviction_suffix: str
    # Every V-aligned chunk whose first element the program reads lies
    # inside the tensor (its extent along the lane dim is a multiple of V
    # and the chunk bases are V-aligned), so a chunk straddling a dynamic
    # tile extent may be loaded whenever its first lane is in bounds.
    whole_chunks_in_tensor: bool = False
    # A gather that is found through the graphs around its loop only
    # (``_cute_flat_gather_sink_pointer``).  A V-loop that does not sink with it is
    # tried without it.
    through_graphs: bool = False


@dataclasses.dataclass(frozen=True)
class CuteVloopStoreFact:
    """A scalar tile store that a sunk V-loop may turn into one vector store.

    The store-side twin of ``CuteVloopLoadFact``: recorded by the store
    lowering (keyed by the scalar pointer expression) when the site
    addresses the vectorized axis at its stride-1 dim with the plain
    per-element index inside loops nested in the V-loop.  The sink pass
    collects the V per-lane values and flushes them after the V-loop with
    one ``_cute_store_u32_vec`` / ``_cute_store_u16_vec``.
    """

    vec_lane_var: str
    tensor_name: str
    vec_width: int
    dtype: torch.dtype


# Stand-in codegen result for a node the tcgen05 fragment epilogue emits later
# (``Backend.deferred_node_codegen``); the committed store checks for it.
DEFERRED_TCGEN05_FRAGMENT_EPILOGUE = object()


def is_deferred_tcgen05_fragment_epilogue(value: object) -> bool:
    return value is DEFERRED_TCGEN05_FRAGMENT_EPILOGUE


# Stand-in codegen result for a node of a tcgen05 row-reduction sink, which
# the sink's store emits (``tcgen05.row_reduction``).
DEFERRED_TCGEN05_ROW_REDUCTION = object()

# Stand-in codegen result for a node of a tcgen05 row-scatter sink, which the
# sink's store or atomic emits (``tcgen05.row_scatter``).
DEFERRED_TCGEN05_ROW_SCATTER = object()


class CuteDeviceFunctionState:
    """CuTe-owned state for one DeviceFunction codegen instance.

    The fields are grouped by the emitter family that owns them
    (``cute/state.py``): ``tcgen05`` (the GEMM pipeline), ``flash`` (the
    attention bodies), ``lanes`` (lane loops, thread axes, the launch shape)
    and ``root_plans`` (the whole-root plan slots); a few kernel-wide node
    facts stay flat.
    """

    def __init__(self) -> None:
        self.private_grid_init_arg: str | None = None
        self.split_store_owners: dict[Node, int] = {}
        # Of a kernel with ``hl.split``: arms that the config rules out and bodies of
        # loops with no pass (``view_subtile.graphs_run``).
        self.graphs_that_never_run: set[Graph] = set()
        self.tcgen05 = CuteTcgen05State()
        self.flash = CuteFlashState()
        self.lanes = CuteLaneState()
        self.root_plans = CuteRootPlans()
        self.installed_staged_roots: set[int] = set()
        self.staged_indexed_block: tuple[int, int, int] | None = None
        # Kernel-wide per-node lowering facts.
        self.explicit_rng_seed_exprs: set[str] = set()
        self.uniform_comparison_marker: str | None = None
        # The DSL type of each name a hoisted uniform cutoff binds
        # (``lower_uniform_comparisons``), which its tuple assignment does not
        # show: ``sweep_values`` types a carried dropout mask from them.
        self.uniform_cutoff_dtypes: dict[str, str] = {}
        # Variable name -> ``max`` / ``min``: the variables that hold the
        # result of an elementwise maximum or minimum, recorded as each is
        # emitted (``handler_ops._nan_extremum``), and their plain copies
        # (``tracing_ops``).  An extremum that reads one of its own kind
        # chains with it.
        self.extremum_results: dict[str, str] = {}
        # Variables holding a universal or warp MMA's accumulator read after
        # its K loop (``cute_mma``): the MMA lowering types them (fp32, or
        # int32 for int8 operands), so a K-loop carry keeps them as emitted.
        self.mma_result_vars: set[str] = set()
        # A constant of the config and the float dtype it is rounded to
        # (``e_fp16``) -> the name that the kernel's preamble binds to the
        # rounded number (``handler_ops.config_constant_in_dtype``).
        self.rounded_constants: dict[str, str] = {}
        # A node of the device graphs -> whether everything that it reads
        # is a number when the kernel is traced
        # (``handler_ops.reads_numbers_alone``): each node is asked once.
        self.numbers_alone: dict[Node, bool] = {}
        # A node -> whether a reciprocal root of a number in a power is
        # among the numbers that it is computed from, and the numbers of
        # the device function's graphs in an expression with such a root,
        # which are left as the DSL computes them
        # (``handler_ops.keeps_the_dsls_doubles``).
        self.holds_a_root: dict[Node, bool] = {}
        self.root_expressions: frozenset[Node] | None = None
        self.signed_byte_packets: dict[Node, SignedBytePacket] = {}
        # The load_eviction_policies slot each load node took
        # (``memory_ops._cute_load_eviction_slot``): a load lowered again (a
        # matmul operand re-lowered under a block remap) keeps its slot.
        self.load_eviction_slots: dict[Node, int] = {}
        # Tensor name -> (cutlass type of its elements, policy): the cache
        # policy the tensor's plain element loads take at the end of the
        # pipeline under ``cute_scalar_load_hints`` or
        # ``cute_narrow_load_hints``
        # (``scalar_policy_loads.hint_element_loads``).  The first load slot
        # of the tensor, in config order, that names such a policy sets it
        # (``cache_policy_loads.element_load_hint``).  None for a tensor that
        # takes no hint: one of its 2-byte element loads spells out a policy
        # of its own (``spelled_hint_excludes_element_hints``).
        self.element_load_hints: dict[str, tuple[str, str] | None] = {}
        self.element_load_hint_slots: dict[str, int] = {}
        # Tensor name -> the cache policy every load of a bf16, fp16 or int16
        # tensor names, or None once two of its loads name different ones
        # (``cache_policy_loads.record_element_packet_policy``), under any
        # config: the packets that load such a tensor's elements in place of
        # its element loads after lowering take it, as those element loads
        # have no placeholder to carry it.
        self.element_packet_policies: dict[str, CachePolicy | None] = {}
        # Merging / splitting reshapes lowered so far: True when each thread
        # holds the element at its own coordinates (proven by
        # ``cute_reshape._chain_keeps_thread_elements``), False when the
        # elements sit on other threads; only a store path that re-reads them
        # where they sit may store such a value, the generic store refuses
        # (``cute_reshape.is_cute_thread_moving_reshape_value``).
        self.reshape_elements_in_place: dict[Node, bool] = {}
        self.published_scalar_requests: list[PublishedScalarRequest] = []
        self.register_producer_requests: list[RegisterProducerRequest] = []
        self.shared_arena_requests: list[SharedArenaRequest] = []
        # The storages whose atomics ``cute_privatize_atomics`` redirects
        # (``atomic_privatization.privatized_storages``), once computed.
        self.privatized_storages: frozenset[int] | None = None

    # -- tcgen05 registries -----------------------------------------------------

    def register_tcgen05_fragment_epilogue_plan(
        self, plan: Tcgen05FragmentEpiloguePlan
    ) -> None:
        """Atomically commit one fully validated live-FX fragment plan."""
        if self.tcgen05.fragment_epilogue_plan is not None:
            raise exc.BackendUnsupported(
                "cute", "tcgen05 fragment epilogue plan must be unique"
            )
        self.tcgen05.fragment_epilogue_plan = plan

    def reject_tcgen05_fragment_epilogue_plan(
        self,
        anchor: Node,
        *,
        bm: int,
        bn: int,
        bk: int,
        decline: Tcgen05EpilogueDecline | None = None,
    ) -> None:
        """Memoize a failed thread-locality proof for this config, and the
        first reason one was refused."""
        self.tcgen05.rejected_fragment_epilogue_plans.add((anchor, bm, bn, bk))
        if self.tcgen05.fragment_epilogue_decline is None:
            self.tcgen05.fragment_epilogue_decline = decline

    def tcgen05_fragment_epilogue_decline(self) -> Tcgen05EpilogueDecline | None:
        """Why this config's thread-local epilogue plan was refused, if known."""
        return self.tcgen05.fragment_epilogue_decline

    def tcgen05_fragment_epilogue_plan_was_rejected(
        self, anchor: Node, *, bm: int, bn: int, bk: int
    ) -> bool:
        return (anchor, bm, bn, bk) in self.tcgen05.rejected_fragment_epilogue_plans

    @property
    def has_tcgen05_fragment_epilogue_plan(self) -> bool:
        return self.tcgen05.fragment_epilogue_plan is not None

    def tcgen05_fragment_epilogue_plan_for_anchor(
        self, anchor: Node
    ) -> Tcgen05FragmentEpiloguePlan | None:
        plan = self.tcgen05.fragment_epilogue_plan
        return plan if plan is not None and plan.anchor is anchor else None

    def tcgen05_fragment_epilogue_plan_for_store(
        self, store: Node | None
    ) -> Tcgen05FragmentEpiloguePlan | None:
        plan = self.tcgen05.fragment_epilogue_plan
        if plan is None or not (
            plan.store_node is store
            or any(peer.store_node is store for peer in plan.worklist_peers)
        ):
            return None
        return plan

    def is_deferred_tcgen05_fragment_epilogue_node(self, node: Node) -> bool:
        plan = self.tcgen05.fragment_epilogue_plan
        return plan is not None and node in plan.owned_nodes

    def tcgen05_staged_epilogue(
        self, graphs: Sequence[GraphInfo], node: Node
    ) -> Tcgen05StagedEpilogue | None:
        """The unified staged/sub-group epilogue plan of a registered tcgen05
        matmul whose store or owned node ``node`` is."""
        from .tcgen05.epilogue_dag import analyze_tcgen05_staged_epilogue

        tcgen05 = self.tcgen05
        for anchor in tcgen05.matmul_fx_nodes - tcgen05.staged_epilogues.keys():
            plan = analyze_tcgen05_staged_epilogue(graphs, anchor)
            tcgen05.staged_epilogues[anchor] = plan
            if plan is not None:
                for owned in (*plan.all_store_nodes, *plan.owned_nodes):
                    tcgen05.staged_epilogue_of[owned] = plan
        return tcgen05.staged_epilogue_of.get(node)

    def tcgen05_row_reduction_sink(
        self, graphs: Sequence[GraphInfo], node: Node
    ) -> Tcgen05RowReductionSink | None:
        """The row-reduction sink of a registered tcgen05 matmul whose store
        or owned node ``node`` is. A matmul registers before its epilogue
        lowers, so the sinks of each are analyzed once, when first asked."""
        from .cute_mma import _trace_mma_tile_stores
        from .tcgen05.row_reduction import tcgen05_row_reduction_rides
        from .tcgen05.row_reduction import tcgen05_row_reduction_sinks

        tcgen05 = self.tcgen05
        for anchor in tcgen05.matmul_fx_nodes - tcgen05.row_reduction_sinks.keys():
            sinks = tcgen05_row_reduction_sinks(graphs, anchor)
            tcgen05.row_reduction_sinks[anchor] = sinks
            for sink in sinks:
                for owned in (sink.store, *sink.owned):
                    tcgen05.row_reduction_sink_of[owned] = sink
            if sinks:
                rides = tcgen05_row_reduction_rides(
                    sinks, tuple(_trace_mma_tile_stores(anchor, list(graphs)) or ())
                )
                tcgen05.row_reduction_rides.update(rides)
                for sink in sinks:
                    if (ride := rides.get(sink.store)) is not None:
                        tcgen05.row_reduction_riders.setdefault(ride.store, []).append(
                            sink
                        )
        return tcgen05.row_reduction_sink_of.get(node)

    def tcgen05_row_reduction_riders(
        self, graphs: Sequence[GraphInfo], store: Node
    ) -> tuple[Tcgen05RowReductionSink, ...]:
        """The sinks that ride the tile store ``store``'s subtile walk."""
        self.tcgen05_row_reduction_sink(graphs, store)
        return tuple(self.tcgen05.row_reduction_riders.get(store, ()))

    def tcgen05_row_scatter_sink(
        self, graphs: Sequence[GraphInfo], node: Node
    ) -> Tcgen05RowScatterSink | None:
        """The row-scatter sink of a registered tcgen05 matmul whose store or
        owned node ``node`` is (``tcgen05.row_scatter``)."""
        from .tcgen05.row_scatter import tcgen05_row_scatter_sinks

        tcgen05 = self.tcgen05
        for anchor in tcgen05.matmul_fx_nodes - tcgen05.row_scatter_sinks.keys():
            sinks = tcgen05_row_scatter_sinks(graphs, anchor)
            tcgen05.row_scatter_sinks[anchor] = sinks
            for sink in sinks:
                for owned in (sink.store, *sink.owned):
                    tcgen05.row_scatter_sink_of[owned] = sink
        return tcgen05.row_scatter_sink_of.get(node)

    def veto_collective_lane_loop_suppression(self) -> None:
        self.lanes.collective_lane_loop_suppression_vetoed = True

    def collective_lane_loop_suppression_is_vetoed(self) -> bool:
        return self.lanes.collective_lane_loop_suppression_vetoed

    def register_tcgen05_store_value(
        self, name: str, value: CuteTcgen05StoreValue
    ) -> None:
        self.tcgen05.store_values[name] = value

    def register_tcgen05_grouped_tail_proof(
        self, proof: Tcgen05GroupedTailEpilogueMatch
    ) -> None:
        if proof.store_node in self.tcgen05.grouped_tail_proofs:
            raise exc.BackendUnsupported(
                "cute",
                "tcgen05 grouped tail proof must be unique per store node",
            )
        self.tcgen05.grouped_tail_proofs[proof.store_node] = proof

    def grouped_tail_proof_for_store(
        self, store_node: Node
    ) -> Tcgen05GroupedTailEpilogueMatch | None:
        return self.tcgen05.grouped_tail_proofs.get(store_node)

    def get_tcgen05_store_value(
        self,
        candidate_names: Sequence[str],
    ) -> CuteTcgen05StoreValue | None:
        store_values = self.tcgen05.store_values
        for candidate_name in candidate_names:
            if (value := store_values.get(candidate_name)) is not None:
                return value
        return None

    def claim_tcgen05_store_site(
        self, value: CuteTcgen05StoreValue, store_node: Node | None
    ) -> tuple[bool, bool]:
        """Return (is_secondary, is_final) from the complete same-graph fanout.

        Unknown fanout supports only one store. Multiple output stores must
        have a proved complete set in one FX graph so they share an execution
        scope. Releasing before its final store would let an independent MMA
        role reuse TMEM while a later epilogue still reads the old tile.
        """
        emitted = self.tcgen05.emitted_store_nodes.setdefault(
            tcgen05_store_site_key(value), set()
        )
        expected = value.output_stores
        if expected is None:
            if emitted:
                raise exc.BackendUnsupported(
                    "cute", "tcgen05 fanout requires a complete output store set"
                )
            emitted.add(store_node)
            return False, True
        if (
            not expected
            or len({store.graph for store in expected}) != 1
            or store_node not in expected
            or store_node in emitted
        ):
            raise exc.BackendUnsupported(
                "cute", "tcgen05 fanout requires distinct stores in one FX graph"
            )
        is_secondary = bool(emitted)
        emitted.add(store_node)
        return is_secondary, len(emitted) == len(expected)

    @staticmethod
    def owns_tcgen05_teardown(
        value: CuteTcgen05StoreValue, *, is_secondary: bool, is_final: bool
    ) -> bool:
        """Whether a store ends the matmul's pipelines and frees its TMEM.

        The last one does, in whatever block they are: the others load the
        accumulator before that. It does so where it stores, ahead of the next
        matmul of the CTA. If a CTA held the TMEM of the first one meanwhile, two
        CTAs on an SM could each wait for what the other one holds.

        A role-local epilogue does it all behind the tile loop. There it is the
        first one, so that the free does not wait for what the others stored
        through TMA."""
        return not is_secondary if value.use_role_local_epi else is_final

    def stage_tcgen05_demoted_rows(
        self, value: CuteTcgen05StoreValue, row_stage_bytes: int
    ) -> int:
        """Add the row stages that one store of the accumulator ``value``
        allocates to those of its earlier stores and return the total
        (keyed as ``claim_tcgen05_store_site`` keys the accumulator's store
        sites, which admits each store once)."""
        staged = self.tcgen05.demoted_row_stage_bytes
        key = tcgen05_store_site_key(value)
        staged[key] = staged.get(key, 0) + row_stage_bytes
        return staged[key]

    def register_tcgen05_matmul_plan(
        self, plan: CuteTcgen05MatmulPlan, *, graph: torch.fx.Graph
    ) -> None:
        """Record the kernel-wide plan of a tcgen05 product of the K loop
        ``graph``: every product of the kernel shares one plan."""
        tcgen05 = self.tcgen05
        if tcgen05.matmul_plan is not None:
            if tcgen05.matmul_plan != plan:
                raise exc.BackendUnsupported(
                    "cute", "mixed tcgen05 matmul collective plans in one kernel"
                )
            if plan.uses_role_local_persistent_body and graph is not (
                tcgen05.matmul_plan_graph
            ):
                # The warp roles walk the tiles once, the MMA warp issuing
                # one K loop's products and the epilogue role storing them;
                # a second loop's products would need a second walk.
                raise exc.BackendUnsupported(
                    "cute",
                    "a role-local persistent tcgen05 kernel runs the products "
                    "of one K loop; this kernel has them in two",
                )
            return
        tcgen05.matmul_plan = plan
        tcgen05.matmul_plan_graph = graph

    def register_paired_fanout_store(
        self, store: FanoutStore, post_loop_stmts: Sequence[ast.AST]
    ) -> bool:
        """Collect all N fanout stores in graph order and splice once complete.

        Returns ``False`` for store 0 (whose marked body receives the fused
        loop) and ``True`` for every subsequent store (whose standalone body
        and post-loop teardown are folded into store 0).
        """
        from .epilogue_fanout import combine_stores

        tcgen05 = self.tcgen05
        first = store.plan.stores[0]
        if store.site is first:
            if first in tcgen05.pending_paired_stores:
                raise exc.BackendUnsupported("cute", "duplicate paired fanout store")
            tcgen05.pending_paired_stores[first] = [store]
            return False
        pending = tcgen05.pending_paired_stores.get(first)
        if pending is None:
            raise exc.BackendUnsupported("cute", "unordered paired fanout stores")
        expected_index = len(pending)
        if (
            expected_index >= len(store.plan.stores)
            or store.site is not store.plan.stores[expected_index]
        ):
            raise exc.BackendUnsupported("cute", "unordered paired fanout stores")
        pending.append(store)
        tcgen05.per_tile_stmt_ids.remove(id(store.main))
        tcgen05.epi_role_stmt_ids.remove(id(store.main))
        tcgen05.post_loop_stmt_ids.difference_update(
            id(stmt) for stmt in post_loop_stmts
        )
        if len(pending) == len(store.plan.stores):
            combine_stores(*tcgen05.pending_paired_stores.pop(first))
            tcgen05.fanout_shared_rings.pop(first, None)
        return True

    def register_tcgen05_sched_pipeline_plan(
        self, plan: _Tcgen05SchedPipelinePlan
    ) -> None:
        self.tcgen05.sched_pipeline_plan = plan

    def register_tcgen05_aux_pipeline_plan(self, plan: _Tcgen05AuxPipelinePlan) -> None:
        self.tcgen05.aux_pipeline_plan = plan

    def register_tcgen05_per_tile_stmts(self, stmts: Sequence[ast.AST]) -> None:
        """Keep per-tile setup inside the persistent work-tile loop.

        The splitter hoists everything else to once-per-CTA setup, so
        statements that read per-tile coordinates or advance per-tile pipeline
        state must be marked here.
        """
        self.tcgen05.per_tile_stmt_ids.update(id(stmt) for stmt in stmts)

    def is_tcgen05_per_tile(self, stmt: ast.stmt) -> bool:
        return id(stmt) in self.tcgen05.per_tile_stmt_ids

    @property
    def has_tcgen05_per_tile_marks(self) -> bool:
        return bool(self.tcgen05.per_tile_stmt_ids)

    def register_tcgen05_post_loop_stmts(self, stmts: Sequence[ast.AST]) -> None:
        """Move one-shot drains and teardown after the persistent tile loop."""
        self.tcgen05.post_loop_stmt_ids.update(id(stmt) for stmt in stmts)

    def is_tcgen05_post_loop(self, stmt: ast.stmt) -> bool:
        return id(stmt) in self.tcgen05.post_loop_stmt_ids

    @property
    def has_tcgen05_post_loop_marks(self) -> bool:
        return bool(self.tcgen05.post_loop_stmt_ids)

    def register_tcgen05_tma_load_role_stmts(self, stmts: list[ast.AST]) -> None:
        """Mark work owned by the TMA-load warp role.

        Top-level role statements must also be per-tile-marked so they survive
        invariant hoisting. Nested role statements are found by the role
        partitioner's one-level loop recursion.
        """
        self.tcgen05.tma_load_role_stmt_ids.update(id(stmt) for stmt in stmts)

    @property
    def tcgen05_tma_load_role_stmt_ids(self) -> frozenset[int]:
        return frozenset(self.tcgen05.tma_load_role_stmt_ids)

    def register_tcgen05_mma_exec_role_stmts(self, stmts: list[ast.AST]) -> None:
        """Mark AB consumer / UMMA / acc producer work for the MMA-exec warp."""
        self.tcgen05.mma_exec_role_stmt_ids.update(id(stmt) for stmt in stmts)

    @property
    def tcgen05_mma_exec_role_stmt_ids(self) -> frozenset[int]:
        return frozenset(self.tcgen05.mma_exec_role_stmt_ids)

    def register_tcgen05_grouped_a_producer_role_stmts(
        self, stmts: Sequence[ast.AST]
    ) -> None:
        """Mark gathered/transformed operand-A producer work for warps 8+."""
        self.tcgen05.grouped_a_producer_role_stmt_ids.update(id(stmt) for stmt in stmts)

    def register_tcgen05_grouped_a_producer_role_tail_stmts(
        self, stmts: Sequence[ast.stmt]
    ) -> None:
        """Register once-after-loop tail statements for grouped A-producer warps."""
        self.tcgen05.grouped_a_producer_role_tail_stmts.extend(stmts)

    def consume_tcgen05_grouped_a_producer_role_tail_stmts(
        self,
    ) -> tuple[ast.stmt, ...]:
        """Take and clear once-after-loop tail statements for grouped A-producer warps."""
        stmts = tuple(self.tcgen05.grouped_a_producer_role_tail_stmts)
        self.tcgen05.grouped_a_producer_role_tail_stmts.clear()
        return stmts

    def register_tcgen05_grouped_a_coop_fwd_role_stmts(
        self, stmts: Sequence[ast.AST]
    ) -> None:
        """Mark cooperative N-cluster A-forwarder work for warp 7."""
        self.tcgen05.grouped_a_coop_fwd_role_stmt_ids.update(id(stmt) for stmt in stmts)

    @property
    def tcgen05_grouped_a_coop_fwd_role_stmt_ids(self) -> frozenset[int]:
        return frozenset(self.tcgen05.grouped_a_coop_fwd_role_stmt_ids)

    @property
    def tcgen05_grouped_a_producer_role_stmt_ids(self) -> frozenset[int]:
        return frozenset(self.tcgen05.grouped_a_producer_role_stmt_ids)

    def register_tcgen05_prologue_xform_role_stmts(
        self, stmts: Sequence[ast.AST]
    ) -> None:
        """Mark unified operand-A / operand-B prologue transform-warp work."""
        self.tcgen05.prologue_xform_role_stmt_ids.update(id(stmt) for stmt in stmts)

    @property
    def tcgen05_prologue_xform_role_stmt_ids(self) -> frozenset[int]:
        return frozenset(self.tcgen05.prologue_xform_role_stmt_ids)

    def register_tcgen05_prologue_coop_fwd_role_stmts(
        self, stmts: Sequence[ast.AST]
    ) -> None:
        """Mark cooperative N-cluster DSMEM A-forwarding warp work."""
        self.tcgen05.prologue_coop_fwd_role_stmt_ids.update(id(stmt) for stmt in stmts)

    @property
    def tcgen05_prologue_coop_fwd_role_stmt_ids(self) -> frozenset[int]:
        return frozenset(self.tcgen05.prologue_coop_fwd_role_stmt_ids)

    def register_tcgen05_epi_role_stmts(self, stmts: Sequence[ast.AST]) -> None:
        """Mark acc consumer and TMEM-to-GMEM store work for epilogue warps."""
        self.tcgen05.epi_role_stmt_ids.update(id(stmt) for stmt in stmts)

    def register_tcgen05_epi_role_prelude_stmts(self, stmts: Sequence[ast.AST]) -> None:
        """Mark one-shot epilogue setup that must stay inside the epi role."""
        self.tcgen05.epi_role_prelude_stmt_ids.update(id(stmt) for stmt in stmts)

    def register_tcgen05_epi_role_full_edge_stmts(
        self, *, full_tile_stmts: list[ast.AST], edge_tile_stmts: list[ast.AST]
    ) -> None:
        """Mark scheduler-split epilogue work for full vs fringe tiles."""
        self.register_tcgen05_epi_role_stmts([*full_tile_stmts, *edge_tile_stmts])
        self.tcgen05.epi_role_full_tile_stmt_ids.update(
            id(stmt) for stmt in full_tile_stmts
        )
        self.tcgen05.epi_role_edge_tile_stmt_ids.update(
            id(stmt) for stmt in edge_tile_stmts
        )

    def register_tcgen05_epi_role_tile_counter(
        self, name: str, *, increment_per_tile: bool = True
    ) -> None:
        """Publish the role-local epilogue tile counter used by TMA stores."""
        tcgen05 = self.tcgen05
        if tcgen05.epi_role_tile_counter_var is None:
            tcgen05.epi_role_tile_counter_var = name
            tcgen05.epi_role_tile_counter_increment_per_tile = increment_per_tile
            return
        assert tcgen05.epi_role_tile_counter_var == name
        assert tcgen05.epi_role_tile_counter_increment_per_tile == increment_per_tile

    def is_tcgen05_epi_role(self, stmt: ast.stmt) -> bool:
        return id(stmt) in self.tcgen05.epi_role_stmt_ids

    def is_tcgen05_epi_role_prelude(self, stmt: ast.stmt) -> bool:
        return id(stmt) in self.tcgen05.epi_role_prelude_stmt_ids

    def register_tcgen05_tma_role_prelude_stmts(self, stmts: Sequence[ast.AST]) -> None:
        """Mark one-shot TMA-load role setup that must stay inside the role,
        ahead of its persistent loop and its cluster join."""
        self.tcgen05.tma_role_prelude_stmt_ids.update(id(stmt) for stmt in stmts)

    def is_tcgen05_tma_role_prelude(self, stmt: ast.stmt) -> bool:
        return id(stmt) in self.tcgen05.tma_role_prelude_stmt_ids

    def is_tcgen05_epi_role_full_tile(self, stmt: ast.stmt) -> bool:
        return id(stmt) in self.tcgen05.epi_role_full_tile_stmt_ids

    def is_tcgen05_epi_role_edge_tile(self, stmt: ast.stmt) -> bool:
        return id(stmt) in self.tcgen05.epi_role_edge_tile_stmt_ids

    @property
    def has_tcgen05_epi_role_full_edge_split(self) -> bool:
        return bool(
            self.tcgen05.epi_role_full_tile_stmt_ids
            or self.tcgen05.epi_role_edge_tile_stmt_ids
        )

    @property
    def tcgen05_epi_role_stmt_ids(self) -> frozenset[int]:
        return frozenset(self.tcgen05.epi_role_stmt_ids)

    def register_collective_handled_load(self, load_node: Node) -> None:
        """Register a collective operand load for later codegen decisions
        (``CuteLaneState.collective_handled_loads``)."""
        self.lanes.collective_handled_loads.add(load_node)

    def is_collective_handled_load(self, load_node: Node) -> bool:
        return load_node in self.lanes.collective_handled_loads

    @property
    def collective_handled_loads(self) -> frozenset[Node]:
        return frozenset(self.lanes.collective_handled_loads)

    def share_tcgen05_store_loop(
        self, value: CuteTcgen05StoreValue, bodies: list[ast.AST]
    ) -> list[ast.AST]:
        """Hold back the epilogues of ``value.one_store_loop``. The last one gets a
        loop that stores all outputs. A sum of the accumulator, as in
        ``hl.atomic_add(total, [tile_m], acc.sum(-1))``, can still come behind it."""
        from .overwritten_inputs import merge_store_loops

        pending = self.tcgen05.pending_store_loops
        key = tcgen05_store_site_key(value)
        last = self.tcgen05.emitted_store_nodes[key].issuperset(value.one_store_loop)
        shared = pending.setdefault(key, bodies)
        if shared is bodies:
            return []
        if len(shared) != len(bodies):
            raise exc.BackendUnsupported(
                "cute",
                "one epilogue loop for a store with an edge body and one without",
            )
        for first, later in zip(shared, bodies, strict=True):
            merge_store_loops(
                [cast("ast.stmt", first)], [cast("ast.stmt", later)], last=last
            )
        return pending.pop(key) if last else []

    def finalize_tcgen05_paired_fanout_stores(self) -> None:
        if self.tcgen05.pending_paired_stores:
            raise exc.BackendUnsupported("cute", "incomplete paired fanout stores")
        if self.tcgen05.pending_store_loops:
            raise exc.BackendUnsupported(
                "cute", "an epilogue loop without its last store"
            )

    def request_root_lane_loop_suppression(self) -> None:
        self.lanes.suppress_root_lane_loops = True

    def consume_root_lane_loop_suppression(self) -> bool:
        """Return and clear the one-shot root lane-loop suppression request."""
        suppress = self.lanes.suppress_root_lane_loops
        self.lanes.suppress_root_lane_loops = False
        return suppress
