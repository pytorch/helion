"""Select native block scaling only after proving the complete device region."""

from __future__ import annotations

import ast
from dataclasses import dataclass
import math
import operator
from typing import TYPE_CHECKING
from typing import Protocol
from typing import cast

import sympy
import torch

from ... import exc
from ...language import _tracing_ops
from ...language import memory_ops
from ...language import tile_ops
from ...language.matmul_ops import dot
from ...language.quantized_ops import float4_e2m1fn_x2_to_float32
from ..ast_extension import ExtendedAST
from ..ast_extension import statement_from_string
from ..compile_environment import CompileEnvironment
from ..device_function import DeviceFunction
from ..device_ir import ForLoopGraphInfo
from ..host_function import HostFunction
from ..type_info import SequenceType
from ..variable_origin import NameOrigin
from .block_scaled_config import ACCUMULATOR_LOAD_REGISTERS
from .block_scaled_config import ACCUMULATOR_STAGES
from .block_scaled_config import BALANCED_MAX_BATCHES
from .block_scaled_config import BALANCED_WORKERS
from .block_scaled_config import BATCH_SHARED_SCHEDULES
from .block_scaled_config import DIRECT_FOLD_PREPARES
from .block_scaled_config import EPILOGUE_TEAMS
from .block_scaled_config import EPILOGUE_TEAMS_KEY
from .block_scaled_config import GATED_LANE_PAIRS_KEY
from .block_scaled_config import IDLE_EXIT_KEY
from .block_scaled_config import K_PREFIX_K_LIMIT
from .block_scaled_config import L2_GROUP_M_CHOICES
from .block_scaled_config import L2_GROUP_M_KEY
from .block_scaled_config import MIXED_ROWS_KEY
from .block_scaled_config import NVFP4_MAX_STAGES
from .block_scaled_config import POOLED_MAX_BATCHES
from .block_scaled_config import POOLED_SCHEDULE
from .block_scaled_config import RETAIN_RHS_KEY
from .block_scaled_config import RHS_STREAM
from .block_scaled_config import ROUTE_WARP_KEY
from .block_scaled_config import ROW_SCALE_PER_TILE
from .block_scaled_config import ROW_SCALE_REUSE_KEY
from .block_scaled_config import ROWS_FIRST_KEY
from .block_scaled_config import TMA_OUTPUT_KEY
from .block_scaled_config import WIDE_TILE_N
from .block_scaled_config import block_scaled_workspace_shape
from .block_scaled_config import default_scaled_mma
from .block_scaled_config import direct_scale_threads
from .block_scaled_config import direct_stage_bytes
from .block_scaled_config import dual_b_second_accumulator_fits
from .block_scaled_config import epilogue_register_cap
from .block_scaled_config import mxfp8_second_accumulator_fits
from .block_scaled_config import nvfp4_pipeline_fits
from .block_scaled_config import nvfp4_second_accumulator_fits
from .block_scaled_config import paired_direct_tiles
from .block_scaled_config import pooled_batches_fit
from .block_scaled_config import shared_batch_workers
from .block_scaled_config import tile_walk_fits
from .block_scaled_config import tma_output_stage_count
from .block_scaled_config import tma_output_supported
from .block_scaled_dot import GROUP_AXIS
from .block_scaled_dot import GROUP_ELEMENTS
from .block_scaled_dot import ScaledDot
from .block_scaled_dot import group_coordinate
from .block_scaled_dot import match_scaled_dots
from .block_scaled_epilogue import EpilogueProgramPlan
from .block_scaled_epilogue import match_pointwise_block_scaled_epilogue
from .block_scaled_fused_layout import contiguous_scale_prefix
from .block_scaled_fused_layout import has_blocked_scales
from .block_scaled_gated_columns import match_gated_columns
from .block_scaled_k_prefix import KPrefix
from .block_scaled_k_prefix import match_k_prefix
from .block_scaled_match import is_zero_float32_carry
from .block_scaled_provenance import BLOCK_SCALED_PROVENANCE
from .block_scaled_provenance import BlockScaledProvenance
from .block_scaled_provenance import IntegerRecipe
from .block_scaled_provenance import PackedOperand
from .block_scaled_provenance import _plain_load
from .block_scaled_provenance import operand_fingerprint
from .block_scaled_provenance import packed_store_axis
from .block_scaled_provenance import packed_subscript_coordinate
from .block_scaled_provenance import same_packed_operand
from .block_scaled_row_base import RowBase
from .block_scaled_row_base import match_row_base
from .block_scaled_row_placement import RowPlacement
from .block_scaled_row_placement import match_row_placement
from .block_scaled_row_prefix import RowPrefix
from .block_scaled_row_prefix import bound_load
from .block_scaled_row_prefix import match_row_prefix
from .block_scaled_window_program import WINDOW_AXIS
from .block_scaled_window_program import match_window_program
from .cute_mma import write_beside_collective_matmul
from .fold_noop_stores import _is_read_only
from .promote_output_axis import _fresh_tensors
from .state import cute_codegen_state

if TYPE_CHECKING:
    from collections.abc import Callable
    from collections.abc import Sequence

    from torch.fx import Node

    from ..device_ir import DeviceIR
    from ..device_ir import GraphInfo
    from ..generate_ast import GenerateAST
    from ..type_info import TypeInfo


@dataclass(frozen=True)
class IntegerCode:
    expression: str
    low: int
    high: int


@dataclass(frozen=True)
class PreparedOperand:
    source: PackedOperand
    byte_addresses: tuple[str, ...]
    scale_address: str
    tensor_span: int
    scale_span: int
    row_fast: bool
    # Byte address of the group's first byte when its eight bytes are one
    # aligned contiguous qword (K-contiguous packed storage), else None.
    qword_address: str | None = None


@dataclass(frozen=True)
class BlockScaledMmaPlan:
    root_graph_id: int
    lhs: PreparedOperand
    rhs: PreparedOperand
    output: torch.Tensor
    alpha: float | torch.SymFloat
    round_dtypes: tuple[torch.dtype, ...]
    m: int
    n: int
    k: int
    bn: int
    bk: int
    stages: int
    cluster_m: int
    persistent: bool
    num_sm: int
    format: str = "nvfp4"
    rhs_transposed: bool = False
    fused_scales: bool = False
    logical_m_per_cta: int = 128
    swap_ab: bool = False
    compact_m: bool = False
    sf_tma: bool = False
    sf_inplace: bool = False
    accumulator_stages: int = 1
    prefetch_output_registers: bool = False
    tma_output: bool = False
    prepare: str = "tiled"
    pdl: bool = False
    prepare_rows: int = 32
    # Columns per epilogue chunk of the NVFP4 consumer (32 or 64).
    epilogue_n: int = 64
    # ``cute_scaled_prepare="fused"``: per-side (mode, stride) of the fused
    # consumer (``block_scaled_fused.fused_geometry``), else None.
    fused: dict[str, tuple[str, int]] | None = None
    row_prefix: RowPrefix | None = None
    batch_size: int | None = None
    placement: RowPlacement | None = None
    scale_fold_threads: int = 256
    gated_columns: int = 0
    # A table supplies the gate factor; its clamp uses only the up-panel limit.
    gated_clamp: tuple[float, float] | None = None
    gated_clamp_propagates_nan: bool = False
    gate_table: torch.Tensor | None = None
    warp_route: bool = False
    reuse_row_scale: bool = False
    row_scale_per_tile: bool = False
    gated_lane_pairs: bool = False
    retain_rhs: bool | int = False
    stream_rhs: bool = False
    idle_exit: bool = False
    epilogue_teams: int = 1
    # Batched MXFP8: the right operand's planes are ``[K, N]``, read along
    # their leading axis (``block_scaled_dot.ScaledDot.rhs_k_leading``).
    rhs_k_leading: bool = False
    # Batched MXFP8: each batch contracts the K blocks in front of a device
    # bound (``block_scaled_k_prefix``).
    k_prefix: KPrefix | None = None
    # Batched MXFP8: ``num_sm`` workers in one row, divided between the
    # batches by their device-bounded work (``balanced_worker_shares``).
    balanced_workers: bool = False
    # Batched MXFP8: the live rows of every batch, one batch behind the
    # other, from a device offset of a flat destination
    # (``block_scaled_row_base``).
    row_base: RowBase | None = None
    # ``cute_scaled_persistent="pooled"``: ``num_sm`` workers for the live
    # tiles of the whole batch (one grid row), not for each product.
    pooled: bool = False
    # Batched MXFP8: a worker's tile index counts a column tile's live row
    # tiles first (``cute_scaled_rows_first``).
    rows_first: bool = False
    # 2-D L2 swizzle group height along M (``cute_scaled_l2_group_m``).
    l2_group_m: int = 1
    # ``cute_scaled_mixed_rows``: the pool takes a product's row tiles
    # alternately from the two halves of its live rows.
    mixed_rows: bool = False
    # ``WindowProgram.literals`` of a gate quantized again in windows, and
    # the (batches, atoms) plane that takes one code per row and window.
    window_program: tuple[object, ...] | None = None
    window_codes: torch.Tensor | None = None
    window_tables: tuple[torch.Tensor, ...] = ()

    # Ordered FP32 loads: one value per logical output row and one per tensor.
    output_scales: tuple[torch.Tensor, ...] = ()
    # Dual-B second RHS operand sharing ``lhs`` (2-D direct consumer).
    rhs1: PreparedOperand | None = None
    # Serialized ``PointwiseBlockScaledEpilogue.to_plan_tuple()`` when a
    # general ``PointwiseLowering`` epilogue drives the store.
    epilogue_program: EpilogueProgramPlan | None = None
    # Whether the packed epilogue may fuse ``a * b + c`` into ``fma_packed_f32x2``
    # (mirrors ``Settings.fp_contraction``).
    epilogue_allow_fma: bool = True

    @property
    def register_cap(self) -> int | None:
        """``epilogue_register_cap`` of the plan's scale team and epilogue
        teams: None where the plan adds no thread."""
        return epilogue_register_cap(self.scale_team_threads, self.epilogue_teams)

    @property
    def scale_team_threads(self) -> int:
        """Threads of the transform team: direct unfolded consumers (batched
        MXFP8, MXFP4, or unsigned-scale NVFP4 with scale_fold_threads=0)
        read their scale atoms as they are and have none."""
        if (
            (self.format == "mxfp8" and self.batch_size is not None)
            or self.format == "mxfp4"
            or (self.fused is not None and self.scale_fold_threads == 0)
        ):
            return 0
        return self.scale_fold_threads

    def to_wrapper_dict(
        self,
        *,
        names: tuple[str, ...],
        workspace_name: str,
        alpha: str,
        keyed_hint: Callable[[int | torch.SymInt], int | None],
    ) -> dict[str, object]:
        """The ``block_scaled_mma`` wrapper plan the launcher re-proves and binds.

        ``names`` are the lhs / rhs / lhs scale / rhs scale / output tensor
        argument names, then, where the plan has them, the row and the
        per-product multiplier (5, 6) and a row placement's route table,
        inverse owner table and second destination (7 to 9). Read-only gate
        tables follow all other tensor arguments. ``alpha`` is the
        scale's literal expression (an identifier binds ``scale_name``, a
        float literal ``scale_value``).
        The key set and insertion order are part of the rendered module (the
        plan is written into ``_helion_cute_wrapper_plans`` and hashed into
        the compile cache key). MXFP8 fields, TMA output fields, batch
        geometry/layouts and fused-scale strides appear only when they apply.
        The plan contains exactly one of ``scale_name`` and ``scale_value``.
        """
        wrapper_plan: dict[str, object] = {
            "kind": "block_scaled_mma",
            "lhs_name": names[0],
            "rhs_name": names[1],
            "lhs_scale_name": names[2],
            "rhs_scale_name": names[3],
            "out_name": names[4],
            "workspace_name": workspace_name,
            "m": self.m,
            "n": self.n,
            "k": self.k,
            "bn": self.bn,
            "bk": self.bk,
            "stages": self.stages,
            "cluster_m": self.cluster_m,
            "persistent": self.persistent,
            "num_sm": self.num_sm,
            "workspace_bytes": self.workspace_bytes,
            "round_dtypes": tuple(map(str, self.round_dtypes)),
            "lhs_byte_addresses": self.lhs.byte_addresses,
            "rhs_byte_addresses": self.rhs.byte_addresses,
            "lhs_scale_address": self.lhs.scale_address,
            "rhs_scale_address": self.rhs.scale_address,
            "lhs_span": self.lhs.tensor_span,
            "rhs_span": self.rhs.tensor_span,
            "lhs_scale_span": self.lhs.scale_span,
            "rhs_scale_span": self.rhs.scale_span,
            "lhs_row_fast": self.lhs.row_fast,
            "rhs_row_fast": self.rhs.row_fast,
            "lhs_qword_address": self.lhs.qword_address,
            "rhs_qword_address": self.rhs.qword_address,
            "prepare": self.prepare,
            "pdl": self.pdl,
            "prepare_rows": self.prepare_rows,
            "epilogue_n": self.epilogue_n,
            "fused": self.fused,
        }
        # Direct unfolded/fused consumers share one device form across NVFP4, MXFP4, and MXFP8.
        batched_mxfp8 = self.format == "mxfp8" and self.batch_size is not None
        direct_2d_unfolded = (
            self.batch_size is None
            and self.fused is not None
            and (self.format in ("mxfp4", "mxfp8") or self.scale_fold_threads == 0)
        )
        if (
            self.format in ("nvfp4", "mxfp4") or batched_mxfp8 or direct_2d_unfolded
        ) and self.accumulator_stages != 1:
            wrapper_plan["accumulator_stages"] = self.accumulator_stages
        if (
            self.batch_size is None
            and self.tma_output
            and (self.format in ("nvfp4", "mxfp4") or direct_2d_unfolded)
        ):
            wrapper_plan["tma_output"] = True
        if self.l2_group_m != 1:
            wrapper_plan["l2_group_m"] = self.l2_group_m
        if self.epilogue_program is not None:
            wrapper_plan["epilogue_program"] = self.epilogue_program
            if not self.epilogue_allow_fma:
                wrapper_plan["epilogue_allow_fma"] = False
        if self.rhs1 is not None:
            wrapper_plan["dual_b"] = True
            rhs1_pos = 5 + len(self.output_scales)
            wrapper_plan["rhs1_name"] = names[rhs1_pos]
            wrapper_plan["rhs1_scale_name"] = names[rhs1_pos + 1]
        if self.batch_size is not None:
            wrapper_plan["block_scaled_batch_size"] = self.batch_size
            assert self.row_prefix is not None
            wrapper_plan["batch_operand_layouts"] = {
                role: (
                    str(t.dtype),
                    tuple(map(keyed_hint, t.shape)),
                    tuple(map(keyed_hint, t.stride())),
                )
                for role, t in (
                    ("lhs", self.lhs.source.tensor),
                    ("rhs", self.rhs.source.tensor),
                    ("lhs_scale", self.lhs.source.scale),
                    ("rhs_scale", self.rhs.source.scale),
                    ("row_prefix", self.row_prefix.bounds),
                    *(
                        (("k_prefix", self.k_prefix.bounds),)
                        if self.k_prefix is not None
                        else ()
                    ),
                    *(
                        (("row_base", self.row_base.base),)
                        if self.row_base is not None
                        else ()
                    ),
                    *zip(
                        ("row_multiplier", "post_multiplier"),
                        self.output_scales,
                        strict=False,
                    ),
                    ("out", self.output),
                    *(
                        (("window_codes", self.window_codes),)
                        if self.window_codes is not None
                        else ()
                    ),
                    *(
                        (
                            ("route_index", self.placement.routes),
                            ("inverse_owner", self.placement.owners),
                            ("other_out", self.placement.other),
                        )
                        if self.placement
                        else ()
                    ),
                )
            }
        elif self.format in ("nvfp4", "mxfp4") or direct_2d_unfolded:
            # One 2-D block-scaled product: every tensor of the caller's that
            # the device code reads or stores, in the element types and layouts
            # it is compiled for.
            wrapper_plan["operand_layouts"] = {
                role: (
                    str(t.dtype),
                    tuple(map(keyed_hint, t.shape)),
                    tuple(map(keyed_hint, t.stride())),
                )
                for role, t in (
                    ("lhs", self.lhs.source.tensor),
                    ("rhs", self.rhs.source.tensor),
                    ("lhs_scale", self.lhs.source.scale),
                    ("rhs_scale", self.rhs.source.scale),
                    ("out", self.output),
                    *(
                        (
                            ("rhs1", self.rhs1.source.tensor),
                            ("rhs1_scale", self.rhs1.source.scale),
                        )
                        if self.rhs1 is not None
                        else ()
                    ),
                    *(
                        (("row_prefix", self.row_prefix.bounds),)
                        if self.row_prefix is not None
                        else ()
                    ),
                    *zip(
                        ("row_multiplier", "post_multiplier"),
                        self.output_scales,
                        strict=bool(self.output_scales),
                    ),
                )
            }
        if self.placement is not None:
            first = 5 + len(self.output_scales)
            wrapper_plan.update(
                row_placement_slots=self.placement.slots,
                route_index_name=names[first],
                inverse_owner_name=names[first + 1],
                other_out_name=names[first + 2],
            )
        if self.gated_columns:
            wrapper_plan["gated_columns"] = self.gated_columns
            if self.gated_clamp is not None:
                wrapper_plan["gated_clamp"] = self.gated_clamp
                if self.gated_clamp_propagates_nan:
                    wrapper_plan["gated_clamp_propagates_nan"] = True
            if self.gate_table is not None:
                wrapper_plan["gate_table_name"] = names[-1]
        if self.window_program is not None:
            assert self.gated_columns and self.window_codes is not None
            assert self.placement is None
            wrapper_plan["window_program"] = self.window_program
            wrapper_plan["window_codes_name"] = names[5 + len(self.output_scales)]
            if self.window_tables:
                wrapper_plan["window_table_names"] = list(
                    names[-len(self.window_tables) :]
                )
        if self.scale_fold_threads != 256:
            wrapper_plan["scale_fold_threads"] = self.scale_fold_threads
        if self.retain_rhs:
            wrapper_plan["retain_rhs"] = self.retain_rhs
        if self.stream_rhs:
            wrapper_plan["stream_rhs"] = True
        if self.idle_exit:
            assert self.batch_size is not None and self.row_prefix is not None
            wrapper_plan["idle_exit"] = True
        if self.pooled:
            assert self.batch_size is not None and self.row_prefix is not None
            wrapper_plan["pooled"] = True
        if self.rows_first:
            assert batched_mxfp8 and not self.pooled
            wrapper_plan["rows_first"] = True
        if self.mixed_rows:
            assert self.pooled
            wrapper_plan["mixed_rows"] = True
        if self.epilogue_teams != 1:
            assert self.batch_size is not None
            wrapper_plan["epilogue_teams"] = self.epilogue_teams
        if self.gated_lane_pairs:
            assert self.gated_columns and self.batch_size is not None
            wrapper_plan["gated_lane_pairs"] = True
        if self.warp_route:
            assert self.placement is not None and self.cluster_m in (1, 2)
            wrapper_plan["warp_route"] = True
        if self.reuse_row_scale:
            assert self.batch_size is not None and len(self.output_scales) == 2
            wrapper_plan["reuse_row_scale"] = True
        if self.row_scale_per_tile:
            assert self.reuse_row_scale or (self.warp_route and not self.output_scales)
            wrapper_plan["row_scale_per_tile"] = True
        if self.output_scales:
            wrapper_plan["row_multiplier_name"] = names[5]
            wrapper_plan["post_multiplier_name"] = names[6]
        if batched_mxfp8:
            wrapper_plan["format"] = self.format
            if self.rhs_k_leading:
                wrapper_plan["rhs_k_leading"] = True
            if self.k_prefix is not None:
                # A block longer than K is all of K: every position is in
                # block 0. The consumer rounds a batch's K extent up to
                # blocks in 32 bits, so its plan names no block above K
                # (K tiles divide K as they divide the block), and K is
                # below ``K_PREFIX_K_LIMIT``.
                wrapper_plan["k_prefix_block"] = min(self.k_prefix.block, self.k)
            if self.balanced_workers:
                wrapper_plan["balanced_workers"] = True
            if self.row_base is not None:
                wrapper_plan["row_base_index"] = self.row_base.index
                wrapper_plan["row_base_shift"] = self.row_base.shift
        elif direct_2d_unfolded:
            wrapper_plan["format"] = self.format
        elif self.format == "mxfp8":
            wrapper_plan["format"] = self.format
            wrapper_plan["rhs_transposed"] = self.rhs_transposed
            wrapper_plan["fused_scales"] = self.fused_scales
            wrapper_plan["logical_m_per_cta"] = self.logical_m_per_cta
            wrapper_plan["swap_ab"] = self.swap_ab
            wrapper_plan["compact_m"] = self.compact_m
            wrapper_plan["sf_tma"] = self.sf_tma
            wrapper_plan["sf_inplace"] = self.sf_inplace
            if self.tma_output:
                wrapper_plan["accumulator_stages"] = self.accumulator_stages
                wrapper_plan["prefetch_output_registers"] = (
                    self.prefetch_output_registers
                )
                wrapper_plan["tma_output"] = self.tma_output
            if self.fused_scales:
                for side, operand in (("lhs", self.lhs), ("rhs", self.rhs)):
                    row_stride, column_stride = map(
                        keyed_hint, operand.source.scale.stride()
                    )
                    # plan_mxfp8 refuses scale strides the binding does not fix.
                    assert row_stride is not None and column_stride is not None
                    wrapper_plan[side + "_scale_row_stride"] = row_stride
                    wrapper_plan[side + "_scale_column_stride"] = column_stride
        if alpha.isidentifier():
            wrapper_plan["scale_name"] = alpha
        else:
            assert isinstance(self.alpha, float)
            wrapper_plan["scale_value"] = self.alpha
        return wrapper_plan

    @property
    def workspace_bytes(self) -> int:
        # Fused / direct plans read both packed operands and their scales directly:
        # the workspace argument is only the entry's placeholder.
        if self.fused_scales or self.batch_size is not None or self.fused is not None:
            return 1
        padded_m, padded_n, padded_k = block_scaled_workspace_shape(
            self.m, self.n, self.k, self.bn, self.bk
        )
        padded_rows = padded_m + padded_n
        if self.format == "mxfp8":
            return padded_rows * padded_k // 32
        return padded_rows * padded_k // 2 + padded_rows * padded_k // 16

    def argument_tensors(self) -> tuple[torch.Tensor, ...]:
        """The five contraction operands, followed by the optional multipliers,
        placement, window codes, second RHS and its scales. The read-only gate
        table or window tables come last, in the order used by ``to_wrapper_dict``."""
        return (
            self.lhs.source.tensor,
            self.rhs.source.tensor,
            self.lhs.source.scale,
            self.rhs.source.scale,
            self.output,
            *self.output_scales,
            *(
                (self.placement.routes, self.placement.owners, self.placement.other)
                if self.placement
                else ()
            ),
            *((self.window_codes,) if self.window_codes is not None else ()),
            *(
                (self.rhs1.source.tensor, self.rhs1.source.scale)
                if self.rhs1 is not None
                else ()
            ),
            *self.window_tables,
            *((self.gate_table,) if self.gate_table is not None else ()),
        )


class NativeBlockScaledPlan(Protocol):
    """What ``codegen_block_scaled`` reads from a whole-root native block-scaled plan: the SM100 tcgen05
    ``BlockScaledMmaPlan`` and the SM120 warp-MMA plans (``sm120_block_scaled_plan.Sm120BlockScaledPlan``)."""

    @property
    def root_graph_id(self) -> int: ...

    @property
    def output(self) -> torch.Tensor: ...

    @property
    def alpha(self) -> float | torch.SymFloat: ...

    @property
    def workspace_bytes(self) -> int: ...

    def argument_tensors(self) -> tuple[torch.Tensor, ...]:
        """The lhs, rhs, lhs scale, rhs scale and output tensors, in the order of ``to_wrapper_dict``'s
        ``names``."""
        ...

    def to_wrapper_dict(
        self,
        *,
        names: tuple[str, ...],
        workspace_name: str,
        alpha: str,
        keyed_hint: Callable[[int | torch.SymInt], int | None],
    ) -> dict[str, object]: ...


def _metadata_resolver(env: CompileEnvironment) -> Callable[[object], int | None]:
    substitutions: dict[sympy.Expr, sympy.Integer] = {}
    for tensor in env.input_sources:
        for value in (*tensor.shape, *tensor.stride()):
            if (
                isinstance(value, torch.SymInt)
                and (hint := env.keyed_hint(value)) is not None
            ):
                substitutions[env.shape_env.replace(value._sympy_())] = sympy.Integer(
                    hint
                )

    def resolve(value: object) -> int | None:
        if isinstance(value, torch.fx.Node):
            value = value.meta.get("val")
        if type(value) is int:
            return value
        if isinstance(value, torch.SymInt):
            value = value._sympy_()
        if isinstance(value, sympy.Expr):
            value = env.shape_env.replace(value).xreplace(substitutions)
            if isinstance(value, sympy.Integer):
                return int(value)
        return None

    return resolve


def render_integer_recipe(
    recipe: IntegerRecipe,
    *,
    coordinates: dict[int, tuple[str, int]],
    resolve: Callable[[object], int | None],
    budget: int = 4096,
) -> IntegerCode | None:
    """Preserve integer widths and decline overflow or excessive expansion."""
    remaining = budget

    def visit(node: IntegerRecipe, depth: int = 0) -> IntegerCode | None:
        nonlocal remaining
        remaining -= 1
        if remaining < 0 or depth > 128 or node.bits not in (32, 64):
            return None
        if node.operation == "constant":
            value = resolve(node.value)
            result = (
                IntegerCode(str(value), value, value) if value is not None else None
            )
        elif node.operation == "coordinate":
            coordinate = coordinates.get(cast("int", node.value))
            if coordinate is None:
                return None
            name, extent = coordinate
            result = IntegerCode(f"cutlass.Int{node.bits}({name})", 0, extent - 1)
        else:
            args = [visit(operand, depth + 1) for operand in node.operands]
            if any(arg is None for arg in args):
                return None
            operands = [arg for arg in args if arg is not None]
            if node.operation == "cast" and len(operands) == 1:
                child = operands[0]
                result = IntegerCode(child.expression, child.low, child.high)
            elif len(operands) == 2:
                left, right = operands
                if node.operation == "add":
                    low, high, symbol = (
                        left.low + right.low,
                        left.high + right.high,
                        "+",
                    )
                elif node.operation == "sub":
                    low, high, symbol = (
                        left.low - right.high,
                        left.high - right.low,
                        "-",
                    )
                elif node.operation == "mul":
                    products = [
                        x * y
                        for x in (left.low, left.high)
                        for y in (right.low, right.high)
                    ]
                    low, high, symbol = min(products), max(products), "*"
                elif (
                    node.operation in ("floordiv", "mod")
                    and left.low >= 0
                    and right.low == right.high
                    and right.low > 0
                ):
                    if node.operation == "floordiv":
                        low, high, symbol = (
                            left.low // right.low,
                            left.high // right.low,
                            "//",
                        )
                    elif left.low // right.low == left.high // right.low:
                        low, high, symbol = (
                            left.low % right.low,
                            left.high % right.low,
                            "%",
                        )
                    else:
                        low, high, symbol = 0, right.low - 1, "%"
                else:
                    return None
                result = IntegerCode(
                    f"({left.expression} {symbol} {right.expression})", low, high
                )
            else:
                return None
            result = IntegerCode(
                f"cutlass.Int{node.bits}({result.expression})", result.low, result.high
            )
        if (
            result is None
            or result.low < -(1 << (node.bits - 1))
            or result.high >= (1 << (node.bits - 1))
        ):
            return None
        return result

    return visit(recipe)


def _prepare_operand(
    source: PackedOperand,
    row_count: int,
    group_count: int,
    group_axis: int,
    resolve: Callable[[object], int | None],
    batch_axis: int | None = None,
) -> PreparedOperand | None:
    coordinates = {
        source.row_axis: ("row", row_count),
        group_axis: ("group", group_count),
    }

    def address(
        tensor: torch.Tensor, indices: tuple[IntegerRecipe, ...]
    ) -> tuple[str, int] | None:
        shape = tuple(resolve(value) for value in tensor.shape)
        strides = tuple(resolve(value) for value in tensor.stride())
        if any(value is None or value <= 0 for value in shape) or any(
            value is None or value < 0 for value in strides
        ):
            return None
        sizes = [value for value in shape if value is not None]
        steps = [value for value in strides if value is not None]
        if len(indices) != len(sizes):
            return None
        if batch_axis is not None:
            # The descriptor carries the batch coordinate separately. Prove
            # it on *every* byte and scale access, not just on the output.
            leading = indices[0]
            if leading.operation != "tile_begin" or leading.value != batch_axis:
                return None
            indices, sizes, steps = indices[1:], sizes[1:], steps[1:]
        terms = []
        for index, size, stride in zip(indices, sizes, steps, strict=True):
            code = render_integer_recipe(
                index, coordinates=coordinates, resolve=resolve
            )
            if code is None or code.low < 0 or code.high >= size:
                return None
            terms.append(f"cutlass.Int64({code.expression}) * {stride}")
        span = 1 + sum(
            (size - 1) * stride for size, stride in zip(sizes, steps, strict=True)
        )
        if span >= 1 << 63:
            return None
        return "(" + " + ".join(terms) + ")", span

    addresses = [address(source.tensor, indices) for indices in source.byte_indices]
    scale = address(source.scale, source.scale_indices)
    if scale is None or any(item is None for item in addresses):
        return None
    checked = [item for item in addresses if item is not None]

    def uses_row(recipe: IntegerRecipe) -> bool:
        return (
            recipe.operation == "coordinate" and recipe.value == source.row_axis
        ) or any(uses_row(child) for child in recipe.operands)

    # Coalesce the original contiguous axis without changing any address. In
    # particular this covers both K-major and transposed packed sources.
    row_fast = all(
        sum(uses_row(index) for index in indices) == 1
        and any(
            index.operation == "coordinate"
            and index.value == source.row_axis
            and resolve(stride) == 1
            for index, stride in zip(indices, source.tensor.stride(), strict=True)
        )
        for indices in source.byte_indices
    )
    # The eight bytes of a group form one aligned qword when exactly one
    # index differs between the byte recipes, as the literal byte number
    # along a unit stride, and every other stride is a multiple of eight.
    strides = [resolve(stride) for stride in source.tensor.stride()]
    first = source.byte_indices[0]
    differing = [
        dim
        for dim in range(len(first))
        if any(indices[dim] != first[dim] for indices in source.byte_indices[1:])
    ]
    qword_address = None
    if (
        len(differing) == 1
        and strides[differing[0]] == 1
        and all(
            indices[differing[0]].operation == "constant"
            and not indices[differing[0]].operands
            and resolve(indices[differing[0]].value) == byte
            for byte, indices in enumerate(source.byte_indices)
        )
        and all(
            stride is not None and stride % 8 == 0
            for dim, stride in enumerate(strides)
            if dim != differing[0]
        )
    ):
        qword_address = checked[0][0]
    return PreparedOperand(
        source,
        tuple(item[0] for item in checked),
        scale[0],
        checked[0][1],
        scale[1],
        row_fast,
        qword_address,
    )


def _prepare_dot_operand(
    source: PackedOperand,
    row_count: int,
    group_count: int,
    resolve: Callable[[object], int | None],
    batch_axis: int | None,
    k_leading: bool = False,
    group_bytes: int = GROUP_ELEMENTS,
) -> PreparedOperand | None:
    """One side of a whole-K ``hl.dot_scaled`` contraction (``block_scaled_dot``).

    Supports both batched 3-D and unbatched 2-D operands across MXFP8, MXFP4,
    and NVFP4. Returns the rendered scale address; the caller proves that it
    is the native atom layout.
    """
    shape = tuple(map(resolve, source.tensor.shape))
    depth = group_count * group_bytes
    (data,) = source.byte_indices
    plane = (depth, row_count) if k_leading else (row_count, depth)
    if batch_axis is not None:
        if (
            shape != (shape[0], *plane)
            or tuple(map(resolve, source.tensor.stride()))
            != (row_count * depth, plane[1], 1)
            or len(data) != 2
            or data[0]
            != IntegerRecipe("tile_begin", value=batch_axis, bits=data[0].bits)
            or data[1]
            != IntegerRecipe("coordinate", value=source.row_axis, bits=data[1].bits)
        ):
            return None
    else:
        if (
            shape != plane
            or tuple(map(resolve, source.tensor.stride())) != (plane[1], 1)
            or len(data) != 1
            or data[0]
            != IntegerRecipe("coordinate", value=source.row_axis, bits=data[0].bits)
        ):
            return None
    sizes = tuple(map(resolve, source.scale.shape))
    steps = tuple(map(resolve, source.scale.stride()))
    indices = source.scale_indices
    if batch_axis is not None:
        if (
            len(indices) != len(sizes)
            or len(indices) < 2
            or any(size is None or size <= 0 for size in sizes)
            or any(step is None or step < 0 for step in steps)
            or indices[0]
            != IntegerRecipe("tile_begin", value=batch_axis, bits=indices[0].bits)
        ):
            return None
        scale_iter = zip(indices[1:], sizes[1:], steps[1:], strict=True)
    else:
        if (
            len(indices) != len(sizes)
            or len(indices) < 1
            or any(size is None or size <= 0 for size in sizes)
            or any(step is None or step < 0 for step in steps)
        ):
            return None
        scale_iter = zip(indices, sizes, steps, strict=True)
    coordinates = {
        source.row_axis: ("row", row_count),
        GROUP_AXIS: ("group", group_count),
    }
    terms = []
    span = 1
    for index, size, step in scale_iter:
        assert size is not None and step is not None
        recipe = group_coordinate(index, group_count)
        code = (
            render_integer_recipe(recipe, coordinates=coordinates, resolve=resolve)
            if recipe is not None
            else None
        )
        if code is None or code.low < 0 or code.high >= size:
            return None
        terms.append(f"cutlass.Int64({code.expression}) * {step}")
        span += (size - 1) * step
    if span >= 1 << 63 or row_count * depth >= 1 << 63:
        return None
    return PreparedOperand(
        source, (), "(" + " + ".join(terms) + ")", row_count * depth, span, False
    )


def _nonoverlapping_output(
    output: torch.Tensor, resolve: Callable[[object], int | None]
) -> bool:
    dimensions = []
    for size, stride in zip(output.shape, output.stride(), strict=True):
        extent, step = resolve(size), resolve(stride)
        if extent is None or step is None or extent <= 0 or step < 0:
            return False
        if extent > 1:
            dimensions.append((step, extent))
    span = 1
    for step, extent in sorted(dimensions):
        if step < span:
            return False
        span += (extent - 1) * step
    return span < 1 << 63


def _row_and_tensor_scale(
    value: Node, row_index: object, batch: Node | None = None
) -> tuple[Node, torch.Tensor, torch.Tensor] | None:
    """Match (FP32 accumulator * row) * scalar, of the same batch when batched.

    Preserve operand order: reassociating the multiplies changes finite and
    exceptional values. The row index is the exact tile used by the store.
    """
    if (
        value.target is not torch.ops.aten.mul.Tensor
        or len(value.args) != 2
        or value.kwargs
    ):
        return None
    inner, last = value.args
    scalar_load = _plain_load(last, torch.float32)
    if (
        scalar_load is None
        or scalar_load.args[1] != ([0] if batch is None else [batch])
        or not isinstance(inner, torch.fx.Node)
        or inner.target is not torch.ops.aten.mul.Tensor
        or len(inner.args) != 2
        or inner.kwargs
        or inner.meta["val"].dtype != torch.float32
    ):
        return None
    acc, broadcast = inner.args
    if (
        not isinstance(acc, torch.fx.Node)
        or not isinstance(broadcast, torch.fx.Node)
        or broadcast.target is not torch.ops.aten.unsqueeze.default
        or len(broadcast.args) != 2
        or broadcast.args[1] != 1
        or broadcast.kwargs
    ):
        return None
    row_load = _plain_load(broadcast.args[0], torch.float32)
    if row_load is None or row_load.args[1] != (
        [row_index] if batch is None else [batch, row_index]
    ):
        return None
    sources = (row_load.all_input_nodes[0], scalar_load.all_input_nodes[0])
    if any(source.target is not _tracing_ops._host_tensor for source in sources):
        return None
    return acc, sources[0].meta["val"], sources[1].meta["val"]


def _epilogue(
    store: Node,
    loop: Node | None,
    seed: Node | None,
    batch: Node | None = None,
    row_index: Node | None = None,
    inner_result: Node | None = None,
    whole_k: Node | None = None,
) -> (
    tuple[
        float | torch.SymFloat,
        tuple[torch.dtype, ...],
        set[Node],
        tuple[torch.Tensor, ...],
    ]
    | None
):
    value = store.args[2] if inner_result is None else inner_result
    seen = {store}
    if not isinstance(value, torch.fx.Node):
        return None
    if not isinstance(value.meta.get("val"), torch.Tensor):
        return None
    round_dtypes: list[torch.dtype] = []
    while (
        isinstance(value, torch.fx.Node)
        and value.target is torch.ops.prims.convert_element_type.default
    ):
        if (
            len(value.args) != 2
            or value.kwargs
            or value.args[1] not in (torch.float16, torch.bfloat16, torch.float32)
        ):
            return None
        round_dtypes.append(cast("torch.dtype", value.args[1]))
        seen.add(value)
        value = value.args[0]
    alpha: float | torch.SymFloat = 1.0
    output_scales: tuple[torch.Tensor, ...] = ()
    if isinstance(value, torch.fx.Node) and value.target is torch.ops.aten.mul.Tensor:
        if (
            len(value.args) != 2
            or value.kwargs
            or value.meta["val"].dtype != torch.float32
        ):
            return None
        seen.add(value)
        left, right = value.args
        for accumulator, scalar in ((left, right), (right, left)):
            scalar_value = (
                scalar.meta.get("val") if isinstance(scalar, torch.fx.Node) else scalar
            )
            if isinstance(scalar_value, (float, torch.SymFloat)):
                if isinstance(scalar, torch.fx.Node):
                    if scalar.target is not _tracing_ops._get_symnode:
                        return None
                    seen.add(scalar)
                # The plan holds a factor that is a float as that float, and
                # the generated module writes its plans with ``repr``, which
                # spells a float that is not finite as a name the module
                # does not bind.
                if isinstance(scalar_value, float) and not math.isfinite(scalar_value):
                    return None
                alpha = scalar_value
                value = accumulator
                break
        else:
            indices = store.args[1]
            if row_index is None:
                if not isinstance(indices, (tuple, list)) or len(indices) != (
                    2 if batch is None else 3
                ):
                    return None
                source_row = indices[-2]
            else:
                source_row = row_index
            matched = _row_and_tensor_scale(value, source_row, batch)
            if matched is None:
                return None
            value, row, scalar = matched
            output_scales = (row, scalar)
    if not isinstance(value, torch.fx.Node) or value.meta["val"].dtype != torch.float32:
        return None
    if whole_k is not None:
        # A whole-K contraction is its own FP32 accumulator: no K loop
        # carries it and no seed starts it.
        if value is not whole_k:
            return None
        seen.add(value)
        return alpha, tuple(reversed(round_dtypes)), seen, output_scales
    if value.target is _tracing_ops._phi and value.args[0] is seed:
        seen.add(value)
        value = value.args[1]
    if (
        not isinstance(value, torch.fx.Node)
        or value.target is not operator.getitem
        or value.args != (loop, 0)
        or value.kwargs
    ):
        return None
    seen.add(value)
    return alpha, tuple(reversed(round_dtypes)), seen, output_scales


def proved_owned_rows(host: HostFunction, env: CompileEnvironment) -> bool:
    """The actual root needs two stores guarded by the same forward/inverse maps."""
    device_ir = host.device_ir
    if len(device_ir.root_ids) != 1:
        return False
    root = device_ir.graphs[device_ir.root_ids[0]].graph
    stores = [n for n in root.nodes if n.target is memory_ops.store]
    return match_row_placement(stores, _metadata_resolver(env)) is not None


def batch_offered(
    device_ir: DeviceIR, env: CompileEnvironment, *, window_program: bool = False
) -> bool:
    """Whether a block-scaled contraction under a leading batch index may be
    offered to this kernel: as seeds and to the search, and as the default
    of a whole-K MXFP8 contraction.

    Only where the kernel has one root and holds no statement with an effect
    that the contraction does not own. The contraction owns one store, or
    the two stores of a proved row placement or of a window program
    (``window_program``: the caller matched one). An effect is a call that
    dead-code elimination keeps (``fx_side_effects.is_impure_node``: a
    store, an atomic, a prefetch, a device print, an assertion, impure
    inline assembly, a remote copy), in the root or in a nested block, the
    tracing ops of loops and branches aside. Such a statement of the
    kernel's own is outside the consumer, which stores the tiles of a
    product and nothing else: the plan declines such a kernel, so a start
    offered to it would be one that never compiles. It is bound as it was
    before the batched forms instead: the same candidate status, default
    config, search choices and seeds, and a config that names the native
    contraction is declined as it was (``_BATCH_OFFER``).
    """
    if len(device_ir.root_ids) != 1:
        return False
    root = device_ir.graphs[device_ir.root_ids[0]].graph
    stores = [node for node in root.nodes if node.target is memory_ops.store]
    if write_beside_collective_matmul(device_ir.graphs, stores) is not None:
        return False
    return (
        len(stores) == 1
        or (window_program and len(stores) == 2)
        or match_row_placement(stores, _metadata_resolver(env)) is not None
    )


# Limits of the lowering that a declined plan names in the error of
# ``plan_block_scaled``. Each text states its whole rule: a config that meets
# part of a rule has to find the part it lacks in the text. Where the rule of
# the whole-K MXFP8 form is another than the scaled sum's, that form has a
# text of its own (``_WHOLE_K_*`` below): neither is told of a factor or an
# output type that only the other may write. The stores' and the offer's
# texts are the scaled sum's alone: a whole-K contraction that fails either
# check is no candidate (``block_scaled_dot.expose_scaled_dot``), so no
# config reaches them with one.
_BATCH_OFFER = (
    "a contraction under a leading batch index runs on the consumer only "
    "where the kernel has one root grid and no statement with an effect "
    "beside the contraction's result (one store, or the two stores of a row "
    "placement; no other store, atomic, prefetch, print, assertion or impure "
    "inline assembly, in a nested block either)"
)
_EXACT_SIZES = (
    "the binding does not prove the exact sizes and strides of its inputs: "
    "it does not key them, or an input was bound inside an outer trace"
)
_RESULT_STORES = (
    "the stores of the kernel's root are not the contraction's result alone: "
    "one store, or the two stores of a proved row placement"
)
_BATCH_INDEX = (
    "the batch index of the store is not the begin of the batch tile: the "
    "consumer stores the product of a batch at that batch"
)
# The epilogues ``_epilogue`` matches, as a kernel writes them: the operand
# order of the two multipliers is part of the form (another order rounds
# another product), and so are their FP32 type and the float of the factor.
# A literal factor is finite: the plan holds it as a float (``scale_value``).
_EPILOGUE = (
    "the stored value is not the contraction's result under an epilogue the "
    "consumer runs: the result r, r * f or f * r for one float f (a finite "
    "literal or a host value), (r * row[m].unsqueeze(1)) * scalar[0] as "
    "written for FP32 tensors row and scalar and the store's row index m "
    "(then any conversions to FP16, BF16 or FP32), or a pure pointwise "
    "TensorSSA epilogue over the contraction accumulator(s)"
)
# A batch takes its two multipliers and no float factor (``_BATCH_OPERANDS``).
# Under a gate the plan matched, the epilogue is of the value the gate reads,
# which is rounded once (``_GATE_ROUNDING``).
_BATCH_EPILOGUE = (
    "the stored value (under a gate the plan matched, the value that gate "
    "reads) is not the contraction's result under an epilogue the consumer "
    "runs: (r * row[e, m].unsqueeze(1)) * scalar[e] as written for the result "
    "r, FP32 tensors row and scalar and the product's batch index e and row "
    "index m; then any conversions to FP16, BF16 or FP32, and in front of a "
    "gate exactly one, to BF16"
)
_GATE_ROUNDING = (
    "a gate reads the contraction's result under its epilogue rounded exactly "
    "once, to BF16: no second conversion in front of the gate"
)
# What the two proofs establish, not what the kernel does: a tensor is traced
# to an argument by identity (``tensor_input_source``), and storage is fresh
# only from the factories below in a host body ``_fresh_tensors`` reads whole.
# The tensors are the ones the plan reads or writes (``refs`` where the
# check is made): operands and their scales, bounds, multipliers, a row
# placement's tables, destinations.
_KERNEL_TENSORS = (
    "a tensor the plan reads or writes could not be traced to an argument of "
    "the kernel (the tensor passed in, not a view the kernel takes of it), or "
    "proved to be fresh storage from a factory the kernel calls (torch.empty, "
    "zeros, ones or full, their _like forms, torch.empty_strided, "
    "torch.constant_pad_nd, or Tensor.new_empty, new_zeros, new_ones or "
    "new_full; a host statement, call or write that is not known to leave "
    "tensor storage alone voids that proof for every tensor)"
)
_GRID_BEGIN = (
    "the consumer counts products, rows and columns from 0: the kernel's "
    "grid has to begin at the literal 0"
)
# The whole-K MXFP8 form: a float factor in a batched epilogue too, and a
# gate stored as its FP32 product. A gate of this form reads the value
# rounded once as well (``_GATE_ROUNDING``).
_WHOLE_K_EPILOGUE = (
    "the stored value (under a gate the plan matched, the value that gate "
    "reads) is not the contraction's result under an epilogue the consumer "
    "runs: the result r, r * f or f * r for one float f (a finite literal or "
    "a host value), or (r * row[e, m].unsqueeze(1)) * scalar[e] as written "
    "for FP32 tensors row and scalar and the product's batch index e and row "
    "index m; then any conversions to FP16, BF16 or FP32, and in front of a "
    "gate exactly one, to BF16"
)
_WHOLE_K_GATE_ARITHMETIC = (
    "a gated epilogue requires fast_math=False. Computed sigmoid gates and "
    "window programs also require cute_exact_division=True. A dense gate "
    "store requires BF16 for a rounded gate or FP32 for its unrounded product"
)
_ROW_BASE = (
    "the one index of a flat destination is not rows behind a device offset "
    "the consumer reads (base[c] // unit + bounds[e] * N + row * N + column in "
    "64 bits, bounds the row bound's tensor, no output multiplier)"
)
_ROW_BOUND = (
    "the store mask is not a row bound the consumer reads (tile rows below an "
    "int32 or int64 limit, or below the difference of two, loaded from a "
    "one-dimensional tensor)"
)
_BATCH_EXTENT = (
    "a batched contraction needs 2 to 65535 batches of at least two rows (a "
    "singleton extent collapses the rank of its TMA descriptors)"
)
_BATCH_OPERANDS = (
    "a batched contraction needs a row prefix bound, a per-row multiplier "
    "and a per-batch multiplier"
)
_BATCH_BOUND = "a batched whole-K contraction needs a row prefix bound"
_GATE_ARITHMETIC = (
    "a gated epilogue requires fast_math=False and a BF16 output. "
    "A computed sigmoid gate also requires cute_exact_division=True"
)
_GATE_PANELS = (
    "a gated epilogue stores whole gate and value panels: the column block "
    "size and N must be multiples of twice the gate group"
)
_PAIRED_PLACEMENT = (
    "a two-destination row placement runs cute_scaled_cluster_m=2 only on "
    "complete tile pairs of 128 or 256 columns and K elements (M a multiple "
    "of 256), with cute_scaled_prepare='fused', a persistent schedule, no "
    "cute_pdl and at least two SMs"
)
_DEEP_RING = (
    "more than five input stages need a batched contraction, whose ring "
    "takes what shared memory holds"
)
_BATCH_PREPARATION = (
    "a batched contraction reads its operands in place: cute_scaled_prepare "
    "must be 'fused' or 'fused_active'"
)
_BATCH_PERSISTENT = (
    "a batched contraction needs a persistent schedule "
    "(cute_scaled_persistent True, 'shared' or 'pooled')"
)
# The whole-K form's schedules: balanced workers too, and no pool in front
# of a K prefix or rows behind a device offset (``_POOLED_FORMS``).
_DOT_PERSISTENT = (
    "a batched whole-K contraction needs a persistent schedule "
    "(cute_scaled_persistent True, 'shared', 'pooled' or 'balanced')"
)
_DOT_PERSISTENT_UNPOOLED = (
    "a batched whole-K contraction with a contraction-axis prefix or rows "
    "behind a device offset needs a persistent schedule other than a pool "
    "(cute_scaled_persistent True, 'shared' or 'balanced')"
)
_BATCH_PDL = "a batched contraction needs one CTA per tile to launch under cute_pdl"
_BATCH_TILES = (
    "a batched contraction needs complete tiles: N a multiple of 128 and of "
    "cute_scaled_tile_n, K a multiple of cute_scaled_tile_k"
)
_BATCH_PAIR = (
    "two CTAs per tile (cute_scaled_cluster_m=2) need M a multiple of 256, "
    "cute_scaled_tile_n and cute_scaled_tile_k of 128 or 256, "
    "cute_scaled_prepare 'fused' and at least two SMs"
)
_BATCH_LAYOUT = (
    "a batched contraction needs contiguous storage per batch: operand planes "
    "of rows by K/2 packed bytes, block-scale planes in the 128-row swizzle "
    "(padded to whole 128-row by 64-element atoms), a (batches, M) row "
    "multiplier, a (batches,) batch multiplier and a dense output"
)
_DOT_PREPARATION = (
    "a batched whole-K contraction reads E4M3 rows and E8M0 scale atoms in "
    "place: cute_scaled_prepare must be 'fused'"
)
_DOT_LAYOUT = (
    "a batched whole-K contraction needs contiguous storage per batch: "
    "operand planes of rows by K bytes, scale planes of 128-row by four-group "
    "atoms (padded to whole atoms), a dense output and, where it scales, a "
    "(batches, M) row multiplier and a (batches,) batch multiplier"
)
_DIRECT_2D_PREPARATION = (
    "a 2-D whole-K hl.dot_scaled contraction reads packed operands and blocked "
    "scale atoms in place: cute_scaled_prepare must be 'fused'"
)
_DIRECT_2D_TILES = (
    "a 2-D whole-K hl.dot_scaled contraction needs complete tiles: N a multiple "
    "of 128 and of cute_scaled_tile_n, K a multiple of cute_scaled_tile_k"
)
_DIRECT_2D_LAYOUT = (
    "a 2-D whole-K hl.dot_scaled contraction needs contiguous K-major operands "
    "and 128-row by four-group blocked scale atoms (padded to whole atoms)"
)
_TMA_OUTPUT = (
    "cute_scaled_tma_output requires an unbatched 2-D dense BF16 output with "
    "16-byte aligned base, row stride, and storage offset, and no gate or "
    "row placement"
)
_BATCH_SHARED = (
    "cute_scaled_persistent 'shared' splits the SM budget between the "
    "batches, and so does True where SMs are reserved "
    "(persistent_reserved_sms): with reserved SMs or two CTAs per tile "
    "every batch needs a whole cluster of it"
)
_BATCH_POOLED = (
    "cute_scaled_persistent 'pooled' walks the live tiles of at most "
    f"{POOLED_MAX_BATCHES} batches with one pool of workers, at least one "
    "cluster of them, and a pool whose CTAs and workers together stay within "
    "2**31"
)
_POOLED_FORMS = (
    "cute_scaled_persistent 'pooled' finds the batch of a tile as a worker "
    "reaches it: a K prefix and rows behind a device offset are read once a "
    "CTA, for the batch of its grid row"
)
_EPILOGUE_TEAMS = (
    "cute_scaled_epilogue_teams above one drain a batched tile: at most "
    "cute_scaled_tile_n / cute_scaled_epilogue_n teams"
)
_EPILOGUE_REGISTERS = (
    "the threads of cute_scaled_epilogue_teams leave each too few of the SM's "
    "65536 registers to load a chunk of cute_scaled_epilogue_n columns"
)
_K_PREFIX = (
    "operands masked along the contraction axis need one mask of whole K "
    "blocks in front of a batch bound: arange(K) // block * block < "
    "bounds[batch + 1] - bounds[batch]"
)
_K_PREFIX_TILES = (
    "a contraction-axis prefix needs a cute_scaled_tile_k that divides its block"
)
_K_PREFIX_LENGTH = (
    "a contraction-axis prefix needs a contraction axis of fewer than "
    f"{K_PREFIX_K_LIMIT} elements"
)
_PIPELINE_DEPTH = (
    "cute_scaled_stages input stages of this cute_scaled_tile_n by "
    "cute_scaled_tile_k tile and its epilogue tile exceed shared memory"
)
_TWO_ACCUMULATORS = (
    "two accumulator stages require a persistent direct product with "
    "tightly packed K-major operands and room for both slots in tensor memory"
)
_BALANCED_WORKERS = (
    "balanced workers divide the batches of the batched MXFP8 contraction, at "
    f"most {BALANCED_MAX_BATCHES} of them, at cute_scaled_cluster_m=1"
)
_BALANCED_RESERVED = (
    "balanced workers launch at least one worker for every batch: where SMs "
    "are reserved (persistent_reserved_sms), no more batches than the SMs "
    "that are left"
)
_GATE_WINDOWS = (
    "a gate quantized again in windows stores whole windows from the lane "
    "that owns them: the column block size and N must be multiples of twice "
    "the window, and cute_scaled_epilogue_n twice the window"
)
_WINDOW_CODES = (
    "a gate quantized again in windows stores one code per row and window "
    "in 128-row by four-window atoms: a contiguous (batches, atoms) plane "
    "padded to whole atoms"
)


def _root_grid_begins_at_zero(device_ir: DeviceIR) -> bool:
    """Whether the one root grid begins at the literal 0 on every axis.

    Read from the bounds its ``hl.tile`` call resolves to, starred arguments
    included: a call with one range has the default begin, and a begin
    counts where type propagation knows each of its entries to be the
    integer 0. (``root_grid_origin_is_canonical`` reads the call's spelling
    instead, and so counts ``hl.tile(*ranges)`` as shifted.)
    """
    # The phase's root, not ``device_ir.root_nodes``: a stage of a kernel
    # split at ``hl.barrier()`` keeps every root of the kernel there and
    # its own root in its one phase.
    (loop,) = device_ir.phases[0].root_nodes
    call = loop.iter
    if not isinstance(call, ast.Call):
        return False
    bounds: list[TypeInfo | None] = []
    for argument in call.args:
        starred = isinstance(argument, ast.Starred)
        value = argument.value if starred else argument
        assert isinstance(value, ExtendedAST)
        info = value._type_info
        if not starred:
            bounds.append(info)
        elif isinstance(info, SequenceType):
            bounds.extend(info.unpack())
        else:
            return False
    if len(bounds) < 2:
        return True
    begin, end = bounds[:2]
    if begin is None or end is None:
        return False
    if end.is_literal() and end.as_literal() is None:
        return True
    entries = begin.unpack() if isinstance(begin, SequenceType) else [begin]
    return all(
        entry.is_literal()
        and type(entry.as_literal()) is int
        and entry.as_literal() == 0
        for entry in entries
    )


def _loop_acc_source(
    root: GraphInfo, loop: Node, seed: Node, index: int
) -> tuple[Node, set[Node]] | None:
    """Resolve the root-graph accumulator handle for carry ``index`` of ``loop``."""
    gets = [
        node
        for node in root.graph.nodes
        if node.target is operator.getitem
        and node.args == (loop, index)
        and not node.kwargs
    ]
    if len(gets) != 1:
        return None
    item = gets[0]
    phis = [
        user
        for user in item.users
        if user.target is _tracing_ops._phi and user.args == (seed, item)
    ]
    if len(phis) == 1 and len(item.users) == 1:
        return phis[0], {item, phis[0]}
    return item, {item}


def _plan_block_scaled(
    graphs: Sequence[GraphInfo], reasons: list[str] | None = None
) -> BlockScaledMmaPlan | None:
    """The native plan, or None where the proof or the lowering declines.
    ``reasons`` receives the limits a declined plan ran into, for the ones
    that have a name."""

    def decline(*limits: str) -> None:
        """Name the limits this plan ran into; ``return decline(...)`` declines."""
        if reasons is not None:
            reasons.extend(limits)

    env = CompileEnvironment.current()
    df = DeviceFunction.current()
    host = HostFunction.current()
    device_ir = host.device_ir
    if (
        env.backend_name != "cute"
        or env.config_spec.target_device_capability is None
        or env.config_spec.target_device_capability[0] != 10
    ):
        return None
    if not env.exact_input_metadata_holds():
        return decline(_EXACT_SIZES)
    if (
        len(device_ir.root_ids) != 1
        or len(device_ir.phases) != 1
        or df.config.pid_type != "flat"
    ):
        return None
    candidates = [
        (info, node)
        for info in graphs
        for node in info.graph.nodes
        if BLOCK_SCALED_PROVENANCE in node.meta
    ]
    # Two source forms reach this plan: the explicit NVFP4 scaled sum, which
    # ``scaled_contraction`` rewrote into a K loop over 1 or 2 packed ``dot``s,
    # and 1 or 2 whole-K ``hl.dot_scaled`` contractions in the root itself.
    scaled_dots = () if candidates else match_scaled_dots(graphs, device_ir)
    scaled_dot = scaled_dots[0] if scaled_dots else None
    if len(candidates) not in (1, 2) and not scaled_dots:
        return None
    dual_b = len(candidates) == 2 or len(scaled_dots) == 2
    provenance: BlockScaledProvenance | ScaledDot
    provenance1: BlockScaledProvenance | ScaledDot | None = None
    root = graphs[device_ir.root_ids[0]]
    root_outputs = list(root.graph.find_nodes(op="output"))
    if len(root_outputs) != 1 or root_outputs[0].args != (None,):
        return None
    loops = [node for node in root.graph.nodes if node.target is _tracing_ops._for_loop]
    stores = [node for node in root.graph.nodes if node.target is memory_ops.store]
    resolve = _metadata_resolver(env)
    placement = (
        match_row_placement(stores, resolve)
        if len(stores) == 2 and not dual_b
        else None
    )
    # The other two-store form: a gate quantized again in windows, whose
    # second store holds one code per window. The epilogue is the batch's in
    # either format; only the whole-K form has run it on a device.
    program = (
        match_window_program(stores, env)
        if len(stores) == 2
        and not dual_b
        and placement is None
        and scaled_dot is not None
        else None
    )
    if len(stores) != 1 and placement is None and program is None:
        return decline(_RESULT_STORES)
    store = program.payload_store if program else stores[0]
    loop = seed = None
    seeds: tuple[Node, ...] = ()
    if scaled_dot is not None:
        if loops:
            return None
        provenance = scaled_dot
        if dual_b:
            provenance1 = scaled_dots[1]
    else:
        num_c = len(candidates)
        info = candidates[0][0]
        contractions = [c for _, c in candidates]
        provs = [c.meta[BLOCK_SCALED_PROVENANCE] for c in contractions]
        if any(
            cand_info is not info
            or not isinstance(cand_info, ForLoopGraphInfo)
            or not isinstance(prov, BlockScaledProvenance)
            or cand_info.graph_id != prov.loop_graph_id
            or c.target is not dot
            for (cand_info, c), prov in zip(candidates, provs, strict=True)
        ):
            return None
        provenance = provs[0]
        if dual_b:
            provenance1 = provs[1]
            if (
                provenance1.group_axis != provenance.group_axis
                or not same_packed_operand(provenance1.lhs, provenance.lhs)
                or provenance1.rhs.row_axis != provenance.rhs.row_axis
            ):
                return None
        carries = list(info.graph.find_nodes(op="placeholder"))
        exits = list(info.graph.find_nodes(op="output"))
        if (
            len(carries) != num_c
            or len(exits) != 1
            or exits[0].args != (contractions,)
            or any(
                len(c.args) != 4
                or c.args[3] != torch.float32
                or c.kwargs
                or not all(isinstance(value, torch.fx.Node) for value in c.args[:2])
                or operand_fingerprint(cast("tuple[Node, Node]", c.args[:2]))
                != prov.operand_fingerprint
                for c, prov in zip(contractions, provs, strict=True)
            )
        ):
            return None
        for idx, c in enumerate(contractions):
            carry = c.args[2]
            if (
                isinstance(carry, torch.fx.Node)
                and carry.target is _tracing_ops._new_var
                and len(carry.args) == 1
                and not carry.kwargs
            ):
                carry = carry.args[0]
            if carry is not carries[idx]:
                return None
        if any(
            node.op != "output"
            and node.target
            not in (dot, float4_e2m1fn_x2_to_float32, _tracing_ops._new_var)
            and not _is_read_only(node)
            for node in info.graph.nodes
        ):
            return None
        if len(loops) != 1:
            return None
        loop = loops[0]
        if (
            len(loop.args) != 4
            or loop.args[0] != info.graph_id
            or loop.args[1] != [0]
            or loop.kwargs
            or len(loop.args[2]) != 1
            or len(loop.args[3]) != num_c
        ):
            return None
        seed_list: list[Node] = []
        for s in loop.args[3]:
            if not isinstance(s, torch.fx.Node) or not is_zero_float32_carry(s):
                return None
            seed_list.append(s)
        seeds = tuple(seed_list)
        seed = seeds[0]
    # Logical K elements and data bytes per scale: 16 packed in 8 for NVFP4,
    # 32 packed in 16 for MXFP4, 32 in 32 for MXFP8.
    plan_format = scaled_dot.format if scaled_dot is not None else "nvfp4"
    group_k = scaled_dot.group_elements if scaled_dot is not None else 16
    group_bytes = scaled_dot.group_bytes if scaled_dot is not None else 8
    # The one index of a flat destination names a batch's rows behind a
    # device offset (``block_scaled_row_base``): the whole-K form's own.
    row_base = None
    if (
        placement is None
        and scaled_dot is not None
        and len(store.args) == 4
        and isinstance(store.args[1], (list, tuple))
        and len(store.args[1]) == 1
    ):
        row_base = match_row_base(store, resolve)
        if row_base is None:
            return decline(_ROW_BASE)
    if (
        len(store.args) != 4
        or store.kwargs
        or not isinstance(store.args[1], (list, tuple))
        or len(store.args[1]) not in ((1,) if row_base else (2, 3))
    ):
        return None
    logical_indices = (
        [placement.batch, placement.row, placement.column]
        if placement
        else [row_base.batch, row_base.row, row_base.column]
        if row_base
        else store.args[1]
    )
    batch = None
    batch_axis = None
    batches = 1
    if len(logical_indices) == 3:
        if not env.config_spec.tcgen05.batched_scaled_offered:
            # The binding did not offer a batch here (``batch_offered``): no
            # seed, repair or search knows one.
            return decline(_BATCH_OFFER)
        b = logical_indices[0]
        if not isinstance(b, torch.fx.Node) or b.target is not tile_ops.tile_begin:
            return decline(_BATCH_INDEX)
        element = packed_subscript_coordinate(b, env)
        if (
            element is None
            or element.operation != "tile_begin"
            or not isinstance(element.value, int)
        ):
            return None
        batch_axis = element.value
        block = env.block_sizes[batch_axis]
        if block.from_config(df.config) != 1:
            return None
        # ``size``, not ``numel``: a bound that is a device value has none.
        extent = resolve(block.size)
        if extent is None:
            return None
        if not 1 < extent <= 65535:
            return decline(_BATCH_EXTENT)
        batches, batch = extent, b
    mask = placement.live if placement else store.args[3]
    prefix = None
    if mask is not None:
        prefix = match_row_prefix(
            mask, logical_indices[-2], resolve, batch=batch, batches=batches
        )
        if prefix is None:
            return decline(_ROW_BOUND)
    if row_base is not None:
        # The rows in front of a batch are those the row bound counts.
        front = (
            bound_load(row_base.front, resolve, batch, batches)
            if batch is not None and prefix is not None
            else None
        )
        if (
            front is None
            or prefix is None
            or front[0] is not prefix.bounds
            or front[1] != 0
        ):
            return decline(_ROW_BASE)
    output = (
        store.args[0].meta.get("val")
        if isinstance(store.args[0], torch.fx.Node)
        else None
    )
    if (
        not isinstance(output, torch.Tensor)
        or output.ndim != (1 if row_base else 2 if batch is None or placement else 3)
        or output.dtype
        not in (
            (torch.float8_e4m3fn,)
            if program
            else (torch.float16, torch.bfloat16, torch.float32)
        )
    ):
        return None
    layout = (
        _DIRECT_2D_LAYOUT
        if scaled_dot is not None and batch is None
        else _DOT_LAYOUT
        if scaled_dot is not None
        else _BATCH_LAYOUT
    )
    gated = None
    if batch is not None and not placement and not row_base:
        gated = program.gated if program else match_gated_columns(store, env)
    if program and not gated:
        return None
    if gated and gated.dtype != torch.bfloat16 and scaled_dot is None:
        # A gate whose FP32 result is stored without rounding it to BF16 is
        # a plan of the whole-K form alone: the explicit scaled sum keeps
        # its BF16 gate. Either gate reads panels rounded to BF16.
        return decline(_GATE_ARITHMETIC)
    if gated and (
        (gated.table is None and not env.settings.cute_exact_division)
        or env.settings.fast_math
        or (not program and output.dtype != gated.dtype)
    ):
        return decline(
            _GATE_ARITHMETIC if scaled_dot is None else _WHOLE_K_GATE_ARITHMETIC
        )
    if dual_b and (
        batch is not None
        or placement is not None
        or program is not None
        or prefix is not None
    ):
        return None
    # A flat store has one index and no row among its indices: its rows are
    # the ones ``match_row_base`` found, so the two multipliers in front of a
    # flat destination are matched here and declined below by the rule they
    # break (``_ROW_BASE``: no output multiplier), not as an unknown epilogue.
    epilogue_program: EpilogueProgramPlan | None = None
    acc_extra_nodes: set[Node] = set()
    result = (
        None
        if dual_b
        else _epilogue(
            store,
            loop,
            seed,
            batch,
            placement.row if placement else row_base.row if row_base else None,
            gated.rounded if gated else None,
            scaled_dot.node if scaled_dot is not None else None,
        )
    )
    if (
        result is None
        and batch is None
        and placement is None
        and program is None
        and not gated
        and row_base is None
    ):
        acc_sources: list[Node] = []
        if scaled_dot is not None:
            acc_sources = [d.node for d in scaled_dots]
            acc_extra_nodes.update(acc_sources)
        elif loop is not None:
            for idx, s in enumerate(seeds):
                resolved = _loop_acc_source(root, loop, s, idx)
                if resolved is None:
                    acc_sources = []
                    break
                acc_sources.append(resolved[0])
                acc_extra_nodes.update(resolved[1])
        pw_epi = (
            match_pointwise_block_scaled_epilogue(store, acc_sources)
            if len(acc_sources) == (2 if dual_b else 1) and prefix is None
            else None
        )
        if pw_epi is not None:
            epilogue_program = pw_epi.to_plan_tuple()
            result = (1.0, (), pw_epi.epilogue_nodes | acc_extra_nodes, ())
    if result is None:
        return decline(
            _EPILOGUE
            if batch is None
            else _BATCH_EPILOGUE
            if scaled_dot is None
            else _WHOLE_K_EPILOGUE
        )
    alpha, round_dtypes, epilogue_nodes, output_scales = result
    # The consumer counts products, rows and columns from 0 and adds no
    # begin: the kernel's root grid has to begin at the literal 0. A grid
    # that begins elsewhere (``hl.tile([1, 0], ...)``) stays on the generic
    # contraction, the unmasked store of one product included: a store
    # through a tensor subscript (``out[m.index - 0, n]``) is bounded by the
    # output there, which fits a shifted grid of the output's extents and
    # leaves row 0 alone.
    if not _root_grid_begins_at_zero(device_ir):
        return decline(_GRID_BEGIN)
    if gated and round_dtypes != (torch.bfloat16,):
        return decline(_GATE_ROUNDING)
    if row_base is not None and output_scales:
        return decline(_ROW_BASE)
    allowed = {*epilogue_nodes, store.args[0]}
    if loop is not None and seeds:
        allowed.add(loop)
        allowed.update(seeds)
    if isinstance(mask, torch.fx.Node):
        allowed.add(mask)
    if placement or program:
        allowed.update(stores)
    if program:
        allowed.add(program.code_store.args[0])
    pending = cast("list[Node]", list(allowed))
    while pending:
        node = pending.pop()
        for argument in node.all_input_nodes:
            if argument not in allowed:
                allowed.add(argument)
                pending.append(argument)
    if any(node.op != "output" and node not in allowed for node in root.graph.nodes):
        return None
    row_axes = (provenance.lhs.row_axis, provenance.rhs.row_axis)
    if tuple(device_ir.grid_block_ids[0]) != (
        (*row_axes,) if batch is None else (batch_axis, *row_axes)
    ):
        return None
    indices = (
        (logical_indices[-2], gated.column_tile) if gated else logical_indices[-2:]
    )
    for index, axis in zip(indices, row_axes, strict=True):
        if packed_store_axis(index, env) != axis:
            return None
    if not _nonoverlapping_output(output, resolve):
        return None
    extents = [resolve(env.block_sizes[axis].size) for axis in row_axes]
    if isinstance(provenance, ScaledDot):
        # The whole K extent of both operands, in complete scale groups.
        depths = {
            resolve(provenance.lhs.tensor.shape[-1]),
            resolve(
                provenance.rhs.tensor.shape[-2 if provenance.rhs_k_leading else -1]
            ),
        }
        depth = depths.pop() if len(depths) == 1 else None
        if depth is None or depth <= 0 or depth % group_bytes:
            return None
        extents.append(depth // group_bytes)
    else:
        extents.append(resolve(env.block_sizes[provenance.group_axis].size))
    if any(value is None or value <= 0 or value >= 1 << 31 for value in extents):
        return None
    m, n, groups = [value for value in extents if value is not None]
    out_n = n
    if gated:
        tile_width = env.block_sizes[row_axes[1]].from_config(df.config)
        if (
            tile_width is None
            or tile_width % (2 * gated.group)
            or n % (2 * gated.group)
        ):
            return decline(_GATE_PANELS)
        if program and (tile_width % (2 * program.window) or n % (2 * program.window)):
            return decline(_GATE_WINDOWS)
        out_n = n // 2
    expected_shape = (m, n) if batch is None else (batches, m, out_n)
    if placement:
        expected_shape = (placement.slots, n)
        if not (
            m == placement.m
            and batches * m < 1 << 31
            and placement.slots * n < 1 << 62
            and tuple(map(resolve, placement.routes.shape)) == (batches, m)
            and tuple(map(resolve, placement.other.shape)) == expected_shape
            and tuple(map(resolve, placement.other.stride())) == (n, 1)
            and tuple(map(resolve, placement.owners.stride())) == (placement.slots, 1)
            and tuple(map(resolve, placement.routes.stride())) == (m, 1)
        ):
            return None
    if row_base is not None:
        # A flat destination holds whatever the device offsets name: only
        # the row length is the store's, and a row index times it is 32-bit.
        size = resolve(output.shape[0])
        if (
            size is None
            or size <= 0
            or row_base.columns != out_n
            or m * out_n >= 1 << 31
        ):
            return decline(_ROW_BASE)
    elif (loop is not None and resolve(loop.args[2][0]) != groups) or tuple(
        map(resolve, output.shape)
    ) != expected_shape:
        return None
    if output_scales and batch is None:
        row, scalar = output_scales
        if any(
            t.ndim != 1 or resolve(t.shape[0]) != extent or resolve(t.stride(0)) != 1
            for t, extent in ((row, m), (scalar, 1))
        ):
            return None
    if batch is not None:
        if m <= 1:
            return decline(_BATCH_EXTENT)
        # The batched consumer is one device form: its kernel bounds the live
        # rows of each batch, then scales every row and every batch before
        # rounding. A batch without the bound or without either multiplier
        # would be another kernel signature and epilogue, which nothing has
        # written or run yet: the generic lowering serves it.
        # NVFP4 scales a product twice more, by its row and by its batch, so
        # its consumer takes both multipliers; MXFP8 has no such level and its
        # consumer takes both or neither.
        if prefix is None or len(output_scales) != (
            2 if scaled_dot is None or output_scales else 0
        ):
            return decline(_BATCH_OPERANDS if scaled_dot is None else _BATCH_BOUND)
        if output_scales:
            row, post = output_scales
            if not (
                tuple(map(resolve, row.shape)) == (batches, m)
                and tuple(map(resolve, row.stride())) == (m, 1)
                and tuple(map(resolve, post.shape)) == (batches,)
                and resolve(post.stride(0)) == 1
            ):
                return decline(layout)
        if tuple(map(resolve, output.stride())) != (
            (1,) if row_base else (n, 1) if placement else (m * out_n, out_n, 1)
        ):
            return decline(layout)
        if program:
            # One code per row and window, where a later contraction reads
            # the scales of these rows: the atoms of its row operand.
            windows = out_n // program.window
            padded = ((m + 127) // 128) * 128, ((windows + 3) // 4) * 4
            atoms = padded[0] * padded[1]
            address = render_integer_recipe(
                program.address,
                coordinates={
                    row_axes[0]: ("row", m),
                    WINDOW_AXIS: ("group", windows),
                },
                resolve=resolve,
            )
            if (
                tuple(map(resolve, program.codes.shape)) != (batches, atoms)
                or tuple(map(resolve, program.codes.stride())) != (atoms, 1)
                or batches * atoms >= 1 << 63
                or address is None
                or address.low < 0
                or address.high >= atoms
                or not has_blocked_scales(address.expression, atoms, *padded)
            ):
                return decline(_WINDOW_CODES)
        # The four direct TMA descriptors rebase full, disjoint batch
        # planes. Bounds use logical row capacity, scales pad to 128 rows.
        for side, rows in ((provenance.lhs, m), (provenance.rhs, n)):
            atoms = ((rows + 127) // 128) * 128 * ((groups + 3) // 4) * 4
            t, scale = side.tensor, side.scale
            if (
                resolve(t.shape[0]) != batches
                or resolve(t.stride(0)) != rows * groups * group_bytes
                or tuple(map(resolve, scale.shape)) != (batches, atoms)
                or tuple(map(resolve, scale.stride())) != (atoms, 1)
            ):
                return decline(layout)
            if (
                batches * ((rows + 127) // 128) >= 1 << 31
                or rows * groups * group_bytes >= 1 << 40
                or batches * rows * groups * group_bytes >= 1 << 63
                or batches * atoms >= 1 << 63
            ):
                return None
    k_prefix = None
    if isinstance(provenance, ScaledDot) and provenance.k_mask is not None:
        # A mask the consumer does not reproduce is never dropped: decline.
        if batch is not None:
            k_prefix = match_k_prefix(
                provenance.k_mask,
                groups * group_k,
                resolve,
                batch=batch,
                batches=batches,
            )
        if k_prefix is None:
            return decline(_K_PREFIX)
        # The consumer rounds a batch's K extent up to blocks in 32 bits.
        if groups * group_k >= K_PREFIX_K_LIMIT:
            return decline(_K_PREFIX_LENGTH)
    refs = (
        provenance.lhs.tensor,
        provenance.lhs.scale,
        provenance.rhs.tensor,
        provenance.rhs.scale,
        *(
            (provenance1.rhs.tensor, provenance1.rhs.scale)
            if provenance1 is not None
            else ()
        ),
        *((prefix.bounds,) if prefix is not None else ()),
        *((k_prefix.bounds,) if k_prefix is not None else ()),
        *((row_base.base,) if row_base is not None else ()),
        *output_scales,
        *((placement.routes, placement.owners, placement.other) if placement else ()),
        *(program.tables if program else ()),
        *((gated.table,) if gated is not None and gated.table is not None else ()),
        *((program.codes,) if program else ()),
        output,
    )
    fresh = _fresh_tensors(host)
    if any(
        env.tensor_input_source(tensor) is None and tensor not in fresh
        for tensor in refs
    ):
        return decline(_KERNEL_TENSORS)
    names = [df.tensor_arg(tensor).name for tensor in refs]
    disjoint = df.proven_disjoint_tensor_pairs()
    writes = names[-2:] if placement or program else names[-1:]
    if any(
        frozenset((name, dest)) not in disjoint
        for pos, dest in enumerate(writes)
        for name in names[: len(names) - len(writes) + pos]
    ):
        return None
    if isinstance(provenance, ScaledDot):
        if batch_axis is None and provenance.k_mask is not None:
            return None
        lhs = _prepare_dot_operand(
            provenance.lhs,
            m,
            groups,
            resolve,
            batch_axis,
            group_bytes=group_bytes,
        )
        rhs = _prepare_dot_operand(
            provenance.rhs,
            n,
            groups,
            resolve,
            batch_axis,
            k_leading=provenance.rhs_k_leading,
            group_bytes=group_bytes,
        )
        rhs1 = (
            _prepare_dot_operand(
                provenance1.rhs,
                n,
                groups,
                resolve,
                batch_axis,
                k_leading=False,
                group_bytes=group_bytes,
            )
            if isinstance(provenance1, ScaledDot)
            else None
        )
    else:
        lhs = _prepare_operand(
            provenance.lhs, m, groups, provenance.group_axis, resolve, batch_axis
        )
        rhs = _prepare_operand(
            provenance.rhs, n, groups, provenance.group_axis, resolve, batch_axis
        )
        rhs1 = (
            _prepare_operand(
                provenance1.rhs, n, groups, provenance1.group_axis, resolve, batch_axis
            )
            if isinstance(provenance1, BlockScaledProvenance)
            else None
        )
    if lhs is None or rhs is None or (dual_b and rhs1 is None):
        return None
    bn = df.config.get("cute_scaled_tile_n", 256)
    bk = df.config.get("cute_scaled_tile_k", 256)
    stages = df.config.get("cute_scaled_stages", 4)
    cluster_m = df.config.get("cute_scaled_cluster_m", 2)
    schedule = df.config.get("cute_scaled_persistent", True)
    # The resident budget normally applies to each independent grid.y batch.
    # Sharing it changes grid.x; the tile loop already advances by grid.x.
    workers = env.config_spec.num_sm or 1
    # Balanced workers are one grid row: each counts the work of every batch
    # from the device bounds and takes its share of one batch's tiles.
    balanced = type(schedule) is str and schedule == BALANCED_WORKERS
    if balanced and (
        scaled_dot is None
        or batch is None
        or cluster_m != 1
        # A worker's scan of the batches is traced a step a batch.
        or batches > BALANCED_MAX_BATCHES
    ):
        return decline(_BALANCED_WORKERS)
    if schedule in BATCH_SHARED_SCHEDULES or balanced:
        if batch is None:
            return None
        persistent = True
    else:
        persistent = schedule
    prepare = df.config.get("cute_scaled_prepare", "tiled")
    prepare_rows = df.config.get("cute_scaled_prepare_rows", 32)
    # A window program's chunk is the two panels of one window.
    epilogue_n = df.config.get(
        "cute_scaled_epilogue_n", 2 * program.window if program else 64
    )
    if (
        prepare not in ("tiled", "linear", *DIRECT_FOLD_PREPARES)
        or prepare_rows not in (16, 32)
        or epilogue_n not in ((16, 32, 64) if batch is None else (32, 64))
        or type(bn) is not int
        or bn not in (64, 128, WIDE_TILE_N, 256)
        or (
            bn == WIDE_TILE_N
            and (batch is None or cluster_m != 1 or placement is not None)
        )
        or type(bk) is not int
        or bk not in ((128, 256) if scaled_dot is not None else (64, 128, 256))
        or type(stages) is not int
        or not 2 <= stages <= NVFP4_MAX_STAGES
        or type(cluster_m) is not int
        or cluster_m not in (1, 2)
        or type(persistent) is not bool
    ):
        return None
    tma_output = df.config.get(TMA_OUTPUT_KEY) is True
    if tma_output and not (
        batch is None
        and placement is None
        and program is None
        and prefix is None
        and not gated
        and tma_output_supported(
            output, m, n, env, resolve=resolve, is_fresh=output in fresh
        )
    ):
        return decline(_TMA_OUTPUT)
    l2_group_m = df.config.get(L2_GROUP_M_KEY, 1)
    if (
        type(l2_group_m) is not int
        or l2_group_m not in L2_GROUP_M_CHOICES
        or (l2_group_m > 1 and (batch is not None or not persistent))
    ):
        return None
    tile_count = ((m + 128 * cluster_m - 1) // (128 * cluster_m)) * ((n + bn - 1) // bn)
    if not tile_walk_fits(
        tile_count, cluster_m, tile_count if persistent is False else workers
    ):
        return None
    padded_m, padded_n, padded_k = block_scaled_workspace_shape(
        m, n, groups * group_k, bn, bk
    )
    padded_rows = padded_m + padded_n
    if (
        (m + 128 * cluster_m - 1) // (128 * cluster_m) * (128 * cluster_m) >= 1 << 31
        or (n + bn - 1) // bn * bn >= 1 << 31
        or padded_k >= 1 << 31
        or padded_rows * padded_k // 16 * 9 >= 1 << 63
        or (padded_rows * padded_k // 16 + 255) // 256 >= 1 << 31
    ):
        return None
    # Two CTAs per tile (batched or 2-D direct): paired zero-copy TMA.
    cooperative_direct = (
        (batch is not None or (placement is None and prefix is None))
        and (placement is None or df.config.get("cute_scaled_prepare") == "fused")
        and prepare == "fused"
        and cluster_m == 2
        and workers >= cluster_m
        and persistent
        and (batch is None or not df.config.get("cute_pdl", False))
        # The pair's depth is every plan's: what shared memory holds beside
        # the epilogue the config selects (``_PIPELINE_DEPTH`` below).
        and paired_direct_tiles(m, n, groups * group_k, bn, bk)
    )
    # What every batched plan needs of its config and extents: it reads both
    # operands in place, from a persistent schedule over complete tiles. A
    # batched plan that declines below names all it lacks of this first, and
    # a limit of its pair, depth or layout only where none of this is lacking.
    batch_lacks = [
        limit
        for holds, limit in (
            (
                prepare in DIRECT_FOLD_PREPARES,
                _BATCH_PREPARATION if scaled_dot is None else _DOT_PREPARATION,
            ),
            (
                persistent,
                _BATCH_PERSISTENT
                if scaled_dot is None
                else _DOT_PERSISTENT
                if k_prefix is None and row_base is None
                else _DOT_PERSISTENT_UNPOOLED,
            ),
            (
                not df.config.get("cute_pdl", False) or cluster_m == 1,
                _BATCH_PDL,
            ),
            (
                n % 128 == 0 and n % bn == 0 and (groups * group_k) % bk == 0,
                _BATCH_TILES,
            ),
        )
        if batch is not None and not holds
    ]
    if placement is not None and cluster_m == 2 and not cooperative_direct:
        return decline(*(batch_lacks or [_PAIRED_PLACEMENT]))
    rhs_k_leading = isinstance(provenance, ScaledDot) and provenance.rhs_k_leading
    # No K tile is partly masked. (Both CTAs of a pair count the K tiles of
    # their batch from the same bound, and each loads its half of a tile of
    # the right operand whichever axis leads it.)
    if k_prefix is not None and k_prefix.block % bk:
        return decline(_K_PREFIX_TILES)
    # Rings deeper than the workspace forms' five stages belong to the
    # direct consumer (proved below); shared memory bounds them.
    if stages > 5 and batch is None and prepare not in DIRECT_FOLD_PREPARES:
        return decline(_DEEP_RING)
    direct_sides = dict.fromkeys(("lhs", "rhs"), ("direct", groups * group_bytes))
    fused = None
    fold_threads = 0 if (scaled_dot is not None and batch is None) else 256
    if dual_b and (bn not in (64, 128) or prepare not in DIRECT_FOLD_PREPARES):
        return None
    if scaled_dot is not None:
        # Whole-K ``hl.dot_scaled`` operands and blocked scale atoms are read
        # directly by TMA with no workspace and no transform warps.
        if batch is None and prefix is not None:
            return decline(_ROW_BOUND)
        if prepare != "fused":
            return decline(
                _DIRECT_2D_PREPARATION if batch is None else _DOT_PREPARATION
            )
        if batch_lacks:
            # The layout comes last here as well: a config without complete
            # tiles (N or K no multiple of its tile) pads the extents the
            # scale layout is read at, and the layout is not what is wrong.
            return decline(*batch_lacks)
        if batch is None and not (
            n % 128 == 0 and n % bn == 0 and (groups * group_k) % bk == 0
        ):
            return decline(_DIRECT_2D_TILES)
        if batch is None and cluster_m == 2 and not cooperative_direct:
            return decline(_BATCH_PAIR)
        scale_sides = (
            ((lhs, padded_m), (rhs, padded_n), (rhs1, padded_n))
            if dual_b and rhs1 is not None
            else ((lhs, padded_m), (rhs, padded_n))
        )
        if (
            min(m, n) <= 1
            or padded_k != groups * group_k
            or not all(
                has_blocked_scales(
                    side.scale_address,
                    min(
                        side.scale_span,
                        contiguous_scale_prefix(side.source.scale, resolve),
                    ),
                    rows,
                    groups,
                )
                for side, rows in scale_sides
            )
        ):
            return decline(layout)
        fused = direct_sides
    elif prepare in DIRECT_FOLD_PREPARES:
        from .block_scaled_fused import fused_geometry

        lhs_span = min(
            lhs.scale_span, contiguous_scale_prefix(lhs.source.scale, resolve)
        )

        def _fused_for(rhs_op: PreparedOperand) -> dict[str, tuple[str, int]] | None:
            return fused_geometry(
                lhs_byte_addresses=lhs.byte_addresses,
                rhs_byte_addresses=rhs_op.byte_addresses,
                lhs_scale_address=lhs.scale_address,
                rhs_scale_address=rhs_op.scale_address,
                lhs_scale_span=lhs_span,
                rhs_scale_span=min(
                    rhs_op.scale_span,
                    contiguous_scale_prefix(rhs_op.source.scale, resolve),
                ),
                m=m,
                n=n,
                k=groups * group_k,
                bn=bn,
                bk=bk,
                cluster_m=cluster_m,
                cooperative_direct=cooperative_direct,
            )

        fused = _fused_for(rhs)
        if dual_b:
            if fused != direct_sides or rhs1 is None:
                return None
            if _fused_for(rhs1) != fused:
                return None
        if fused is None:
            # The knob is inert where the fused consumer cannot read the
            # sources directly: keep the preparation kernel.
            prepare = "tiled"
        else:
            if (
                prepare == "fused_active"
                and fused["lhs"][0] == fused["rhs"][0] == "direct"
            ):
                fold_threads = direct_scale_threads(bn, bk)
            # Both policies use the same fused consumer; only its active team differs.
            prepare = "fused"
    if stages > 5 and batch is None and fused is None:
        return decline(_DEEP_RING)
    if batch is not None:
        # The layout comes last: ``fused`` is not the direct pair under a
        # tiled or linear preparation or without the pair either.
        if batch_lacks:
            return decline(*batch_lacks)
        if cluster_m == 2 and not cooperative_direct:
            return decline(_BATCH_PAIR)
        if fused != direct_sides:
            return decline(layout)
    accumulator_stages = df.config.get(ACCUMULATOR_STAGES, 1)
    if type(accumulator_stages) is not int or accumulator_stages not in (1, 2):
        return None
    # Two accumulator slots require direct operands and persistence.
    # Keep both accumulator slots below the tensor-memory scale columns, or
    # sharing the columns that are missing.
    scale_vec_32 = plan_format in ("mxfp8", "mxfp4")
    if accumulator_stages == 2 and not (
        fused == direct_sides
        and persistent
        and (
            dual_b_second_accumulator_fits(plan_format, bn, bk)
            if dual_b
            else (
                mxfp8_second_accumulator_fits(bn, bk)
                if scale_vec_32
                else nvfp4_second_accumulator_fits(bn, bk)
            )
        )
    ):
        return decline(_TWO_ACCUMULATORS)
    pooled = schedule == POOLED_SCHEDULE
    reserved = env.settings.persistent_reserved_sms
    if pooled:
        # The whole budget is one pool: a product's share of it follows its
        # live rows on the device, so nothing is divided here.
        if not pooled_batches_fit(batches, tile_count, cluster_m, workers):
            return decline(_BATCH_POOLED)
        # The operand planes of a tile's product are taken as a worker
        # reaches the tile, whichever axis of the right one leads.
        if k_prefix is not None or row_base is not None:
            return decline(_POOLED_FORMS)
    elif balanced:
        # One row of workers, at least one for every batch
        # (``balanced_worker_grid``): where SMs are reserved, the batches
        # must not outnumber the SMs that are left.
        if reserved and batches > workers:
            return decline(_BALANCED_RESERVED)
    elif schedule in BATCH_SHARED_SCHEDULES or (
        persistent and reserved and batches > 1
    ):
        # A wave per product (True) launches the whole budget once for every
        # product. Where SMs are reserved its waves divide the budget as
        # "shared" does, so that the launch stays inside what is left.
        budget = shared_batch_workers(
            workers,
            batches,
            tile_count,
            reserved=reserved,
            cluster=cluster_m,
        )
        if budget is None:
            return decline(_BATCH_SHARED)
        workers = budget
    # Data B is divided across paired CTAs; SFB is replicated for the native
    # scale datapath. Leave space for epilogue tiles, alignment and barriers.
    stage_bytes = direct_stage_bytes(plan_format, bn, bk, cluster_m, dual_b=dual_b)
    if fused is not None:
        # Raw staging tiles of the transposed sides.
        stage_bytes += sum(
            bk // 2 * rows
            for side, rows in (("lhs", 128), ("rhs", bn))
            if fused[side][0] == "transpose"
        )
    # Epilogue teams drain the column chunks of a batched tile (each CTA of
    # a pair its own rows), each team its own: no more teams than chunks.
    teams = df.config.get(EPILOGUE_TEAMS_KEY, 1)
    if (
        type(teams) is not int
        or teams not in EPILOGUE_TEAMS
        or (
            teams != 1
            and not (
                batch is not None
                and bn % cast("int", epilogue_n) == 0
                and teams <= bn // cast("int", epilogue_n)
            )
        )
    ):
        return decline(_EPILOGUE_TEAMS)
    if tma_output and teams != 1:
        return decline(_EPILOGUE_TEAMS)
    # Their threads share the SM's register file with the scale team's, and
    # every one of them holds a chunk of accumulator columns at once.
    cap = epilogue_register_cap(0 if scaled_dot is not None else fold_threads, teams)
    need = (2 if dual_b else 1) * min(
        bn, cast("int", epilogue_n)
    ) + ACCUMULATOR_LOAD_REGISTERS
    if cap is not None and cap < need:
        return decline(f"{_EPILOGUE_REGISTERS} ({cap} of the {need} it takes)")
    # A lane replays the program on the windows of its own row of a chunk.
    epilogue_n_int = cast("int", epilogue_n)
    if program and (epilogue_n_int != 2 * program.window or bn % epilogue_n_int):
        return decline(_GATE_WINDOWS)
    # Epilogue staging: 128 rows by one chunk of ``epi_n = min(bn,
    # epilogue_n)`` columns, for each epilogue team (``tma_output_stage_count``
    # output stages for TMA output). A gate stages the rounded BF16 pairs
    # whatever its result type; a window program stores from the registers.
    staged_bytes = (
        0 if program else torch.bfloat16.itemsize if gated else output.element_size()
    )
    output_stages = (
        tma_output_stage_count(
            bn,
            cast("int", epilogue_n),
            direct_unfolded=scaled_dot is not None and batch is None,
            operand_format=plan_format,
            dual_b=dual_b,
        )
        if tma_output
        else 1
    )
    smem_overhead = 4096 if (scaled_dot is not None and batch is None) else 8192
    if bn < 128 and fused is not None and fused["lhs"][0] != fused["rhs"][0]:
        # One transposed operand, with the whole 128-row B scale chunk
        # charged to the ring. The two barrier arrays before the raw tile
        # and its barriers after it each round up to 1 KiB. The TMEM
        # allocation slot needs one more. A larger reserve would reject
        # working signed contractions at the shared-memory limit.
        smem_overhead = 3 * 1024
    if not nvfp4_pipeline_fits(
        stage_bytes,
        stages,
        bn,
        cast("int", epilogue_n),
        staged_bytes,
        teams,
        output_stages=output_stages,
        smem_overhead=smem_overhead,
    ):
        fit = max(
            (
                depth
                for depth in range(2, stages)
                if nvfp4_pipeline_fits(
                    stage_bytes,
                    depth,
                    bn,
                    cast("int", epilogue_n),
                    staged_bytes,
                    teams,
                    output_stages=output_stages,
                    smem_overhead=smem_overhead,
                )
            ),
            default=0,
        )
        return decline(_PIPELINE_DEPTH + (f" (at most {fit} fit)" if fit else ""))
    retention = df.config.get(RETAIN_RHS_KEY) if batch is not None else False
    warp_route = df.config.get(ROUTE_WARP_KEY) is True
    reuse = df.config.get(ROW_SCALE_REUSE_KEY)
    reuse_row_scale = (
        batch is not None
        and len(output_scales) == 2
        and (reuse is True or reuse == ROW_SCALE_PER_TILE)
    )
    if warp_route and (
        placement is None
        or (cluster_m == 2 and not cooperative_direct)
        or epilogue_n not in (32, 64)
    ):
        return None
    return BlockScaledMmaPlan(
        root.graph_id,
        lhs,
        rhs,
        output,
        alpha,
        round_dtypes,
        m,
        n,
        groups * group_k,
        bn,
        bk,
        stages,
        cluster_m,
        persistent,
        workers,
        format=plan_format,
        tma_output=tma_output,
        prepare=cast("str", prepare),
        pdl=df.config.get("cute_pdl", False) is True,
        prepare_rows=cast("int", prepare_rows),
        epilogue_n=cast("int", epilogue_n),
        fused=fused,
        row_prefix=prefix,
        batch_size=batches if batch is not None else None,
        gated_columns=gated.group if gated else 0,
        gated_clamp=gated.clamp if gated else None,
        gated_clamp_propagates_nan=gated.clamp_propagates_nan if gated else False,
        gate_table=gated.table if gated else None,
        accumulator_stages=accumulator_stages,
        scale_fold_threads=fold_threads,
        output_scales=output_scales,
        rhs1=rhs1,
        epilogue_program=epilogue_program,
        epilogue_allow_fma=bool(env.settings.fp_contraction),
        gated_lane_pairs=(
            gated is not None
            and output.dtype == torch.bfloat16
            and df.config.get(GATED_LANE_PAIRS_KEY) is True
        ),
        retain_rhs=retention if type(retention) is int else retention is True,
        stream_rhs=retention == RHS_STREAM,
        rhs_k_leading=rhs_k_leading,
        k_prefix=k_prefix,
        row_base=row_base,
        l2_group_m=l2_group_m,
        balanced_workers=balanced,
        idle_exit=batch is not None and df.config.get(IDLE_EXIT_KEY) is True,
        pooled=pooled,
        rows_first=(
            batch is not None
            and scaled_dot is not None
            and not pooled
            and df.config.get(ROWS_FIRST_KEY) is True
        ),
        mixed_rows=pooled and df.config.get(MIXED_ROWS_KEY) is True,
        epilogue_teams=teams,
        reuse_row_scale=reuse_row_scale,
        row_scale_per_tile=reuse == ROW_SCALE_PER_TILE
        and (reuse_row_scale or (warp_route and not output_scales)),
        placement=placement,
        warp_route=warp_route,
        window_program=program.literals if program else None,
        window_codes=program.codes if program else None,
        window_tables=program.tables if program else (),
    )


def plan_block_scaled(graphs: Sequence[GraphInfo]) -> None:
    df = DeviceFunction.current()
    spec = CompileEnvironment.current().config_spec
    # An omitted key takes the normalized default (``default_scaled_mma``).
    default = default_scaled_mma(
        spec.target_device_capability,
        spec.cute_sm120_block_scaled_available,
        df.config.pid_type,
    )
    if df.config.get("cute_scaled_mma", default) is not True:
        return
    from .mxfp8_mma import plan_mxfp8
    from .mxfp8_sm120 import plan_mxfp8_sm120
    from .nvfp4_sm120 import plan_nvfp4_sm120
    from .w4a8_sm120 import plan_w4a8_sm120

    reasons: list[str] = []
    plan: NativeBlockScaledPlan | None = (
        plan_mxfp8(graphs)
        or plan_mxfp8_sm120(graphs)
        or plan_nvfp4_sm120(graphs)
        or plan_w4a8_sm120(graphs)
        or _plan_block_scaled(graphs, reasons)
    )
    if plan is None:
        if not CompileEnvironment.current().dispatch_guards_enforced:
            # The calls this code serves skip the binding's dispatch guards
            # (Inductor's render of a dynamic graph), so nothing proves its
            # exact sizes: the generic contraction runs instead, as without
            # the knob.
            return
        raise exc.BackendUnsupported(
            "cute",
            "native block-scaled contraction proof declined"
            + (": " + "; ".join(reasons) if reasons else ""),
        )
    df.cute_state.root_plans.block_scaled_plan = plan


def codegen_block_scaled(cg: GenerateAST) -> bool:
    df = cg.device_function
    plan = df.cute_state.root_plans.block_scaled_plan
    if (
        plan is None
        or cg.current_root_graph_info is None
        or cg.current_root_graph_info.graph_id != plan.root_graph_id
    ):
        return False
    host = HostFunction.current()
    tensors = plan.argument_tensors()
    names = tuple(df.tensor_arg(tensor).name for tensor in tensors)
    workspace_name = df.new_var("block_scaled_workspace")
    workspace = torch.empty(
        (plan.workspace_bytes,), dtype=torch.uint8, device=plan.output.device
    )
    host.tensor_to_origin[workspace] = NameOrigin(workspace_name)
    workspace_arg = df.tensor_arg(workspace, prefer_name=workspace_name).name
    # The root call is emitted after this hook. Allocate into the outer host
    # statement list, giving every invocation and graph capture fresh storage.
    reference = host.tensor_to_origin[plan.output].host_str()
    cg.statements_stack[0].append(
        statement_from_string(
            f"{workspace_name} = torch.empty(({plan.workspace_bytes},), dtype=torch.uint8, device={reference}.device)"
        )
    )
    alpha = df.literal_expr(plan.alpha)
    codegen_state = cute_codegen_state(cg)
    wrapper_plan = plan.to_wrapper_dict(
        names=names,
        workspace_name=workspace_arg,
        alpha=alpha,
        keyed_hint=CompileEnvironment.current().keyed_hint,
    )
    if isinstance(plan, BlockScaledMmaPlan) and plan.row_prefix is not None:
        prefix_name = df.tensor_arg(plan.row_prefix.bounds).name
        wrapper_plan.update(
            row_prefix_name=prefix_name,
            row_prefix_indices=(plan.row_prefix.end, plan.row_prefix.start),
            row_prefix_comparison_int32=plan.row_prefix.comparison_is_int32,
        )
        df.placeholder_args.add(prefix_name)
    if isinstance(plan, BlockScaledMmaPlan) and plan.k_prefix is not None:
        k_prefix_name = df.tensor_arg(plan.k_prefix.bounds).name
        wrapper_plan.update(
            k_prefix_name=k_prefix_name,
            k_prefix_comparison_int32=plan.k_prefix.comparison_is_int32,
        )
        df.placeholder_args.add(k_prefix_name)
    if isinstance(plan, BlockScaledMmaPlan) and plan.row_base is not None:
        row_base_name = df.tensor_arg(plan.row_base.base).name
        wrapper_plan["row_base_name"] = row_base_name
        df.placeholder_args.add(row_base_name)
    codegen_state.wrapper_plans.append(wrapper_plan)
    df.placeholder_args.update((*names, workspace_arg, alpha))
    df.preamble = []
    df.body = [ast.Pass()]
    codegen_state.declare_matmul()
    return True
