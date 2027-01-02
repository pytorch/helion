"""``CuteBackend``: the CuTe backend's implementation of the ``Backend`` hooks.

Role: hook surface.  Core (``helion/_compiler/backend.py``) calls the
hooks; this module answers them by forwarding into the package: the host
rewrites (``customize_ast``), the device-IR passes (``rewrite_device_ir`` ->
``ir_passes``), the search-surface registration (``search_surface``), the
tile / reduction / program-id strategies (the core per-thread planner
``per_thread_planning``, ``reduction_emitter``, ``tcgen05.scheduler_pids``), the
per-thread strategies' layout and lane-nest hooks (``tile_packing``,
``lane_cluster_split``, ``lane_loops.nest_check``), the
planner cascade (``pre_codegen``), the emitter registries (``emitters``,
``kernel_generators``), the device-body passes (``passes``), the lane
pipeline (``lane_loops.root_passes``), the state factories (``state``), the
autotune surface (``autotune``) and the runtime hooks (``runtime_hooks``).
The module-level functions before the class are the MMA / attention loop
detectors the ``per_thread_*`` hooks run for the shared per-thread tile
planner (tests patch them here).  Most imports are
function-local: ``backend_registry`` loads this module while
``compile_environment`` is still initializing.  ``README.md`` in this
directory is the map.
"""

from __future__ import annotations

import ast
import contextlib
from copy import deepcopy
import dataclasses
import functools
import hashlib
from itertools import starmap
import math
import operator
import os
import re
from typing import TYPE_CHECKING
from typing import Any
from typing import Sequence
from typing import cast

import sympy
import torch
from torch.utils._sympy.symbol import SymT
from torch.utils._sympy.symbol import symbol_is_type

from ... import _compat
from ... import exc
from ..._process_state import temporary_cache_directory
from ..._process_state import variable_here
from ..._process_state import with_own_settings
from ..ast_extension import expr_from_string
from ..ast_extension import statement_from_string
from ..backend import Backend
from ..backend import BackendState
from ..backend import DeviceIRStage
from ..backend import FloorDivision
from ..backend import _largest_divisor_at_most
from ..backend import ldexp_product
from ..backend import log
from ..per_thread_planning import fit_reduction_threads
from ..zero_fill_kernels import helper_kernel_names
from .analysis.attention_match import _attention_flash_gate_enabled
from .analysis.attention_match import _attention_flash_supported
from .analysis.attention_match import _attention_fp8_sentinel_start
from .analysis.attention_match import _attention_loop_starts_fused
from .analysis.attention_match import _attention_pattern_fits_root
from .analysis.attention_match import _attention_pattern_geometry
from .analysis.attention_match import _attention_row_bound_sentinel_start
from .analysis.attention_match import _attention_softmax_pattern_head_dim
from .analysis.match_common import root_grid_origin_is_canonical
from .analysis.specialized_mma import _grouped_rank3_specialized_mma_plan
from .analysis.specialized_mma import _kernel_specialized_mma_impl
from .analysis.specialized_mma import _kernel_specialized_mma_plan
from .analysis.specialized_mma import _specialized_mma_root_mn_block_ids
from .attention_plan import flash_head_dims_supported
from .cache_policy_loads import PACKET_LOAD_HELPERS
from .compensated_sums import HELPER_IMPORTS as COMPENSATED_SUM_IMPORTS
from .compile_options import TCGEN05_PERSISTENT_PTXAS_OPTIONS
from .compile_options import config_compile_options
from .direct_affine_plan import DIRECT_AFFINE_ORDINARY_SCHEDULE
from .dtypes import cute_cast_text
from .exp2_fastmath import FTZ_SAFE_EXP2_META_KEY
from .exp2_fastmath import TEMPLATE_EXP2_META_KEY
from .fixed_point_fold import HELPER_IMPORTS as FIXED_POINT_FOLD_IMPORTS
from .fixed_point_sums import HELPER_IMPORTS as FIXED_POINT_SUM_IMPORTS
from .gathered_launch import gathered_launch_compatible
from .half_atomics import HELPER_IMPORTS as HALF_ATOMIC_IMPORTS
from .lane_quotients import HELPER_IMPORTS as LANE_QUOTIENT_IMPORTS
from .launch_shape import LaunchShapeFlags
from .launch_shape import check_launch_shape
from .launch_shape import live_grid_thread_extents
from .launch_shape import plan_owned_launch
from .math_templates import SIGMOID_TEMPLATE
from .math_templates import argreduce_candidate_expr
from .math_templates import nan_extremum_expr
from .packet_flush_names import streaming_store_rendered
from .pdl_release import CUTE_PDL_RELEASE_DEFAULT
from .pdl_release import CUTE_PDL_SPREAD_KEY
from .pdl_release import generic_release_rendered
from .pdl_release import loader_tail_release_rendered
from .pdl_release import spread_rendered
from .reduce_call import DIRECT_COMBINES
from .reduce_call import ReduceScope
from .reduce_call import int_keyword
from .reduction_lanes import MAX_VECTOR_ROW_LANES
from .reduction_lanes import synthetic_reduction_lanes
from .reduction_lanes import unrolled_masked_row_lanes
from .scalar_recipe import PURE_HELPERS
from .state import CUTE_MASK_COLUMN_VALUES
from .state import cute_codegen_state
from .state import cute_env_state
from .state import new_codegen_state
from .state import new_device_state
from .state import new_env_state
from .target_facts import validate_grid_yz
from .tcgen05.knobs import CLUSTER_M_KEY
from .tcgen05.knobs import launch_epi_warp_groups_knob
from .tcgen05_constants import TCGEN05_AB_RING_SHIFT_CONFIG_KEY
from .tcgen05_constants import TCGEN05_AB_RING_SHIFT_SEARCH_CHOICES
from .tcgen05_constants import TCGEN05_L2_POLICY_CONFIG_KEYS
from .tcgen05_constants import TCGEN05_L2_POLICY_EVICT_FIRST
from .tcgen05_constants import TCGEN05_L2_POLICY_NONE
from .tcgen05_constants import TCGEN05_SPLIT_K_CONFIG_KEY
from .tcgen05_constants import TCGEN05_TILE_FACTOR_CONFIG_KEY
from .tcgen05_constants import TCGEN05_TVM_FFI_LAUNCH_CONFIG_KEY
from .tcgen05_prologue import ALTERNATE_PROLOGUE_IMPORT
from .tcgen05_prologue import PROLOGUE_RUNTIME_IMPORT
from .thread_budget import MAX_THREAD_BLOCK_DIMS
from .thread_budget import MAX_THREADS_PER_BLOCK
from .thread_budget import check_thread_block_dims
from .thread_budget import is_leader_test
from .thread_budget import linear_thread_index
from .thread_budget import referenced_thread_axes
from .thread_budget import thread_idx_axis

if TYPE_CHECKING:
    from collections.abc import Callable
    from collections.abc import Collection
    from collections.abc import Generator
    from collections.abc import Mapping
    from collections.abc import Sequence

    from torch._inductor.ops_handler import OpsHandler

    from ...autotuner.config_priors import ValuePrior
    from ...autotuner.config_spec import ConfigSpec
    from ...autotuner.llm.profile import LlmPromptProfile
    from ...autotuner.search_surface import BackendSearchSurface
    from ...runtime.config import Config
    from ...runtime.cute.structural_policy import CuteStructuralPolicy
    from ...runtime.kernel import BoundKernel
    from ...runtime.kernel import OutputCodeOptions
    from ...runtime.settings import Settings
    from ..aten_lowering import Lowering
    from ..aten_lowering import LoweringContext
    from ..autotuner_heuristics.registry import AutotunerHeuristicType
    from ..autotuner_heuristics.registry import CompilerHeuristicSpecializationFact
    from ..backend import HandlerOpOverrides
    from ..backend import SeparateLoops
    from ..compile_environment import CompileEnvironment
    from ..device_function import Argument
    from ..device_function import DeviceBodyContext
    from ..device_function import DeviceFunction
    from ..device_ir import DeviceIR
    from ..device_ir import ForLoopGraphInfo
    from ..device_ir import GraphInfo
    from ..device_ir_analysis import DeviceIRAnalysis
    from ..emitter_protocols import KernelGenerator
    from ..emitter_protocols import RetryPolicy
    from ..emitter_protocols import RootEmitter
    from ..generate_ast import GenerateAST
    from ..helper_function import CodegenInterface
    from ..host_function import HostFunction
    from ..inductor_lowering import CodegenState
    from ..inductor_lowering import GraphInterpreter
    from ..inductor_matmul import MatmulFacts
    from ..inductor_matmul import MatmulPlan
    from ..program_id import ForEachProgramID
    from ..program_id import ProgramIDs
    from ..reduction_strategy import ReductionEmitter
    from ..reduction_strategy import ReductionStrategy
    from ..tile_dispatch import TileStrategyDispatch
    from ..tile_strategy import DeviceGridState
    from ..tile_strategy import DeviceLoopState
    from ..tile_strategy import PerThreadNDTileStrategy
    from ..tile_strategy import TileStrategy
    from ..tile_strategy import VecLaneWrapper
    from .attention_plan import AttentionScorePlan
    from .cute_mma import _CuteMmaNode
    from .device_state import CuteDeviceFunctionState
    from .lane_loops.statements import LanePlacement
    from .lane_loops.statements import LaneScope
    from .state import CuteCodegenState
    from .state import CuteEnvState

    InductorOpOverrides = OpsHandler[Any]

# Integer dtypes narrower than the Int32 the DSL gives a Python int.
_NARROW_INTEGER_DTYPES = (torch.int8, torch.int16, torch.uint8, torch.uint16)
# The 32-bit integer dtypes.  An operation with one of their values converts
# an Int32 literal to the value's type; a literal outside Int32 is Int64 in
# the DSL, which widens the operation instead.
_INT32_WIDE_INTEGER_DTYPES = (torch.int32, torch.uint32)

# Operations the ``fast_math`` setting lowers to an approximate fp32
# instruction on this backend only (``sqrt.approx.ftz`` for the IEEE
# ``sqrt.rn``; ``lg2.approx.ftz``, ``sin.approx``, ``cos.approx`` and
# ``tanh.approx`` for libdevice's routines), by the name
# ``exc.FastMathUnused`` reports them under.  Each is 4% to 9% of a
# streaming pointwise kernel's time on a B200 (the Triton backend lowers
# them the same way with or without the setting).  ``softmax``,
# ``log_softmax``, ``silu`` and the norms reach the warning through the
# ``exp``, ``log``, ``sqrt`` and division nodes they decompose into.
_CUTE_FAST_MATH_SENSITIVE_TARGETS: dict[object, str] = {
    torch.ops.aten.sqrt.default: "sqrt",
    torch.ops.aten.log.default: "log",
    torch.ops.aten.log2.default: "log2",
    torch.ops.aten.sin.default: "sin",
    torch.ops.aten.cos.default: "cos",
    torch.ops.aten.tanh.default: "tanh",
}


def _is_negative_zero(value: float | bool) -> bool:
    return type(value) is float and value == 0.0 and math.copysign(1.0, value) < 0


def validate_thread_axis_accesses(statements: Sequence[ast.AST]) -> None:
    """Reject live invalid CUDA coordinates after owned-root scaffolding DCE."""
    nodes = [node for statement in statements for node in ast.walk(statement)]

    def thread_tuple(node: ast.AST) -> bool:
        return (
            isinstance(node, ast.Call)
            and ast.unparse(node.func) == "cute.arch.thread_idx"
        ) or (isinstance(node, ast.Name) and node.id in aliases)

    aliases: set[str] = set()
    while True:
        previous = len(aliases)
        for node in nodes:
            if isinstance(node, ast.Assign) and thread_tuple(node.value):
                aliases.update(
                    target.id for target in node.targets if isinstance(target, ast.Name)
                )
        if len(aliases) == previous:
            break
    for node in nodes:
        if not isinstance(node, ast.Subscript) or not thread_tuple(node.value):
            continue
        axis = node.slice
        if not (
            isinstance(axis, ast.Constant)
            and type(axis.value) is int
            and 0 <= axis.value < 3
        ):
            raise exc.BackendUnsupported("cute", f"thread axis {ast.unparse(axis)}")


# The ``cute.arch`` calls a thread makes on its own: its coordinates and the
# launch's shape, per-thread memory operations, scalar math and the
# programmatic-dependent-launch controls (atomics by their ``atomic_`` prefix).
# Every other ``cute.arch`` call reaches other threads: shuffles, votes, warp
# reductions, barriers, mbarriers, shared memory, warp and lane indices,
# clusters, asynchronous copies.
_CUTE_ARCH_PER_THREAD_CALLS = frozenset(
    {
        "thread_idx",
        "block_idx",
        "grid_dim",
        "block_dim",
        "load",
        "store",
        "prefetch",
        "fmax",
        "fmin",
        "exp2",
        "rcp_approx",
        "cvt_f32_tf32",
        "fma_packed_f32x2",
        "mul_packed_f32x2",
        "add_packed_f32x2",
        "sub_packed_f32x2",
        "calc_packed_f32x2_op",
        "griddepcontrol_wait",
        "griddepcontrol_launch_dependents",
    }
)
# Helion's kernel-side helpers a thread calls on its own; the others
# (``_cute_grouped_reduce_*``, ``_cute_resident_*``, the rank-1 and tcgen05
# paths) combine or stage values across threads.  ``_cute_constant_bits``
# is called by the trace, with a constant of the config
# (``handler_ops.config_constant_in_dtype``).
_CUTE_PER_THREAD_HELPERS = frozenset(
    {
        "_cute_argreduce_index",
        "_cute_atomic_add_bf16",
        "_cute_atomic_add_f16",
        "_cute_atomic_cas_b16",
        "_cute_atomic_max_float32",
        "_cute_atomic_min_float32",
        "_cute_constant_bits",
        "_cute_float4_e2m1fn_x16_dot_float32",
        "_cute_fp8e4m3fn_to_float32",
        "_cute_bf16_roundtrip_f32x2",
        "_cute_erf_exact_f32x2",
        "_cute_exp_exact_f32x2",
        "_cute_gelu_erf_exact_f32x2",
        "_cute_gelu_tanh_exact_f32x2",
        "_cute_log1p_exact_f32x2",
        "_cute_rounded_mul_f32x2",
        "_cute_sigmoid_approx_ftz_f32",
        "_cute_silu_exact_f32x2",
        "_cute_stg_v2_f32",
        "_cute_tanh_exact_f32x2",
        "_cute_ctc_ldg_u32",
        "_cute_ctc_ldg_u32x2",
        "_cute_ctc_ldg_u32x4",
        "_cute_ctc_ldg_f32x4_to_e4m3x4",
        "_cute_ctc_ldg_f32x2_to_bf16x2",
        "_cute_ctc_ldg_f32x2_to_fp16x2",
        "_cute_ctc_stg_u32x4",
        "_cute_i8x8_to_bf16x8",
        "_cute_i8x16_to_bf16x16",
        "_cute_u4sym_x8_to_bf16x8",
        "_cute_u4sym_x16_to_bf16x16",
        "_cute_u4_x8_to_bf16x8_bias128",
        "_cute_u4_x16_to_bf16x16_bias128",
        "_cute_e4m3x8_to_f32x8",
        "_cute_e4m3x16_to_f32x16",
        "_cute_f32x8_to_bf16x8",
        "_cute_ldsm_x2_trans_b8",
        "_cute_i8x4_word_to_bf16x4",
        "_cute_e4m3x4_word_to_f32x4",
        "_cute_bf16x4_to_i32x2",
        "_cute_tmem_st_16x256b_x2",
        "_cute_cpasync_bulk_s2cluster",
    }
)
# The ``cute`` entry points through which a body partitions a tile across
# threads: copies, MMA and their atoms; ``cutlass.utils`` (shared-memory and
# TMEM allocators, schedulers) and ``cutlass.pipeline`` as a whole.
_CUTE_CROSS_THREAD_ENTRY_POINTS = frozenset(
    {
        "copy",
        "gemm",
        "nvgpu",
        "autovec_copy",
        "local_partition",
        "local_tile",
        "make_copy_atom",
        "make_mma_atom",
        "make_tiled_mma",
    }
)
_CUTE_CROSS_THREAD_ENTRY_PREFIXES = ("make_tiled_copy",)


def _cross_thread_constructs(
    statements: Sequence[ast.AST], *, waits: bool = False
) -> list[str]:
    """The constructs of a kernel body that reach other threads or hand a tile to a collective.

    Each was emitted for the static launch shape: the lanes a warp reduction
    spans, the stride of a shared-memory reduction's lane index, the
    partition of a tiled copy or MMA.  A launch axis sized by a kernel
    argument holds a one in that shape, so the construct is wrong once the
    axis has more than one thread (a warp reduction over 32 column threads
    beside eight row threads sums across rows).  Fail closed: every
    ``cute.arch`` call outside ``_CUTE_ARCH_PER_THREAD_CALLS`` and every
    ``_cute_`` helper outside ``_CUTE_PER_THREAD_HELPERS`` counts.  Only the
    barrier of the CTA does not: it waits for all threads, however many the
    launch has.  With ``waits`` it counts, too: the threads may wait for one
    another (``waits_for_threads``), and more of them at a barrier can hang.
    """
    found: set[str] = set()
    for statement in statements:
        for node in ast.walk(statement):
            if isinstance(node, ast.Name):
                if (
                    node.id.startswith("_cute_")
                    and node.id not in _CUTE_PER_THREAD_HELPERS
                ):
                    found.add(node.id)
                continue
            if not isinstance(node, ast.Attribute):
                continue
            owner = node.value
            if isinstance(owner, ast.Name):
                if owner.id == "cute" and (
                    node.attr in _CUTE_CROSS_THREAD_ENTRY_POINTS
                    or node.attr.startswith(_CUTE_CROSS_THREAD_ENTRY_PREFIXES)
                ):
                    found.add(f"cute.{node.attr}")
                elif owner.id == "cutlass" and node.attr in ("utils", "pipeline"):
                    found.add(f"cutlass.{node.attr}")
            elif (
                isinstance(owner, ast.Attribute)
                and isinstance(owner.value, ast.Name)
                and owner.value.id == "cute"
                and owner.attr == "arch"
                and node.attr not in _CUTE_ARCH_PER_THREAD_CALLS
                and (waits or node.attr != "sync_threads")
                and not node.attr.startswith("atomic_")
            ):
                found.add(f"cute.arch.{node.attr}")
    return sorted(found)


def _symbolic_axes_text(axes: dict[int, str]) -> str:
    return ", ".join(f"{axis} ({expr})" for axis, expr in sorted(axes.items()))


def _thread_axes_read_outside_leader_guards(statements: Sequence[ast.AST]) -> set[int]:
    """The launch axes whose thread index the body reads, leader guards aside.

    A leader guard compares the index with zero (``cute.arch.thread_idx()[k]
    == 0``, see ``atomic_ops._cute_leader_predicate``); it is the one read of
    an axis that holds for a single thread.
    """
    guards: set[int] = set()
    for statement in statements:
        for node in ast.walk(statement):
            if is_leader_test(node):
                guards.add(id(node.left))
    axes: set[int] = set()
    for statement in statements:
        for node in ast.walk(statement):
            axis = thread_idx_axis(node)
            if axis is not None and id(node) not in guards:
                axes.add(axis)
    return axes


def launch_drops_root_threads(
    dims: Sequence[int], roots: Sequence[Mapping[int, int]]
) -> tuple[int, int] | None:
    """The first ``(axis, extent)`` of a root loop's read axes that ``dims``
    launches narrower than its extent, or ``None``.

    ``roots`` holds, per root loop, the thread extent of each launch axis
    the root's own statements read (``CuteCodegenState.root_read_axis_sizes``).
    An axis a root never reads (a tile whose index is unused) is absent and
    may launch one thread, whatever extent a sibling root records for it.
    """
    for root in roots:
        for axis, extent in sorted(root.items()):
            if axis < len(dims) and dims[axis] < extent:
                return axis, extent
    return None


def _reject_dropped_root_threads(
    dims: Sequence[int], roots: Sequence[Mapping[int, int]]
) -> None:
    """Refuse a launch that never runs some of a root tile's threads.

    A root tile's threads index its rows and columns directly on the axes its
    statements read; a launch narrower than them never runs the rows past the
    launch, leaving their outputs unwritten.
    """
    dropped = launch_drops_root_threads(dims, roots)
    if dropped is not None:
        axis, live = dropped
        raise exc.BackendUnsupported(
            "cute",
            f"launch block {tuple(dims)} drops threads of a root tile that "
            f"reads {live} threads on axis {axis}",
        )


def _reject_launch_unfit_for_matmul_sums(
    sums: Sequence[tuple[int, int]], dims: Sequence[int]
) -> None:
    """Refuse a launch without the threads that share a product's sum.

    With eight threads for K, the scalar dot emits

        k = tile_k + thread_idx()[0] * 32 + lane
        dot_acc = dot_acc + a[k] * b[k]
        acc = base + warp_reduction_sum(dot_acc, threads_in_group=8)

    Under a launch of (4, 64, 1) two rows of four threads add the same half of
    the products. Under a wider launch, which loops can share, other groups
    add products of the next tile and store them to the same element.
    """
    for axis, threads in sums:
        launched = dims[axis] if axis < len(dims) else 1
        if launched != threads:
            raise exc.BackendUnsupported(
                "cute",
                f"{threads} threads on axis {axis} share the sum of a product "
                f"but the launch {tuple(dims)} runs {launched} there",
            )


def _reject_launch_unfit_for_shared_reductions(
    statements: Sequence[ast.AST], dims: Sequence[int]
) -> None:
    """Refuse a launch that does not run whole groups of a shared reduction.

    The shared grouped reductions (``GROUPED_SHARED_REDUCES`` and the shared
    tree) fold groups of ``group_span`` lanes of the flattened CTA thread id:
    each warp of a group leaves a partial in shared memory and the group's
    first lanes fold all ``group_span // 32`` of them, in scratch sized for
    ``group_count`` groups.

    - A thread count that is not a whole number of groups leaves the last
      group short: its first lanes fold partials no thread wrote.
      ``finalize_reduce_groups`` trims ``group_count`` to the groups a launch
      forms, but only whole ones (``_launched_groups``).
    - More threads than ``group_count`` groups hold write past the scratch.

    The silent-truncation check of ``launcher_args`` refuses a launch that
    drops threads the code reads only in kernels without an MMA, so in a
    kernel with several roots one root's ``cute.gemm`` lifted it from a
    sibling root's K-split dot: two roots asking for ``16 x 16 x 16``
    threads launched ``block=(16, 16, 1)``, 256 threads, for a fold over
    4096 lanes.
    """
    from .reduction_threads import grouped_reductions

    threads = functools.reduce(operator.mul, dims, 1)
    for call, name, span in grouped_reductions(statements):
        if name == ReduceScope.WARP.value:
            continue
        if threads % span:
            raise exc.BackendUnsupported(
                "cute",
                f"a shared cross-warp reduction folds groups of {span} lanes "
                f"but the launch block {tuple(dims)} runs {threads} threads",
            )
        groups = int_keyword(call, "group_count")
        if groups is not None and threads > span * groups:
            raise exc.BackendUnsupported(
                "cute",
                f"a shared cross-warp reduction folds {groups} groups of "
                f"{span} lanes but the launch block {tuple(dims)} runs "
                f"{threads} threads",
            )


def _reject_multi_root_reduction_surplus(
    device_function: DeviceFunction, dims: Sequence[int]
) -> None:
    """Refuse a multi-root launch whose width on a reduction's axis differs
    from the reduction's own lane count.

    Root loops share one launch, the elementwise max of their thread shapes,
    so a root reducing over fewer lanes than another root runs on that axis
    runs surplus lanes: they index past the reduced extent, reduce among
    themselves and race the reduction's result to the same address.  As for
    ``hl.barrier()`` phases (``_multi_phase_block_dims``), such a reduction is
    rejected rather than folded with the surplus lanes.
    """
    from ..reduction_strategy import ReductionStrategy
    from .reduction_coordinates import reduced_block_ids

    tile_strategy = device_function.tile_strategy
    reduced = reduced_block_ids(device_function.codegen)
    for strategy in tile_strategy.strategies:
        if (
            not isinstance(strategy, ReductionStrategy)
            or strategy.block_index not in reduced
        ):
            continue
        count = strategy._reduction_thread_count()
        axis = tile_strategy.thread_axis_for_strategy(strategy)
        if count > 1 and axis is not None and axis < len(dims) and dims[axis] != count:
            raise exc.BackendUnsupported(
                "cute",
                f"reduction block {strategy.block_index} spans {count} lanes on "
                f"thread axis {axis} but the launch {tuple(dims)} shared by the "
                f"kernel's root loops runs {dims[axis]} there; the surplus lanes "
                "would corrupt the cross-lane reduction",
            )


def _multi_phase_block_dims(
    device_function: DeviceFunction,
    *,
    exact_grid_thread_dims: tuple[int, ...],
) -> tuple[int, int, int]:
    """Launch block dims for an ``hl.barrier()`` (multi-phase) kernel.

    All phases run inside one persistent CTA, so the launch is the elementwise
    max of the thread extents the phase bodies recorded.  A phase with fewer
    lanes on an axis then runs with surplus threads: tile axes mask them, but
    a cross-lane reduction over that axis would either fold the surplus lanes
    in or leave them racing on the result, so any reduced axis whose
    phase-local extent differs from the launch is rejected loudly instead of
    silently computing garbage.
    """
    # Local imports: these modules import ``compile_environment``, which
    # reaches this module back through ``backend_registry`` -> ``..backend``
    # before ``CompileEnvironment`` exists.
    from ..reduction_strategy import ReductionStrategy
    from ..tile_strategy import PerThreadNDTileStrategy
    from .reduction_coordinates import reduced_block_ids

    codegen = device_function.codegen
    tile_strategy = device_function.tile_strategy
    dims = (
        max(
            codegen.max_thread_block_dims[0],
            codegen.root_thread_block_dims[0],
            codegen.referenced_thread_block_dims[0],
            exact_grid_thread_dims[0],
        ),
        max(
            codegen.max_thread_block_dims[1],
            codegen.root_thread_block_dims[1],
            codegen.referenced_thread_block_dims[1],
            exact_grid_thread_dims[1],
        ),
        max(
            codegen.max_thread_block_dims[2],
            codegen.root_thread_block_dims[2],
            codegen.referenced_thread_block_dims[2],
            exact_grid_thread_dims[2],
        ),
    )
    if functools.reduce(operator.mul, dims, 1) > MAX_THREADS_PER_BLOCK:
        raise exc.BackendUnsupported(
            "cute",
            f"hl.barrier() phases need a combined launch block of {dims} "
            f"threads, exceeding {MAX_THREADS_PER_BLOCK}",
        )

    def reject(axis: int, extent: int, what: str) -> None:
        raise exc.BackendUnsupported(
            "cute",
            f"{what} spans {extent} lanes on thread axis {axis} but the "
            f"hl.barrier() launch {dims} runs {dims[axis]} there; the surplus "
            "lanes of another phase would corrupt the cross-lane reduction",
        )

    reduced = reduced_block_ids(codegen)
    for strategy in tile_strategy.strategies:
        base_axis = tile_strategy.thread_axis_for_strategy(strategy)
        if base_axis is None:
            continue
        if isinstance(strategy, ReductionStrategy):
            count = strategy._reduction_thread_count()
            if count > 1 and base_axis < 3 and dims[base_axis] != count:
                reject(base_axis, count, f"reduction block {strategy.block_index}")
            continue
        for (
            block_id,
            local_axis,
            size,
            _expr,
        ) in tile_strategy._iter_strategy_thread_axes(strategy):
            if block_id not in reduced or size is None:
                continue
            if isinstance(strategy, PerThreadNDTileStrategy):
                size = strategy.thread_extent_for_masking(block_id, size)
            axis = base_axis + local_axis
            if size > 1 and axis < 3 and dims[axis] != size:
                reject(axis, size, f"reduction over tile block {block_id}")
    for (
        subject,
        layout,
    ) in device_function.cute_state.lanes.multi_phase_lane_reduce_layouts:
        for axis, size in layout.items():
            if axis < 3 and dims[axis] != size:
                reject(axis, size, subject)
    return dims


def _pointwise_grid_thread_dims(
    live_extents: dict[int, int],
    final_thread_axes: set[int],
    referenced_dims: Sequence[int],
    *,
    has_pointwise_fact: bool,
    has_nested_device_loops: bool,
    has_synthetic_free_axes: bool,
) -> tuple[int, int, int] | None:
    if (
        not has_pointwise_fact
        or not live_extents
        or not final_thread_axes.issubset(live_extents)
        or has_nested_device_loops
        or has_synthetic_free_axes
    ):
        return None
    if any(axis < 0 or axis >= 3 for axis in final_thread_axes | live_extents.keys()):
        raise exc.BackendUnsupported(
            "cute", "pointwise grid requires more than three physical thread axes"
        )
    if any(referenced_dims[axis] > live_extents[axis] for axis in final_thread_axes):
        # A larger reference is not evidence that every producer has a surplus
        # mask. Do not add duplicate/out-of-tile writers to satisfy it.
        raise exc.BackendUnsupported(
            "cute", "pointwise grid reference exceeds its live producer extent"
        )
    dims = [
        live_extents.get(axis, 1) if axis in final_thread_axes else 1
        for axis in range(3)
    ]
    # CUDA's z dimension is capped independently of the total thread count.
    # A numerically complete rectangular grid can otherwise request z=128
    # while still fitting the 1024-thread product budget checked by the caller.
    if any(size > limit for size, limit in zip(dims, (1024, 1024, 64), strict=True)):
        raise exc.BackendUnsupported(
            "cute", f"pointwise grid launch exceeds CUDA per-axis limits: {tuple(dims)}"
        )
    return dims[0], dims[1], dims[2]


def _padded_operand_mma_admitted(fn: DeviceFunction, candidate: _CuteMmaNode) -> bool:
    """Whether a candidate's resolved ``(bm, bn, bk)`` passes the pure-TMA
    tcgen05 gate when it requires pure tcgen05 TMA (bounds-padded,
    hierarchical-K, or singleton-0 operand/output view)."""
    from .cute_mma import _tcgen05_padded_operand_planned

    if not candidate.operands.requires_pure_tma_tcgen05:
        return True
    op = candidate.operands
    bm = fn.resolved_block_size(op.m_block_id)
    bn = fn.resolved_block_size(op.n_block_id)
    bk = fn.resolved_block_size(op.k_block_id)
    return (
        isinstance(bm, int)
        and isinstance(bn, int)
        and isinstance(bk, int)
        and _tcgen05_padded_operand_planned(fn, candidate, bm=bm, bn=bn, bk=bk)
    )


def _detect_mma_loop(
    fn: DeviceFunction,
    block_ids: list[int],
    *,
    block_sizes: Sequence[int | torch.SymInt],
    num_threads_config: Sequence[int],
) -> bool:
    """Check if a device loop contains a matmul with MMA-compatible dtypes.

    Returns True only when the loop contains a compatible addmm/dot AND
    the grid has M and N block IDs, so the MMA pipeline can map them to tile
    offsets. Leading-batch matmul may add one extra root grid axis.
    Three-level loops (grid[M] + device_loop[N] + device_loop[K]) are NOT
    supported yet.
    """
    from ..device_ir import ForLoopGraphInfo
    from ..host_function import HostFunction
    from .cute_mma import _tcgen05_operand_prologue_planned
    from .cute_mma import _tcgen05_side_k_reduction_planned
    from .cute_mma import analyze_cute_mma_node

    # MMA lowering currently relies on a single grid state that carries
    # both the M and N axes. Nested grid loops like grid[M] + grid[N] do
    # not satisfy that requirement because GenerateAST.current_grid_state
    # only tracks the innermost grid.
    device_ir = HostFunction.current().device_ir
    if len(device_ir.grid_block_ids) != 1:
        return False
    if len(device_ir.grid_block_ids[0]) not in (2, 3):
        return False
    root_grid_block_ids = tuple(device_ir.grid_block_ids[0])
    root_grid_ids = set(root_grid_block_ids)
    # CuTe MMA fragment partitioning is currently keyed to physical threads.
    # When an M/N tile is partially serialized into lane loops, the same
    # fragment would be reused for multiple logical lanes and produce
    # incorrect results. A pure K reduction loop is different: it does not
    # contribute MMA fragment coordinates, so we can still enable mma_mode
    # there to suppress synthetic lane loops around the K body.
    if any(
        block_id in root_grid_ids and threads > 0 and threads < block_size
        for block_id, block_size, threads in zip(
            block_ids,
            block_sizes,
            num_threads_config,
            strict=False,
        )
    ):
        return False
    for graph_info in fn.codegen.codegen_graphs:
        if not isinstance(graph_info, ForLoopGraphInfo):
            continue
        if graph_info.block_ids != block_ids:
            continue
        for node in graph_info.graph.nodes:
            candidate = analyze_cute_mma_node(node, graphs=fn.codegen.codegen_graphs)
            if (
                candidate is not None
                and not candidate.requires_scalar_fallback
                and candidate.operands.grid_block_ids == root_grid_block_ids
                and candidate.operands.k_block_id in block_ids
                and (candidate.with_acc or candidate.is_dot)
            ):
                if not _padded_operand_mma_admitted(fn, candidate):
                    continue
                if (
                    candidate.operands.prologue is not None
                    or candidate.side_k_reduction is not None
                ):
                    bm = fn.resolved_block_size(candidate.operands.m_block_id)
                    bn = fn.resolved_block_size(candidate.operands.n_block_id)
                    bk = fn.resolved_block_size(candidate.operands.k_block_id)
                    if not (
                        isinstance(bm, int)
                        and isinstance(bn, int)
                        and isinstance(bk, int)
                    ):
                        continue
                    if (
                        candidate.operands.prologue is not None
                        and not _tcgen05_operand_prologue_planned(
                            fn, candidate, bm=bm, bn=bn, bk=bk
                        )
                    ):
                        continue
                    if (
                        candidate.side_k_reduction is not None
                        and not _tcgen05_side_k_reduction_planned(
                            fn, candidate, bm=bm, bn=bn, bk=bk
                        )
                    ):
                        continue
                return True
    return False


def _specialized_mma_root_thread_layout(
    root_block_ids: Sequence[int], config: Config
) -> tuple[int, int, int, int, bool, bool] | None:
    """``(bm, bn, m_threads, n_threads, m_explicit, n_explicit)`` of the root.

    An automatic thread count (``num_threads`` of 0) stands in as the block
    size, trimmed to the 1024-thread CTA budget; the flags tell the MMA
    support predicate whether the M / N counts were requested by the config.
    """
    from ..compile_environment import CompileEnvironment

    if len(root_block_ids) != 2:
        return None
    env = CompileEnvironment.current()
    root_block_sizes: list[int] = []
    root_thread_counts: list[int] = []
    root_thread_auto: list[bool] = []
    for block_id in root_block_ids:
        block_size = env.block_sizes[block_id].from_config(config)
        if not isinstance(block_size, int):
            return None
        root_block_sizes.append(block_size)
        threads = env.config_spec.num_threads.config_get(
            config.num_threads, block_id, 0
        )
        root_thread_counts.append(threads if threads > 0 else block_size)
        root_thread_auto.append(threads == 0)
    if functools.reduce(operator.mul, root_thread_counts, 1) > 1024:
        for idx in (1, 0):
            if not root_thread_auto[idx]:
                continue
            other_threads = root_thread_counts[1 - idx]
            next_threads = _largest_divisor_at_most(
                root_block_sizes[idx], max(1024 // max(other_threads, 1), 1)
            )
            root_thread_counts[idx] = next_threads
            if functools.reduce(operator.mul, root_thread_counts, 1) <= 1024:
                break
    return (
        root_block_sizes[0],
        root_block_sizes[1],
        root_thread_counts[0],
        root_thread_counts[1],
        not root_thread_auto[0],
        not root_thread_auto[1],
    )


def _specialized_mma_root_threads_support_impl(
    mma_impl: str,
    *,
    bm: int,
    bn: int,
    root_m_threads: int,
    root_n_threads: int,
    root_m_threads_explicit: bool,
    root_n_threads_explicit: bool,
    epi_warp_groups: int = 1,
) -> bool:
    from .cute_mma import _mma_active_n_threads
    from .cute_mma import _tcgen05_root_m_threads
    from .cute_mma import _tcgen05_root_n_threads

    if mma_impl == "tcgen05":
        # The tcgen05 role launch is one physical warp per role row (see
        # ``_tcgen05_root_m_threads``) and its y extent is the role warp
        # count, clamped by the SIMT N axis (``_tcgen05_root_n_threads``):
        # an explicit M or N thread count has to be exactly the width the
        # launch planning resolves, so another request takes the generic
        # SIMT path instead of launching warps the role predicates and the
        # pipeline-init barrier do not count, or too few warps for the
        # roles.  Automatic counts arrive here as the tile extents and are
        # resolved by the launch planning.
        physical_m_threads = _tcgen05_root_m_threads(bm, bn)
        if root_m_threads_explicit:
            m_threads_supported = root_m_threads == physical_m_threads
        else:
            m_threads_supported = physical_m_threads <= root_m_threads <= bm
        if root_n_threads_explicit:
            n_threads_supported = root_n_threads == _tcgen05_root_n_threads(
                bn, epi_warp_groups=epi_warp_groups
            )
        else:
            n_threads_supported = (
                _mma_active_n_threads("tcgen05") <= root_n_threads <= bn
            )
        return (
            m_threads_supported
            and bm % root_m_threads == 0
            and n_threads_supported
            and bn % root_n_threads == 0
            and root_m_threads * root_n_threads <= 1024
        )
    return mma_impl in ("warp", "universal") and (
        root_m_threads == bm and root_n_threads == bn
    )


def _detect_grouped_rank3_specialized_mma_loop(
    fn: DeviceFunction,
    block_ids: list[int],
    *,
    block_sizes: Sequence[int | torch.SymInt],
    config: Config,
) -> bool:
    from ..compile_environment import CompileEnvironment
    from ..host_function import HostFunction
    from .cute_mma import _rank3_grouped_root_axes

    device_ir = HostFunction.current().device_ir
    if len(device_ir.grid_block_ids) != 1 or len(block_ids) != 1:
        return False
    root_grid_ids = device_ir.grid_block_ids[0]
    if any(block_id in root_grid_ids for block_id in block_ids):
        return False
    env = CompileEnvironment.current()
    semantic_block_ids = env.config_spec.tcgen05.matmul_block_ids
    axes = None
    if semantic_block_ids is not None:
        m_block_id, n_block_id, k_block_id = semantic_block_ids
        if env.canonical_block_id(k_block_id) == env.canonical_block_id(block_ids[0]):
            axes = _rank3_grouped_root_axes(
                env,
                device_ir,
                m_block_id=m_block_id,
                n_block_id=n_block_id,
                k_block_id=block_ids[0],
            )
    if semantic_block_ids is not None and axes is None:
        return False
    if axes is not None:
        segment_root_grid_id = axes.segment_block_id
        mn_root_grid_ids = [axes.m_block_id, axes.n_block_id]
    elif len(root_grid_ids) == 2:
        segment_root_grid_id = None
        mn_root_grid_ids = root_grid_ids
    elif len(root_grid_ids) == 3:
        segment_root_grid_id = root_grid_ids[0]
        mn_root_grid_ids = root_grid_ids[1:]
    else:
        return False
    if segment_root_grid_id is not None:
        segment_block = env.block_sizes[segment_root_grid_id].from_config(config)
        segment_threads = env.config_spec.num_threads.config_get(
            config.num_threads, segment_root_grid_id, 0
        )
        if segment_block != 1 or segment_threads not in (0, 1):
            return False
    root_layout = _specialized_mma_root_thread_layout(mn_root_grid_ids, config)
    if root_layout is None:
        return False
    (
        bm,
        bn,
        root_m_threads,
        root_n_threads,
        root_m_threads_explicit,
        root_n_threads_explicit,
    ) = root_layout
    (bk,) = block_sizes
    if not isinstance(bk, int):
        return False
    if not _specialized_mma_root_threads_support_impl(
        "tcgen05",
        bm=bm,
        bn=bn,
        root_m_threads=root_m_threads,
        root_n_threads=root_n_threads,
        root_m_threads_explicit=root_m_threads_explicit,
        root_n_threads_explicit=root_n_threads_explicit,
        epi_warp_groups=launch_epi_warp_groups_knob(config),
    ):
        return False

    for graph_info in fn.codegen.codegen_graphs:
        if getattr(graph_info, "block_ids", None) != block_ids:
            continue
        for node in graph_info.graph.nodes:
            if (
                _grouped_rank3_specialized_mma_plan(
                    node,
                    fn=fn,
                    k_block_id=block_ids[0],
                    bk=bk,
                    config=config,
                    env=env,
                )
                is not None
            ):
                return True
    return False


def _detect_specialized_mma_loop(
    fn: DeviceFunction,
    block_ids: list[int],
    *,
    block_sizes: Sequence[int | torch.SymInt],
    config: Config,
) -> bool:
    from ..host_function import HostFunction
    from .cute_mma import _choose_mma_impl
    from .cute_mma import _loop_subrange_parent_block_id
    from .cute_mma import _mma_tiles_are_static_full
    from .cute_mma import _ragged_batched_tcgen05_config
    from .cute_mma import _tcgen05_cp_async_a_mma_bm
    from .cute_mma import _tcgen05_dual_b_planned
    from .cute_mma import _tcgen05_fp32_lowering_blocked
    from .cute_mma import _tcgen05_grouped_dual_b_planned
    from .cute_mma import _tcgen05_k_parts_planned
    from .cute_mma import _tcgen05_member_group_planned
    from .cute_mma import _tcgen05_operand_prologue_planned
    from .cute_mma import _tcgen05_padded_operand_planned
    from .cute_mma import _tcgen05_side_k_reduction_planned
    from .cute_mma import analyze_cute_mma_node
    from .cute_mma import ensure_tcgen05_fragment_epilogue_plan
    from .mma_support import cute_fp32_dot_uses_tf32
    from .simt_gemm import simt_gemm_root_layout_supported
    from .simt_gemm import simt_mma_layout
    from .simt_gemm import simt_mma_requested

    if _detect_grouped_rank3_specialized_mma_loop(
        fn,
        block_ids,
        block_sizes=block_sizes,
        config=config,
    ):
        return True

    device_ir = HostFunction.current().device_ir
    if len(device_ir.grid_block_ids) != 1:
        return False
    root_grid_ids = device_ir.grid_block_ids[0]
    if len(block_ids) != 1 or any(block_id in root_grid_ids for block_id in block_ids):
        return False

    # The same boundary-only proof the root strategy applies
    # (``create_loop_strategy``): axes that only bound an inner loop carry no
    # threads or lanes, so the output tile is the root minus those axes.
    from ..compile_environment import CompileEnvironment
    from ..per_thread_planning import tile_loop_inactive_block_ids
    from .loop_nesting import boundary_only_grid_blocks

    env = CompileEnvironment.current()
    inactive_root_block_ids = frozenset(
        tile_loop_inactive_block_ids(
            fn,
            list(root_grid_ids),
            boundary_only_grid_blocks(env, device_ir, fn.codegen.codegen_graphs),
        )
    )
    candidates = []
    for graph_info in fn.codegen.codegen_graphs:
        if getattr(graph_info, "block_ids", None) != block_ids:
            continue
        for node in graph_info.graph.nodes:
            candidate = analyze_cute_mma_node(
                node, graphs=fn.codegen.codegen_graphs, config=config
            )
            if (
                candidate is not None
                and not candidate.requires_scalar_fallback
                and candidate.operands.k_block_id == block_ids[0]
                and _specialized_mma_root_mn_block_ids(
                    candidate,
                    config,
                    inactive_root_block_ids=inactive_root_block_ids,
                )
                is not None
            ):
                candidates.append((node, candidate))
    if not candidates:
        return False

    root_mn_block_ids = _specialized_mma_root_mn_block_ids(
        candidates[0][1], config, inactive_root_block_ids=inactive_root_block_ids
    )
    assert root_mn_block_ids is not None
    fixed_n = candidates[0][1].operands.rhs.rhs_fixed_n
    if fixed_n is not None:
        from .cute_mma import _tcgen05_root_m_threads
        from .cute_mma import _tcgen05_root_n_threads

        bm_raw = env.block_sizes[root_mn_block_ids[0]].from_config(config)
        if not isinstance(bm_raw, int):
            return False
        if fixed_n.tiled_n_block_id is not None:
            bn_raw = env.block_sizes[fixed_n.tiled_n_block_id].from_config(config)
            if not isinstance(bn_raw, int):
                return False
            bm, bn = bm_raw, 2 * bn_raw
        else:
            bm, bn = bm_raw, fixed_n.width
        m_req = env.config_spec.num_threads.config_get(
            config.num_threads, root_mn_block_ids[0], 0
        )
        n_req = (
            env.config_spec.num_threads.config_get(
                config.num_threads, root_mn_block_ids[1], 0
            )
            if root_mn_block_ids[1] >= 0
            else 0
        )
        root_m_threads_explicit = m_req > 0
        root_n_threads_explicit = n_req > 0
        root_m_threads = m_req if m_req > 0 else _tcgen05_root_m_threads(bm, bn)
        root_n_threads = n_req if n_req > 0 else _tcgen05_root_n_threads(bn)
    else:
        root_layout = _specialized_mma_root_thread_layout(root_mn_block_ids, config)
        if root_layout is None:
            return False
        (
            bm,
            bn,
            root_m_threads,
            root_n_threads,
            root_m_threads_explicit,
            root_n_threads_explicit,
        ) = root_layout
    (bk,) = block_sizes
    if not isinstance(bk, int):
        return False
    # Ragged batched tiles take the flat one-CTA tcgen05 pipeline (TMA
    # zero-fill, predicated stores) or a role-local persistent TMA producer
    # (``_ragged_batched_tcgen05_config``); the launch geometry must agree
    # with ``plan_tcgen05_pipeline``'s admission or the MMA warp never exists.
    from .tcgen05.operand_prologue import prologue_effective_bk

    candidates = [
        (node, candidate)
        for node, candidate in candidates
        if not candidate.operands.has_leading_passthrough
        or _mma_tiles_are_static_full(
            candidate.operands,
            bm=bm,
            bn=bn,
            bk=prologue_effective_bk(candidate.operands.prologue, bk),
        )
        or _ragged_batched_tcgen05_config(
            config,
            candidate.operands,
            bm=bm,
            bn=bn,
            bk=prologue_effective_bk(candidate.operands.prologue, bk),
        )
    ]
    if not candidates:
        return False

    # A K loop that subdivides an outer tile (``hl.tile(outer.begin,
    # outer.end)``) may only become a lane-free specialized loop through the
    # exact fp32 SIMT GEMM, which masks its steps against the loop's own end;
    # every other lowering declines it in ``plan_tcgen05_pipeline``, and a
    # declined lane-free loop would leave the scalar fallback one K element
    # per step.
    k_subrange_parent = _loop_subrange_parent_block_id(env, block_ids[0])
    k_loop_is_subrange = k_subrange_parent is not None
    k_subrange_in_root = k_subrange_parent is None or k_subrange_parent in root_grid_ids
    fp32_exact = not cute_fp32_dot_uses_tf32()
    for node, candidate in candidates:
        cand_bk = prologue_effective_bk(candidate.operands.prologue, bk)
        lhs_val = candidate.operands.lhs.source_fake
        k_parts_planned = False
        if candidate.k_parts is not None:
            primary_bk = fn.resolved_block_size(candidate.k_parts.primary_k_block_id)
            if isinstance(primary_bk, int) and _tcgen05_k_parts_planned(
                fn, candidate, bm=bm, bn=bn, bk=primary_bk
            ):
                if node in candidate.k_parts.absorbed_dots:
                    continue
                if candidate.k_parts.is_anchor_for_k_loop(node, block_ids[0]):
                    k_parts_planned = True
                    cand_bk = primary_bk
        mma_impl = _choose_mma_impl(
            candidate.operands.lhs.mma_dtype,
            # the cp.async-A kernel's 256-row tile runs 128-row subtiles
            bm=_tcgen05_cp_async_a_mma_bm(env, config, candidate, bm=bm),
            bn=2 * bn
            if (candidate.dual_b is not None and not candidate.operands.swapped)
            else bn,
            bk=cand_bk,
            config=config,
            input_device=lhs_val.device,
        )
        if (
            candidate.k_parts is not None
            and not k_parts_planned
            and candidate.operands.swapped
        ):
            mma_impl = "universal"
        if mma_impl == "tcgen05" and (
            (candidate.k_parts is not None and not k_parts_planned)
            or candidate.has_later_seeded_mma_loop
        ):
            mma_impl = "universal"
        if candidate.member_chains and not _tcgen05_member_group_planned(
            fn, candidate, bm=bm, bn=bn, bk=cand_bk
        ):
            # A members loop runs lane-free only through its tcgen05 plan:
            # declined, its chains take the lowering they had before, over
            # the K loop's lanes.
            continue
        if candidate.dual_b is not None and not _tcgen05_dual_b_planned(
            fn, candidate, bm=bm, bn=bn, bk=cand_bk
        ):
            continue
        if candidate.grouped_dual_b_chains and not _tcgen05_grouped_dual_b_planned(
            fn, candidate, bm=bm, bn=bn, bk=cand_bk
        ):
            continue
        if candidate.operands.requires_pure_tma_tcgen05 and (
            not _tcgen05_padded_operand_planned(fn, candidate, bm=bm, bn=bn, bk=cand_bk)
            or (
                lhs_val.dtype == torch.float32
                and _tcgen05_fp32_lowering_blocked(
                    fn.codegen,
                    node,
                    lhs_operand=candidate.operands.lhs,
                    rhs_operand=candidate.operands.rhs,
                    config=config,
                )
            )
        ):
            continue
        if (
            candidate.operands.prologue is not None
            and not _tcgen05_operand_prologue_planned(
                fn, candidate, bm=bm, bn=bn, bk=cand_bk
            )
        ):
            continue
        if (
            candidate.side_k_reduction is not None
            and not _tcgen05_side_k_reduction_planned(
                fn, candidate, bm=bm, bn=bn, bk=cand_bk
            )
        ):
            continue
        if candidate.operands.lhs.mma_dtype == torch.int8 and (
            mma_impl != "warp" or candidate.requires_accumulator_seed
        ):
            # ``plan_tcgen05_pipeline`` declines it to the scalar path (a
            # seeded accumulator would move it to the universal atom).
            continue
        if candidate.requires_accumulator_seed and not k_parts_planned:
            if not k_loop_is_subrange and _specialized_mma_root_threads_support_impl(
                "universal",
                bm=bm,
                bn=bn,
                root_m_threads=root_m_threads,
                root_n_threads=root_n_threads,
                root_m_threads_explicit=root_m_threads_explicit,
                root_n_threads_explicit=root_n_threads_explicit,
            ):
                return True
            continue
        if (
            mma_impl == "universal"
            and lhs_val.dtype == torch.float32
            and fp32_exact
            and k_subrange_in_root
            and lhs_val.ndim == 2
            and candidate.operands.rhs.source_fake.ndim == 2
            and not candidate.operands.has_leading_passthrough
            and simt_mma_requested(config)
            and simt_gemm_root_layout_supported(
                bm=bm,
                bn=bn,
                root_m_threads=root_m_threads,
                root_n_threads=root_n_threads,
                root_m_threads_explicit=root_m_threads_explicit,
                root_n_threads_explicit=root_n_threads_explicit,
                layout=simt_mma_layout(config),
            )
        ):
            # The exact fp32 SIMT GEMM owns the K loop (no K lanes); the
            # emitter raises rather than declining, so this agreement holds.
            return True
        if k_loop_is_subrange:
            continue
        if (
            mma_impl == "tcgen05"
            and lhs_val.dtype == torch.float32
            and candidate.operands.has_leading_passthrough
            and _tcgen05_fp32_lowering_blocked(
                fn.codegen,
                node,
                lhs_operand=candidate.operands.lhs,
                rhs_operand=candidate.operands.rhs,
                config=config,
            )
        ):
            # The emitter demotes this fp32 dot to the universal lowering
            # (``_emit_mma_pipeline``), which declines a batched GEMM: the
            # scalar fallback that runs instead reads one k per lane, so a
            # lane-free K loop would sum one k per K tile (an epilogue_subtile
            # config of fp32 4 x 512^3 bmm).
            continue
        if mma_impl != "universal" and _specialized_mma_root_threads_support_impl(
            mma_impl,
            bm=bm,
            bn=bn,
            root_m_threads=root_m_threads,
            root_n_threads=root_n_threads,
            root_m_threads_explicit=root_m_threads_explicit,
            root_n_threads_explicit=root_n_threads_explicit,
            epi_warp_groups=launch_epi_warp_groups_knob(config),
        ):
            if mma_impl == "tcgen05" and not ensure_tcgen05_fragment_epilogue_plan(
                fn,
                node,
                candidate,
                bm=bm,
                bn=bn,
                bk=cand_bk,
                config=config,
            ):
                continue
            return True
    return False


def _attention_loop_shape(
    fn: DeviceFunction,
    block_ids: list[int],
    *,
    config: Config,
) -> tuple[int, int, AttentionScorePlan] | None:
    """Recognize the flash-attention dataflow in a tile_n device loop.

    Matches BY SHAPE (not exclusivity), mirroring the spike sequence: a
    ``ForLoopGraphInfo`` over the key tile whose body holds a QK matmul
    (``aten.bmm.dtype``) feeding the online-softmax chain
    (``amax -> maximum -> sub -> exp2 -> sum``) and a ``baddbmm.default``
    (P@V) whose acc is the loop-carried output.

    Returns ``(bm, bn, score_plan)`` derived from the operand shapes -- bm =
    tile_m (query rows), bn = tile_n (key tile), score_plan = tile-local
    QK-score transforms plus head_dim -- or None when the loop is not the
    attention pattern or the validated config envelope is not met.

    This is deliberately strict so single-GEMM detection
    (``_detect_specialized_mma_loop``) is 100% untouched.
    """
    from ..compile_environment import CompileEnvironment
    from ..device_ir import ForLoopGraphInfo
    from ..host_function import HostFunction

    device_ir = HostFunction.current().device_ir
    # Attention binds to a 2-axis root grid (tile_b, tile_m), or the
    # flattened-rows form's one axis over ``B*H*M`` rows, plus one inner
    # tile_n device loop.
    if len(device_ir.grid_block_ids) != 1:
        return None
    root_grid_ids = device_ir.grid_block_ids[0]
    if len(root_grid_ids) not in (1, 2):
        return None
    if len(block_ids) != 1 or any(bid in root_grid_ids for bid in block_ids):
        return None

    graph_info = None
    for candidate in fn.codegen.codegen_graphs:
        if isinstance(candidate, ForLoopGraphInfo) and candidate.block_ids == block_ids:
            graph_info = candidate
            break
    if graph_info is None:
        return None

    pattern = _attention_softmax_pattern_head_dim(
        graph_info.graph,
        kv_block_id=block_ids[0],
    )
    if pattern is None:
        return None
    # Operand facts without a fused body (fp8 operands on a KV tile count
    # that is not static, or of a width the fp8 MMA does not tile), a K/V
    # batch index off the root or statistics whose start the fused bodies do
    # not reproduce keep the generic lowering; the search surface declines
    # them the same way.
    if not _attention_pattern_fits_root(
        pattern, root_grid_ids, kv_block_id=block_ids[0]
    ) or not _attention_loop_starts_fused(
        pattern, fn.codegen.codegen_graphs, graph_info.graph_id
    ):
        return None

    env = CompileEnvironment.current()

    # The flash kernel walks full 128-row/128-col tiles, so BOTH the query
    # (tile_m) and key/value (tile_n) sequence lengths must be exact multiples
    # of 128, and it derives num_kv from the QUERY length, so it only handles
    # SQUARE self-attention (query seq == key/value seq). Cross-attention
    # (q seq != kv seq, e.g. the 1024-query/512-kv test_attention_block_pointer
    # shape) would iterate the wrong number of KV tiles -> keep the scalar path.
    # Only statically-equal concrete sizes qualify: a dynamic (SymInt) seq is
    # rejected conservatively (size hints can collide for distinct unbacked
    # symbols). This mirrors the codegen's seq%128 gate at detection time,
    # where the device function arguments are not yet populated -- so the
    # detector never sets ``mma_mode`` / forces ``block=(128,1,1)`` on a config
    # codegen would reject.
    geometry = _attention_pattern_geometry(pattern, root_grid_ids, block_ids[0])
    if (
        geometry is None
        or geometry.q_seq != geometry.kv_seq
        or geometry.q_seq % 128 != 0
    ):
        return None
    # A per-row KV bound over a sentinel start has no single-warpgroup body:
    # one KV tile, which only that body takes, keeps the generic lowering (the
    # search surface declines the same way), and the plan tells codegen for
    # the configs that pin the body at more tiles.
    row_bound_sentinel_start = _attention_row_bound_sentinel_start(
        pattern, fn.codegen.codegen_graphs, graph_info.graph_id
    )
    if row_bound_sentinel_start and geometry.kv_seq == 128:
        return None
    # Nor do fp8 operands over a sentinel start on the single-tile family,
    # the one family their geometry runs on.
    if _attention_fp8_sentinel_start(
        pattern,
        fn.codegen.codegen_graphs,
        graph_info.graph_id,
        geometry.kv_seq // 128,
    ):
        return None
    # The flash kernel emits its OWN (batch*head, query-tile) program mapping; it
    # is only valid for the default flat pid with no L2 reordering. Persistent /
    # interleaved pids and l2_grouping remap program ids, so the emitted tile
    # indexing would address the wrong (batch, head, query-tile) -> reject.
    if config.pid_type != "flat":
        return None
    if any(grouping != 1 for grouping in config.l2_groupings):
        return None
    if any(order != [*range(len(order))] for order in config.loop_orders):
        return None
    if any(thread_count != 0 for thread_count in config.num_threads):
        return None
    cute_vector_widths = config.config.get("cute_vector_widths", [])
    if isinstance(cute_vector_widths, list) and any(
        width != 1 for width in cute_vector_widths
    ):
        return None

    # bm/bn from the config block sizes for tile_m (the root grid's last
    # axis) and tile_n (the device loop block), NOT from the grid sizes.
    bm = env.block_sizes[root_grid_ids[-1]].from_config(config)
    (bn,) = (env.block_sizes[bid].from_config(config) for bid in block_ids)
    if not isinstance(bm, int) or not isinstance(bn, int):
        return None
    # tile_b must be one (batch, head) per CTA -- the flash kernel maps the
    # b*h flatten one row per program. A tile_b block > 1 would pack multiple
    # (batch, head) rows per CTA and miscompute. Enforce what the docstrings
    # claim (previously unchecked). The flattened-rows form has no batch axis.
    if len(root_grid_ids) == 2:
        tile_b = env.block_sizes[root_grid_ids[0]].from_config(config)
        if not isinstance(tile_b, int) or tile_b != 1:
            return None
    if not row_bound_sentinel_start:
        return bm, bn, pattern.score_plan
    return (
        bm,
        bn,
        dataclasses.replace(pattern.score_plan, row_bound_sentinel_start=True),
    )


def _detect_attention_bwd_mma_loop(
    fn: DeviceFunction,
    block_ids: list[int],
    *,
    config: Config,
) -> bool:
    """True when the inner Q loop belongs to the fused backward-attention body.

    Gated on the bwd search surface flag (set at DeviceIR time by
    ``detect_flash_bwd_search_surface``) plus the validated config envelope
    (flat pid, no reorderings, 128x128 block sizes).
    """
    from ..compile_environment import CompileEnvironment
    from ..host_function import HostFunction
    from .cute_flash_bwd import match_attention_bwd

    env = CompileEnvironment.current()
    if not env.config_spec.cute_flash_bwd_search_enabled:
        return False
    device_ir = HostFunction.current().device_ir
    if len(device_ir.grid_block_ids) == 1 and len(device_ir.grid_block_ids[0]) == 3:
        return _detect_flex_attention_bwd_loop(fn, block_ids, config=config)
    if len(device_ir.grid_block_ids) != 1 or len(device_ir.grid_block_ids[0]) != 1:
        return False
    root_block_id = device_ir.grid_block_ids[0][0]
    if len(block_ids) != 1 or block_ids[0] == root_block_id:
        return False
    if not _attention_config_envelope_ok(config):
        return False
    bm = env.block_sizes[block_ids[0]].from_config(config)
    bn = env.block_sizes[root_block_id].from_config(config)
    if bm != 128 or bn != 128:
        return False
    match = match_attention_bwd(device_ir)
    if match is None:
        return False
    fn.cute_state.flash.bwd_match = match
    return True


def _detect_flex_attention_bwd_loop(
    fn: DeviceFunction,
    block_ids: list[int],
    *,
    config: Config,
) -> bool:
    """The FlexAttention backward envelope: every device loop of the q-head
    loop and the two Q-block list walks answers ``mma_mode`` from one
    whole-graph-set match, probed once per device function."""
    from ..compile_environment import CompileEnvironment
    from ..host_function import HostFunction
    from .cute_flash_bwd import _flash_bwd_gate_enabled
    from .flex_bwd_match import match_flex_attention_bwd
    from .flex_match import FLEX_PLAN_ENABLED

    # ``HELION_CUTE_FLASH_BWD=0`` disables the fused backward, dense and flex.
    if not FLEX_PLAN_ENABLED or not _flash_bwd_gate_enabled():
        return False
    device_ir = HostFunction.current().device_ir
    root_grid_ids = device_ir.grid_block_ids[0]
    if len(block_ids) != 1 or block_ids[0] in root_grid_ids:
        return False
    if not _attention_config_envelope_ok(config):
        return False
    env = CompileEnvironment.current()
    state = fn.cute_state
    if not state.flash.flex_bwd_probed:
        state.flash.flex_bwd_probed = True
        state.flash.flex_bwd_match = match_flex_attention_bwd(
            fn.codegen.codegen_graphs, root_grid_ids, env=env
        )
    match = state.flash.flex_bwd_match
    if match is None or block_ids[0] not in match.loop_block_ids:
        return False
    if (
        env.block_sizes[match.q_block_id].from_config(config) != 128
        or env.block_sizes[match.kv_block_id].from_config(config) != 128
    ):
        return False
    if any(
        env.block_sizes[block_id].from_config(config) != 1
        for block_id in (match.b_block_id, match.hk_block_id)
    ):
        return False
    state.flash.bwd_match = match
    if state.flash.bwd_block_ids is None:
        state.flash.bwd_block_ids = list(match.loop_block_ids)
    return True


def _attention_config_envelope_ok(config: Config) -> bool:
    """The fused flash bodies emit their own program mapping and own the
    whole CTA: only the flat pid with no reordering, no L2 grouping, no
    explicit thread counts, no lane vectors and no epilogue subtiling (the
    store split rewrites the graphs the matchers read) is valid."""
    if config.pid_type != "flat":
        return False
    if config.config.get("epilogue_subtile"):
        return False
    if any(grouping != 1 for grouping in config.l2_groupings):
        return False
    if any(order != [*range(len(order))] for order in config.loop_orders):
        return False
    if any(thread_count != 0 for thread_count in config.num_threads):
        return False
    cute_vector_widths = config.config.get("cute_vector_widths", [])
    return not (
        isinstance(cute_vector_widths, list)
        and any(width != 1 for width in cute_vector_widths)
    )


def _detect_flex_attention_loop(
    fn: DeviceFunction,
    block_ids: list[int],
    *,
    config: Config,
) -> bool:
    """True when ``block_ids`` is one of the device loops of a matched
    FlexAttention envelope (``flex_match.match_flex_envelope``).

    The match runs once per device function on the codegen graph copies and
    is cached on ``cute_state``; the outer list loops and the inner KV loops
    of both walks all answer True so the SIMT planner never allocates thread
    axes for them. The config envelope mirrors the collapsed detector plus
    the unit b/h tiles and the 128x128 (tile_m, tile_n) pins.
    """
    from ..compile_environment import CompileEnvironment
    from ..host_function import HostFunction
    from .flex_match import FLEX_PLAN_ENABLED
    from .flex_match import match_flex_envelope

    if not FLEX_PLAN_ENABLED:
        return False
    device_ir = HostFunction.current().device_ir
    if len(device_ir.grid_block_ids) != 1:
        return False
    root_grid_ids = device_ir.grid_block_ids[0]
    # Three root axes (b, h, m), or the collapsed envelope's two (b, m).
    if (
        len(root_grid_ids) not in (2, 3)
        or len(block_ids) != 1
        or block_ids[0] in root_grid_ids
    ):
        return False
    env = CompileEnvironment.current()
    state = fn.cute_state
    if not state.flash.flex_probed:
        state.flash.flex_probed = True
        state.flash.flex_match = match_flex_envelope(
            fn.codegen.codegen_graphs, root_grid_ids, env=env
        )
    match = state.flash.flex_match
    if match is None or block_ids[0] not in match.loop_block_ids:
        return False
    if not _attention_config_envelope_ok(config):
        return False
    bm = env.block_sizes[match.q_block_id].from_config(config)
    bn = env.block_sizes[match.kv_block_id].from_config(config)
    if bm != 128 or bn != 128:
        return False
    if any(
        env.block_sizes[block_id].from_config(config) != 1
        for block_id in (match.b_block_id, match.h_block_id)
        if block_id is not None
    ):
        return False
    # (The matcher admits the widths above the pair body's only where the
    # single-tile body's cooperative pair hosts the walk.)
    if not flash_head_dims_supported(match.head_dim, match.head_dim_v):
        return False
    state.flash.score_plan = match.plan
    state.flash.block_ids = list(match.loop_block_ids)
    return True


def _detect_attention_mma_loop(
    fn: DeviceFunction,
    block_ids: list[int],
    *,
    config: Config,
) -> bool:
    """True when the tile_n loop is a fused tcgen05 flash-attention body.

    Gated behind ``HELION_CUTE_FLASH`` and the validated config envelope
    (tile_b block = 1, mma_tiler 128x128, head_dim in {64, 128}, fp16/bf16) so the
    default scalar-fallback path is unchanged while the path is incomplete.
    """
    if not _attention_flash_gate_enabled() or not _attention_flash_supported():
        return False
    from ..compile_environment import CompileEnvironment
    from ..host_function import HostFunction

    if CompileEnvironment.current().config_spec.cute_attention_generic_fallback_enabled:
        return False
    if not root_grid_origin_is_canonical(HostFunction.current().device_ir):
        return False
    shape = _attention_loop_shape(fn, block_ids, config=config)
    if shape is None:
        # The FlexAttention envelope (3-axis grid, BlockMask list walks).
        if _detect_flex_attention_loop(fn, block_ids, config=config):
            return True
        # Softmax-free (gated) attention over jagged rows: same tcgen05 body
        # family, selected by the same config envelope (128-row tiles).
        from .cute_flash_gated import detect_gated_attention_loop

        gated = detect_gated_attention_loop(fn, block_ids, config=config)
        if gated is None:
            return False
        fn.cute_state.flash.gated_match = gated
        return True
    device_ir = HostFunction.current().device_ir
    root_block_ids = device_ir.grid_block_ids[0]
    bm, bn, score_plan = shape
    from .cute_flash import flash_attention_graph_lse_plan_valid

    if not flash_attention_graph_lse_plan_valid(
        fn,
        root_block_ids=root_block_ids,
        kv_block_id=block_ids[0],
        score_plan=score_plan,
    ):
        return False
    bk = score_plan.head_dim
    # Validated envelope mirrors the spike: 128x128 mma_tiler and one of the
    # fused head-dim pairs (64/64, 128/128, 192/128).
    if bm != 128 or bn != 128:
        return False
    if not flash_head_dims_supported(bk, score_plan.value_head_dim):
        return False
    if score_plan.asymmetric_head_dims:
        # Only the FA4 topology carries the pair: two 128-row query tiles per
        # CTA, so the sequence has to be a multiple of 256.
        env = CompileEnvironment.current()
        kv_seq = env.block_sizes[block_ids[0]].size
        if not isinstance(kv_seq, int) or kv_seq % 256 != 0:
            return False
        if score_plan.requires_ws_overlap:
            return False
    fn.cute_state.flash.score_plan = score_plan
    return True


def _is_mma_candidate_loop(
    fn: DeviceFunction,
    block_ids: list[int],
    *,
    block_sizes: Sequence[int | torch.SymInt],
    num_threads_config: Sequence[int],
    grid_ids: set[int],
) -> bool:
    if not any(bid not in grid_ids for bid in block_ids):
        return False
    resolved_threads: list[int] = [
        num_threads
        if num_threads > 0
        else int(block_size)
        if isinstance(block_size, int)
        else 0
        for block_size, num_threads in zip(block_sizes, num_threads_config, strict=True)
    ]
    return _detect_mma_loop(
        fn,
        block_ids,
        block_sizes=block_sizes,
        num_threads_config=resolved_threads,
    )


def _loop_may_use_mma(
    fn: DeviceFunction,
    block_ids: list[int],
) -> bool:
    """Whether the device loop over ``block_ids`` (nested for-loops included)
    has a matmul the MMA lowering admits."""
    from ..device_ir import iter_loop_graph_nodes
    from .cute_mma import _tcgen05_operand_prologue_planned
    from .cute_mma import _tcgen05_side_k_reduction_planned
    from .cute_mma import analyze_cute_mma_node

    for node in iter_loop_graph_nodes(fn, block_ids):
        candidate = analyze_cute_mma_node(node, graphs=fn.codegen.codegen_graphs)
        if (
            candidate is not None
            and not candidate.requires_scalar_fallback
            and (candidate.with_acc or candidate.is_dot)
        ):
            if not _padded_operand_mma_admitted(fn, candidate):
                continue
            if (
                candidate.operands.prologue is not None
                or candidate.side_k_reduction is not None
            ):
                bm = fn.resolved_block_size(candidate.operands.m_block_id)
                bn = fn.resolved_block_size(candidate.operands.n_block_id)
                bk = fn.resolved_block_size(candidate.operands.k_block_id)
                if not (
                    isinstance(bm, int) and isinstance(bn, int) and isinstance(bk, int)
                ):
                    continue
                if (
                    candidate.operands.prologue is not None
                    and not _tcgen05_operand_prologue_planned(
                        fn, candidate, bm=bm, bn=bn, bk=bk
                    )
                ):
                    continue
                if (
                    candidate.side_k_reduction is not None
                    and not _tcgen05_side_k_reduction_planned(
                        fn, candidate, bm=bm, bn=bn, bk=bk
                    )
                ):
                    continue
            return True
    return False


def _kernel_has_specialized_mma_path(
    fn: DeviceFunction,
    *,
    config: Config,
) -> bool:
    from ..compile_environment import CompileEnvironment
    from ..device_ir import ForLoopGraphInfo
    from ..host_function import HostFunction

    env = CompileEnvironment.current()
    grid_ids = {
        bid for ids in HostFunction.current().device_ir.grid_block_ids for bid in ids
    }
    seen_block_ids: set[tuple[int, ...]] = set()
    for graph_info in fn.codegen.codegen_graphs:
        if not isinstance(graph_info, ForLoopGraphInfo):
            continue
        block_ids = tuple(graph_info.block_ids)
        if block_ids in seen_block_ids or not any(
            bid not in grid_ids for bid in block_ids
        ):
            continue
        seen_block_ids.add(block_ids)
        block_sizes: list[int | torch.SymInt] = []
        for bid in block_ids:
            size = env.block_sizes[bid].from_config(config)
            if not isinstance(size, (int, torch.SymInt)):
                break
            block_sizes.append(size)
        else:
            if _detect_specialized_mma_loop(
                fn,
                list(block_ids),
                block_sizes=block_sizes,
                config=config,
            ):
                return True
    return False


def _loop_contains_atomic(
    fn: DeviceFunction,
    block_ids: list[int],
) -> bool:
    """Whether the device loop over ``block_ids`` (nested for-loops included)
    calls an ``hl.atomic_*`` op."""
    from ...language.atomic_ops import ATOMIC_OPS as atomic_targets
    from ..device_ir import iter_loop_graph_nodes

    return any(
        node.op == "call_function" and node.target in atomic_targets
        for node in iter_loop_graph_nodes(fn, block_ids)
    )


# Leave broad headroom below the G1 sweep's 3600s subprocess timeout: budget
# checks happen between inline CuTe compile/benchmark units, then the selected
# config still has to compile, pass correctness, and run the final benchmark.
_CUTE_DEFAULT_AUTOTUNE_BUDGET_SECONDS = 600


class CuteBackend(Backend):
    """CuTe DSL (CUTLASS Python DSL) code generation backend.

    One method per ``Backend`` hook this backend overrides; the bodies
    forward to the modules named in the module docstring.  A decision that
    depends on this backend belongs here or behind a hook with a no-op
    default in ``Backend``, never behind a backend-name comparison in core.
    """

    _pre_inductor_squeeze = True
    widens_for_created_tensors = True
    lowers_symbolic_scales = True

    @classmethod
    def default_defends_final_selection(cls) -> bool:
        """A promoted default's kernel runs the final selection's rounds
        where it is a live finalist (the search's rule says which finalist
        stands for it, and what it does not reach:
        ``PopulationBasedSearch._stands_for_defending_default``). The CuTe
        seed lists are long, the pattern and LFBO searches pin every seed,
        and only the best pinned seed of the screen's single window goes on
        to the rounds. A kernel timed between event nodes reads on the
        device timer's grid in that window, so the default can be cut there
        and never be compared with the config the search returns."""
        return True

    @classmethod
    def names_releasing_twins(cls, config_spec: ConfigSpec) -> bool:
        """Where the search flips ``cute_pdl`` (``pdl_searched``)."""
        from .autotune.flash_surface import pdl_searched

        return pdl_searched(config_spec)

    @classmethod
    def releasing_twin(cls, config: Config, config_spec: ConfigSpec) -> Config | None:
        """``config`` with ``cute_pdl`` on, where the search flips the knob
        (``pdl_searched``) and ``config`` leaves it off, at the release
        placement ``auto`` (``CUTE_PDL_RELEASE_DEFAULT``; an inert placement
        the knob-off config names, such as ``none``, would release nothing),
        and with any inert ``cute_pdl_spread=True`` cleared to ``False`` so
        turning ``cute_pdl`` on does not unexpectedly inject a shared-memory
        occupancy pad.  ``auto`` releases a kernel without its own wait and
        release at entry or from its last wave (``finalist_preference`` reads
        which off the rendered module)."""
        if config.config.get("cute_pdl") is True or not cls.names_releasing_twins(
            config_spec
        ):
            return None
        overrides: dict[str, object] = {
            "cute_pdl": True,
            "cute_pdl_release": CUTE_PDL_RELEASE_DEFAULT,
        }
        # ``cute_pdl_spread`` is inert while ``cute_pdl`` is off; a knob-off
        # config may carry ``cute_pdl_spread=True`` by chance, which would
        # suddenly inject a shared-memory occupancy pad once ``cute_pdl`` turns
        # on and distort the twin's timing.
        if config.config.get(CUTE_PDL_SPREAD_KEY):
            overrides[CUTE_PDL_SPREAD_KEY] = False
        return type(config).from_dict({**config.config, **overrides})

    @classmethod
    def finalist_preference(cls, config: Config, source: Callable[[], str]) -> int:
        """A kernel that renders the generic early release of its programmatic
        dependents (``cute_pdl`` on the generic path, released at entry or
        from the last wave) ranks ahead of one that does not, among finalists
        the autotuner's final verification cannot tell apart, and one that
        also pads its shared memory to one wave's density
        (``cute_pdl_spread``, ``spread_rendered``) ranks ahead of both: an
        early launch of it never packs its CTAs onto the SMs its primary
        left idle, while its isolated timing reads the pad as a tie.

        The knob's own cost or gain is invisible to the kernel's isolated
        timing whenever a plain launch separates its back-to-back calls (the
        zero fill of an output: the calls are then not dependents of each
        other), while the kernel's successor in the real call sequence
        launches 0.3-1 us earlier behind a releasing primary (mamba2_ssd
        backward: dqkg alone reads 3.65 us with the knob on or off; the
        sequence reads 10.3 us per call with it on against 11.2 off).

        Whether a config renders that release is read off its generated
        module (``generic_release_rendered``), not off its keys: the tcgen05,
        warp-MMA, collective and block-scaled families own their wait and
        release (``passes.pdl.pdl_applies``; the tcgen05 kernels
        take the ``entry`` placement after their own waits,
        ``passes.pdl._tcgen05_early_pdl_release``), and on them every
        config ranks alike: their back-to-back timing sees the knob, and a
        ranking by the release there would break ties between unrelated
        knobs (matmul backward s2: a clc-persistent finalist 0.5% behind in
        the autotuner's regime, 7% behind in the catalogue's).  The proved
        paired attention kernel waits at entry like the generic path; where
        its body owns the release (the loader's tail on a one-wave launch,
        ``loader_tail_release_rendered``) it ranks with the generic early
        release, which the same config renders past one wave.  A config
        without the knob ranks 2, and is rendered only for the store policy
        below.  So does a config that releases ahead of its wait
        (``cute_pdl_release="launch"``): only a search timed in back-to-back
        cycles of its sequence sees what that release changes, a gain behind
        a large kernel or a cascade of parked CTAs behind a chain of small
        ones, and there it wins outright when it gains; a search that cannot
        tell it apart from a release after the wait keeps the latter.

        Behind all of these come the kernels that flush a packet with the
        streaming store policy (``cute_store_policy='streaming'``,
        ``st.global.cs``): three ranks back, so the ranks 0 to 2 are those of
        kernels that store with the default policy.  The policy marks the
        output's lines evict-first at L1 and L2.  The kernel's own isolated
        timing reads that as a tie wherever the output displaces nothing the
        kernel reads again, and the next kernel of the real call sequence
        pays for it when it reads that output, which a default store would
        have left in L2.  A displaced output costs its reader in proportion
        to its size and a missed early launch at most one launch overlap,
        so the store ranks before the release.  Whether a config flushes
        such a packet is read off its module as well
        (``streaming_store_rendered``): on scalar stores, narrower packets
        and staged stores the policy renders nothing.  A config with the
        default policy is never rendered for it.  The paired attention body
        flushes no packet and comes under the rule all the same: it stores
        the elements of its O output itself, with the streaming operator of
        its own template (``_paged_attention_io.store_output_rows``), and
        the same reader knows that kernel by the policy its call of the body
        names. Ragged-K grouped GEMM also follows the rule when its
        embedded TMA output copy requests L2 evict-first.

        The direction is fixed, so this is a tie break with a bounded loss
        and not a claim that default stores are faster: it acts only
        between finalists the selection's windows read within the
        tolerance, where a kernel gives up at most that share of its own
        time.
        """
        streaming = config.config.get("cute_store_policy") == "streaming"
        releasing = config.config.get("cute_pdl") is True
        if not streaming and not releasing:
            return 2
        rendered = source()
        rank = 2
        if releasing and config.config.get("cute_pdl_release") != "launch":
            if generic_release_rendered(rendered):
                rank = 0 if spread_rendered(rendered) else 1
            elif loader_tail_release_rendered(rendered):
                rank = 1
        if streaming and streaming_store_rendered(rendered):
            rank += 3
        return rank

    def build_standalone_code(
        self,
        bound: BoundKernel[Any],
        import_lines: list[str],
        body_root: ast.Module,
    ) -> ast.Module:
        from .standalone import build_standalone_code

        return build_standalone_code(bound, import_lines, body_root)

    def check_export(self, bound: BoundKernel[Any], options: OutputCodeOptions) -> None:
        if options.jax_fn or options.allow_helion_deps:
            super().check_export(bound, options)
            return
        # The dependency-free module is built here (build_standalone_code),
        # not from a launcher the base class would ask for.
        from .standalone import check_standalone_export

        check_standalone_export(bound)

    def standalone_entry_args(
        self, bound: BoundKernel[Any], args: Sequence[object]
    ) -> tuple[object, ...]:
        """Callable arguments (score/mask mods) are compiled into the kernel,
        so the standalone entry point omits them (:func:`omitted_parameters`)."""
        from .standalone import omitted_parameters

        omitted = omitted_parameters(bound)
        return tuple(
            arg
            for name, arg in zip(bound.kernel.signature.parameters, args, strict=False)
            if name not in omitted
        )

    def collective_owns_tile(self, fn: DeviceFunction, block_id: int) -> bool:
        from ..compile_environment import CompileEnvironment
        from .grouped_row_union import physical_schedule
        from .grouped_row_union import schedule_supported
        from .tcgen05_config import facts

        env = CompileEnvironment.current()
        spec = env.config_spec._cute_tcgen05_config
        dense = facts._dense_aligned_n_plan(spec, fn.config.config)
        if (
            dense is not None
            and env.canonical_block_id(block_id) in dense.block_ids[:2]
        ):
            return (
                tuple(fn.resolved_block_size(axis) for axis in dense.block_ids)
                == dense.physical_tile
            )
        profile = physical_schedule(fn.config)
        axes = spec.matmul_block_ids
        return (
            profile is not None
            and facts.row_union_profile_supported(spec, profile.name)
            and axes is not None
            and env.canonical_block_id(block_id)
            in tuple(env.canonical_block_id(axis) for axis in axes[:2])
            and schedule_supported(fn.config, profile.source_tile)
            and tuple(fn.resolved_block_size(axis) for axis in axes)
            == profile.source_tile
        )

    def codegen_config(self, config: Config) -> Config:
        from ..compile_environment import CompileEnvironment
        from .pdl_ops import has_explicit_pdl

        if has_explicit_pdl():
            # Explicit markers own the launch and release placement. Project
            # away automatic PDL for every ordinary/specialized body renderer.
            config = type(config).from_dict({**config.config, "cute_pdl": False})
        return self._project_tiles(CompileEnvironment.current().config_spec, config)

    @staticmethod
    def _project_tiles(spec: ConfigSpec, config: Config) -> Config:
        from .tcgen05_config import facts

        state = spec.tcgen05
        return facts.project_dense_aligned_n_codegen(
            state, facts.project_row_union_codegen(state, config)
        )

    def output_block_sizes(
        self, spec: ConfigSpec, config: Config, indices: tuple[int, ...]
    ) -> tuple[list[int], dict[str, object]]:
        from .dense_aligned_n import SWAP_AB_KEY
        from .dense_aligned_n import TILE_N_KEY
        from .grouped_row_union import CONFIG_KEY
        from .grouped_row_union import SCHEDULE_KEY

        # A returned tensor sized with cdiv(n, block_n) uses the physical
        # width. At n=1024, a 256 block with tcgen05_tile_n=192 produces
        # six columns, while the unprojected block produces four.
        physical = self._project_tiles(spec, config)
        if all(physical.block_sizes[i] == config.block_sizes[i] for i in indices):
            return config.block_sizes, {}
        keys = (TILE_N_KEY, SWAP_AB_KEY, CONFIG_KEY, SCHEDULE_KEY)
        return physical.block_sizes, {k: config[k] for k in keys if k in config}

    def unpin_reference_tiles(
        self, spec: ConfigSpec, reference: Config
    ) -> list[Config]:
        from .tcgen05_config.knobs import CUTE_TCGEN05_OPTION_KEYS

        # Repair can turn block_n=64 back into block_n=256. Then
        # part = empty([m, cdiv(4096, block_n)])
        # has 16 columns where the candidate has 64. Recompute the MMA
        # schedule for the resized blocks, keeping the reference's other
        # settings, including user tunables.
        if not spec.tcgen05.search_enabled:
            return []
        values = {
            k: v
            for k, v in reference.config.items()
            if k not in CUTE_TCGEN05_OPTION_KEYS
        }
        # A tile of 256 rows takes two CTAs. For the column sums of x @ w,
        #     part = torch.empty([cdiv(7864, block_m), n])
        # one CTA goes back to 128 rows a tile and returns 62 rows, not 31.
        pair = values | {CLUSTER_M_KEY: 2}
        return [type(reference).from_dict(t) for t in (values, pair)]

    # Bump when config_value_priors() changes its candidate distribution.
    config_value_priors_version = 4
    pure_scalar_helpers = PURE_HELPERS

    @property
    def name(self) -> str:
        return "cute"

    def joins_factory_extents(self, host_function: HostFunction) -> bool:
        # The language modules import this one.
        from .serial_row_nest import serial_row_nest

        return serial_row_nest(host_function)

    @property
    def float_floor_division(self) -> FloorDivision:
        return FloorDivision.EAGER_CUDA

    @property
    def refuses_bool_power_by_loop_bool(self) -> bool:
        # The kernel bound, and the DSL did not compile its power of two
        # bools: the form never compiled here.
        return True

    def default_final_selection_regime(self) -> str | None:
        """Finalists are timed from the CUDA activity trace (``kernel``):
        CUDA events read tcgen05 GEMM finalists that differ by 2-3% alike
        (see ``benchmarking._do_bench_kernel_durations``).  That is the
        timer of the kernels an event step cannot resolve: a search whose
        best initial config reads at or above the bound of its timer choice
        (``autotune_short_kernel_below_us``, and no less than a replay
        batch's kernel time where it times its candidates in its own
        process) keeps the event timer for its candidates and ranks its
        finalists per call between CUDA events as well
        (``PopulationBasedSearch._events_rank_finalists``)."""
        return "kernel"

    @property
    def state(self) -> BackendState:
        return BackendState.BETA

    def device_recommendation(self, device: torch.device) -> str | None:
        if (
            device.type == "cuda"
            and torch.version.hip is None
            and _compat.target_device_capability(device) in ((10, 0), (10, 3))
        ):
            return (
                "For better performance on NVIDIA B200/B300 GPUs, set "
                "HELION_BACKEND=cute (or @helion.kernel(backend='cute')). "
                "The CuTe backend requires PyTorch built with CUDA 13 or later "
                "and Helion's CuTe dependencies; see "
                "https://helionlang.com/backends.html."
            )
        return None

    def reserved_device_names(self) -> frozenset[str]:
        # CuTe treats `_` as a write-only discard binding. Python host
        # locals can still supply values through a renamed device argument.
        return frozenset({"_"})

    @property
    def lowers_integer_powers(self) -> bool:
        return True

    @property
    def requires_proved_integer_powers(self) -> bool:
        return True

    def supports_intra_loop_barriers(self, *, in_divergent_control_flow: bool) -> bool:
        # A CuTe SIMT branch condition can vary per thread, and the
        # convergent ``sync_threads`` barrier deadlocks in a divergent
        # branch.
        return not in_divergent_control_flow

    @property
    def intra_loop_barriers_order_atomics(self) -> bool:
        # The thread-barrier pass (``lane_loops/barriers.py``) orders a load
        # after an atomic itself, and refuses a config that would need such a
        # barrier in a body a later pass rewrites; a barrier emitted before
        # the load would hide that refusal.
        return False

    @property
    def intra_loop_barriers_carry_iterations(self) -> bool:
        # The thread-barrier pass checks every access pair across consecutive
        # iterations too and closes the body where they meet
        # (``lane_loops/barriers.py``), with the lane loops' own refusals.  It
        # does not take an access through device pointers (``cute.make_ptr``)
        # to reach other storage, so the walk still carries such loops.
        return False

    @property
    def lowers_chunk_unbind(self) -> bool:
        return True

    @property
    def takes_stack_tensor_store_calls(self) -> bool:
        return True

    @property
    def masks_dots_after_planning(self) -> bool:
        return True

    @property
    def lowers_mask_select(self) -> bool:
        return True

    def specialize_phase_dispatch(
        self, owner: ForEachProgramID, body: list[ast.AST], first: int, stop: int
    ) -> list[ast.AST]:
        # The backend registry loads this module while CompileEnvironment
        # is still initializing; program_id needs that class at import time.
        from .phase_dispatch import specialize_phase_cases

        return specialize_phase_cases(owner, body, first, stop)

    def barrier_allows_pid_type(self, pid_type: str) -> bool:
        # Flat phases require independent ordered launches. An interleaved
        # persistent grid instead reassigns workers after each grid barrier.
        return pid_type in ("flat", "persistent_interleaved")

    def local_fetch_add_fake_shape(
        self, target: torch.Tensor, index: list[object]
    ) -> torch.Tensor | None:
        from ..host_function import HostFunction

        if (
            target not in HostFunction.current().tensor_to_origin
            and target.dtype == torch.int32
            and target.ndim == 1
            and len(index) == 1
            and isinstance(index[0], torch.Tensor)
        ):
            # Local fetch-add returns one old value per logical index.
            # Normalizing a concrete index extent to a padded reduction block
            # here changes the meaning of downstream views (for example, flip
            # reverses padding).
            return torch.empty_like(index[0], dtype=target.dtype)
        return None

    def transform_launch_grid(self, fn: DeviceFunction, grid_expr: ast.AST) -> ast.AST:
        from ..program_id import L2GroupingProgramIDs
        from ..program_id import XYZProgramIDs
        from .host_partial_sums import check_partial_sum_grid

        pid = fn.pid
        if isinstance(pid, L2GroupingProgramIDs):
            pid = pid.parent_strategy
        if isinstance(pid, XYZProgramIDs):
            validate_grid_yz(axis.static_num_pids() for axis in pid.pid_info[1:])

        if (
            fn.cute_state.tcgen05.program_id_divisor > 1
            and not fn.cute_state.tcgen05.split_k_applied
        ):
            raise exc.InvalidConfig(
                f"{TCGEN05_SPLIT_K_CONFIG_KEY} > 1 requires the flat one-CTA "
                "tcgen05 GEMM pipeline, which this kernel did not take"
            )
        tile_factor_val = fn.config.get(TCGEN05_TILE_FACTOR_CONFIG_KEY, 1)
        if (
            isinstance(tile_factor_val, int)
            and not isinstance(tile_factor_val, bool)
            and tile_factor_val > 1
            and not fn.cute_state.tcgen05.tile_factor_applied
        ):
            raise exc.BackendUnsupported(
                "cute",
                f"{TCGEN05_TILE_FACTOR_CONFIG_KEY} > 1 requires a tcgen05 staged "
                "or reduction-sink epilogue, which this config did not take",
            )
        if fn.cute_state.lanes.vertical_chain_grid_ctas is not None:
            return expr_from_string(
                f"({fn.cute_state.lanes.vertical_chain_grid_ctas},)"
            )
        grid_multiplier = fn.cute_state.lanes.launch_grid_multiplier
        item_group = fn.cute_state.lanes.attention_item_group
        if item_group != 1:
            assert item_group == 2 and grid_multiplier == 1
            assert isinstance(grid_expr, ast.Tuple) and len(grid_expr.elts) == 1
            grid_expr = expr_from_string(
                f"(({{grid}}[0]) // {item_group},)", grid=grid_expr
            )
            if fn.cute_state.lanes.attention_partition != "item":
                from .paged_attention_partition import partition_launch_grid

                grid_expr = partition_launch_grid(fn, grid_expr)
        if grid_multiplier != 1:
            # A fused body running one CTA per (grid index, lane).
            assert isinstance(grid_expr, ast.Tuple) and len(grid_expr.elts) == 1
            grid_expr = expr_from_string(
                f"(({{grid}}[0]) * {grid_multiplier},)", grid=grid_expr
            )
        simt_cluster_n = max(
            fn.cute_state.lanes.simt_cluster_n, fn.cute_state.lanes.grid_cluster_n
        )
        if simt_cluster_n > 1:
            # The cluster splits each row across ``cluster_n`` CTAs on a new
            # trailing grid dim.  Only a 1-D grid can host the cluster dim.
            if not (isinstance(grid_expr, ast.Tuple) and len(grid_expr.elts) == 1):
                raise self.unsupported("cute_cluster_n > 1 requires a 1-D launch grid")
            grid_expr = expr_from_string(
                f"(*{{grid}}, {simt_cluster_n})", grid=grid_expr
            )
        check_partial_sum_grid(fn, grid_expr)
        return grid_expr

    @property
    def supports_augmented_assign(self) -> bool:
        return False

    @property
    def folds_static_program_counts(self) -> bool:
        return True

    @property
    def relowered_memory_ops_take_new_slots(self) -> bool:
        # A load lowered again keeps its ``load_eviction_policies`` slot
        # (``memory_ops._cute_load_eviction_slot``).
        return False

    @property
    def reduction_loops_allow_non_power_of_two(self) -> bool:
        return True

    @property
    def reduction_loops_allow_full_extent(self) -> bool:
        return True

    @property
    def merges_reduction_dims(self) -> bool:
        return True

    @property
    def requires_merged_reduction_dims(self) -> bool:
        return True

    def defer_unmerged_reduction_chain(
        self, result: torch.fx.Node, source: torch.fx.Node, dims: tuple[int, ...]
    ) -> bool:
        from .full_reduction_owner import defer_full_logical_reduction
        from .tcgen05.row_reduction import defer_2d_tile_reduction_sink

        return defer_full_logical_reduction(
            result, source, dims
        ) or defer_2d_tile_reduction_sink(result, source, dims)

    @property
    def warns_fast_math_unused(self) -> bool:
        return True

    @property
    def controls_fp_contraction(self) -> bool:
        # libNVVM's -fma=0 (compile_options.config_compile_options) and the
        # fuse_fma gate (passes.pipeline._contracts_products).
        return True

    def fast_math_reaches_code(self) -> bool:
        # A kernel whose SM120 native plan is its only lowering
        # (ConfigSpec.cute_sm120_block_scaled_native_only) runs the native GEMM and
        # epilogue on every config, and fast_math reaches neither (the epilogue's
        # exp is the precise one; its division follows the launcher's division
        # option, cute_exact_division).
        from ..compile_environment import CompileEnvironment

        return not CompileEnvironment.current().config_spec.cute_sm120_block_scaled_native_only

    def fast_math_name(self, node: torch.fx.Node) -> str | None:
        # There is no float64 ex2.approx: a float64 exp is cute.math.exp under
        # fast_math too, and a float64 exp2 compiles to the same float64
        # polynomial with or without ``fastmath=True``
        # (``HelionCuteDSLOpOverrides.exp`` / ``exp2``).  ``div.approx.ftz``
        # is fp32's alone: a true division computed in another dtype keeps
        # its ``/`` (``HelionCuteDSLOpOverrides.truediv``, which reads
        # ``division_dtype`` too: ``x.div_(y)`` divides in the dtype its
        # operands promote to, not the dtype of ``x``).  The operations this
        # backend alone lowers to an approximate fp32 instruction under the
        # setting (``_CUTE_FAST_MATH_SENSITIVE_TARGETS``) count for the
        # 32-bit and 16-bit dtypes computed in fp32.
        from ..inductor_lowering import division_dtype
        from ..inductor_lowering import functional_target

        val = node.meta.get("val")
        dtype = val.dtype if isinstance(val, torch.Tensor) else None
        name = super().fast_math_name(node)
        if name is None:
            if dtype == torch.float64:
                return None
            return _CUTE_FAST_MATH_SENSITIVE_TARGETS.get(functional_target(node))
        if (name in ("exp", "exp2") and dtype == torch.float64) or (
            name == "fp32 division" and division_dtype(node) != torch.float32
        ):
            return None
        return name

    @property
    def supports_autotune_multi(self) -> bool:
        return True

    @property
    def supports_eager_prepared_call(self) -> bool:
        return True

    @property
    def binds_inductor_call_facts(self) -> bool:
        # The layout proofs read base residues, the dispatch guards and the
        # traced strides (``keyed_hint``, ``traced_strides_hold``).
        return True

    @property
    def isolates_unaligned_lowering_binds(self) -> bool:
        # Unaligned lowering examples skip runtime-only bound-base staging
        # so they match Dynamo capture without polluting eager cache entries.
        return True

    def render_checked_static_aot(
        self,
        bound: BoundKernel[Any],
        config: Config,
        render: Callable[[Config], ast.Module],
    ) -> ast.Module | None:
        from .host_values import render_checked_static_worklist

        return render_checked_static_worklist(bound, config, render)

    @classmethod
    def aot_runtime_imports(
        cls,
    ) -> tuple[str, tuple[str, ...], tuple[str, ...]] | None:
        # CompileEnvironment loads the backend registry before host_values can import it.
        from .host_values import STATIC_AOT_GUARD_IMPORT

        backend = cls()
        imports = backend.library_imports
        launcher = imports.get(backend.default_launcher_name)
        if launcher is None:
            return None
        helpers = [
            PROLOGUE_RUNTIME_IMPORT,
            ALTERNATE_PROLOGUE_IMPORT,
            STATIC_AOT_GUARD_IMPORT,
        ]
        # The grouped worklist's allocation class, and the atom by which the
        # last CTA of a flat grid's split-K exchange writes the reduced
        # total back into TMEM.
        for name in ("_cute_select_small_alloc_class", "_cute_tmem_store_atom"):
            if helper := imports.get(name):
                helpers.append(helper)
        return launcher, tuple(HALF_ATOMIC_IMPORTS.values()), tuple(helpers)

    @property
    def reads_aot_export_facts(self) -> bool:
        # The packets of a load under an ``extra_mask`` read the guard facts
        # (``cute_tensor_is_empty``), the lowerings of one-byte rows read
        # the bundle's flag (``ConfigSpec.unversioned_aot_code``), and the
        # plans that a held bind adds read the facts of a call
        # (``CompileEnvironment.per_call_facts_enforced``).
        return True

    @property
    def pads_small_matmul_dims(self) -> bool:
        # The ordinary lowerings read and write exactly the extent (a tile
        # past a small M / N is declined or mis-folded, not masked), so the
        # frontend keeps every matmul dim's search ceiling at the extent.
        # The one lowering that runs a padded tile -- the ``cute_mma_dag``
        # warp mode over a ragged root axis (a 16-row MMA atom over M < 16:
        # zero-filled operand rows, zero side loads, guarded stores) --
        # raises that block's ceiling to its atom from its own facts
        # registration (``mma_dag_ragged_ceilings``).
        return False

    @property
    def dynamo_captures_kernel_launch(self) -> bool:
        return False

    @property
    def drops_unread_scratch_arguments(self) -> bool:
        # A late pass may leave a scratch tensor unread (its loads forwarded,
        # its stores dropped); the launcher's keywords hold no positions into
        # its arguments, and the wrapper plans' argument positions are
        # resolved after the drop (``finalize_host_statements`` runs after
        # ``drop_unused_scratch_arguments``).
        return True

    def validate_environment(self) -> None:
        from .cutedsl_compat import check_cute_backend_requirements

        check_cute_backend_requirements()

    def rng_streams(self) -> tuple[str, ...]:
        return ("auto", "word0", "philox4")

    def config_value_priors(self, config_spec: ConfigSpec) -> dict[str, ValuePrior]:
        """Bias the random half of the initial population toward the config
        family that performs well on Blackwell tcgen05 kernels.

        This encodes, as a distribution, what the backend's former hardcoded
        per-shape seed configs all converged on: a 2-CTA, TMA-fed,
        role-local-monolithic, static-persistent, tvm-ffi launch with deep AB
        staging and a 4-warp epilogue. Keys a given kernel does not expose
        (e.g. the ``tcgen05_*`` keys on a pointwise/reduction kernel) are
        ignored, and values a fragment cannot represent are dropped, so the
        priors are safe for any cute kernel -- a non-matmul kernel just picks up
        the generic biases (TMA indexing, 8 warps) on whichever keys it has.
        """
        from ...autotuner.config_priors import weighted_choice
        from .strategies import TCGEN05_PERSISTENCE_MODEL_CONFIG_KEY
        from .strategies import TCGEN05_STRATEGY_CONFIG_KEY
        from .strategies import Tcgen05PersistenceModel
        from .strategies import Tcgen05Strategy
        from .tcgen05_constants import TCGEN05_TWO_CTA_SEED_PID_TYPE

        async_store_policy_weights: dict[object, float] = {"default": 1.0}
        if (
            config_spec is not None
            and config_spec.cute_l2_evict_last_store_policy_supported
        ):
            async_store_policy_weights = {"l2_evict_last": 4.0, "default": 1.0}

        priors: dict[str, ValuePrior] = {
            # Generic knobs shared by every cute kernel.
            "num_warps": weighted_choice({8: 4.0, 4: 2.0, 16: 1.0}),
            "num_stages": weighted_choice({4: 3.0, 3: 2.0, 2: 1.0}),
            "indexing": weighted_choice(
                {"tensor_descriptor": 4.0, "pointer": 1.0, "block_ptr": 1.0}
            ),
            "pid_type": weighted_choice(
                {
                    TCGEN05_TWO_CTA_SEED_PID_TYPE: 3.0,
                    "flat": 1.0,
                    "persistent_blocked": 1.0,
                }
            ),
            # In-place vector state updates: the five-stage/two-row schedule
            # is the measured B256 winner. Disabled remains represented so
            # small grids can avoid the shared-memory occupancy cost.
            "cute_async_load_stages": weighted_choice({5: 4.0, 0: 2.0, 4: 1.0, 3: 1.0}),
            "cute_async_load_lookahead": weighted_choice({4: 4.0, 3: 1.0, 2: 1.0}),
            "cute_async_load_group_rows": weighted_choice({2: 4.0, 4: 1.0}),
            "cute_async_load_cache": weighted_choice({"cg": 4.0, "ca": 1.0}),
            "cute_async_store_policy": weighted_choice(async_store_policy_weights),
            "cute_store_policy": weighted_choice(async_store_policy_weights),
            # The exact division forms are bitwise identical; the redo form
            # is the measured row-kernel winner, the plain form covers
            # kernels at the register cap (see hoist_loop_invariant_recip).
            "cute_exact_div_form": weighted_choice({"redo": 3.0, "plain": 1.0}),
            "cute_bf16x2_recurrence": weighted_choice({True: 4.0, False: 1.0}),
            "cute_proven_bounds": weighted_choice({False: 4.0, True: 1.0}),
            # Values are the same either way; it pays where a mask turns
            # rows off, which a seed of such a launch names.
            "cute_masked_packets": weighted_choice({False: 4.0, True: 1.0}),
            # tcgen05 / 2-CTA matmul knobs (absent on non-matmul kernels).
            "tcgen05_cluster_m": weighted_choice({2: 3.0, 1: 1.0}),
            "tcgen05_ab_stages": weighted_choice(
                {3: 3.0, 4: 2.0, 5: 1.0, 6: 1.0, 2: 1.0}
            ),
            "tcgen05_acc_stages": weighted_choice({2: 4.0, 1: 1.0}),
            "tcgen05_c_stages": weighted_choice({2: 3.0, 4: 2.0, 1: 1.0}),
            "tcgen05_num_epi_warps": weighted_choice({4: 3.0, 2: 1.0, 8: 1.0}),
            TCGEN05_STRATEGY_CONFIG_KEY: weighted_choice(
                {
                    Tcgen05Strategy.ROLE_LOCAL_MONOLITHIC.value: 3.0,
                    Tcgen05Strategy.ROLE_LOCAL_WITH_SCHEDULER.value: 1.0,
                }
            ),
            TCGEN05_PERSISTENCE_MODEL_CONFIG_KEY: weighted_choice(
                {
                    Tcgen05PersistenceModel.STATIC_PERSISTENT.value: 3.0,
                    Tcgen05PersistenceModel.CLC_PERSISTENT.value: 1.0,
                }
            ),
            TCGEN05_TVM_FFI_LAUNCH_CONFIG_KEY: weighted_choice({True: 3.0, False: 1.0}),
            # An operand's L2 policy pays where the launch reads it as a
            # stream, which the seeds name; elsewhere most draws keep the
            # plain loads the other knobs were measured with.
            **dict.fromkeys(
                TCGEN05_L2_POLICY_CONFIG_KEYS,
                weighted_choice(
                    {TCGEN05_L2_POLICY_NONE: 4.0, TCGEN05_L2_POLICY_EVICT_FIRST: 1.0}
                ),
            ),
            # A ring per operand pays where one operand's whole tile then
            # rides in flight, which the seeds name; most draws keep the one
            # ring the other knobs were measured with.
            TCGEN05_AB_RING_SHIFT_CONFIG_KEY: weighted_choice(
                {
                    shift: 6.0 if shift == 0 else 1.0
                    for shift in TCGEN05_AB_RING_SHIFT_SEARCH_CHOICES
                }
            ),
        }
        if config_spec is not None and config_spec.cute_register_subblocks is not None:
            # The register sub-block family is admitted: keep the random
            # half of the population mostly in-family.
            priors["cute_register_subblocks"] = weighted_choice({"on": 3.0, "off": 1.0})
        if config_spec is not None and config_spec.cute_mma_dag is not None:
            # The warp-MMA recurrence owner is admitted: keep the random half
            # of the population mostly in-family (tensor-memory mode first
            # where the kernel admits it).
            facts = config_spec.cute_mma_dag_facts
            if facts is not None and facts.tcgen05 is not None:
                priors["cute_mma_dag"] = weighted_choice(
                    {"tcgen05": 4.0, "warp": 2.0, "off": 1.0}
                )
            else:
                priors["cute_mma_dag"] = weighted_choice({"warp": 4.0, "off": 1.0})
        return priors

    def refuses_cached_config(self, spec: ConfigSpec, config: Config) -> bool:
        # CuTe's options change with its design: a winner that an earlier
        # version saved and this one refuses is a cache miss, which is tuned
        # again, rather than a config that fails every call.
        try:
            spec.normalized_config(config)
        except exc.InvalidConfig:
            return True
        return False

    def can_reuse_autotune_result(self, spec: ConfigSpec, config: Config) -> bool:
        from .autotune.config_keys import GRID_INIT_KEY
        from .cooperative_grid_init import grid_init_schedule
        from .cooperative_grid_ptx import grid_sync_asm

        value = config.get(GRID_INIT_KEY, False)
        if value is False:
            return True
        if value is not True:
            return False
        cap = spec.target_device_capability
        if cap is None or not grid_init_schedule(spec, config.config):
            return False
        try:
            spec.normalized_config(config)
            return grid_sync_asm(cap) is not None
        except exc.InvalidConfig:
            return False

    def standalone_config(
        self, spec: ConfigSpec, config: Config, *, stored: bool = False
    ) -> Config:
        from .autotune.config_keys import GRID_INIT_KEY
        from .cooperative_grid_init import grid_init_requested
        from .cooperative_grid_init import grid_software_carrier

        if not grid_init_requested(config):
            return config
        # Standalone source is deployed separately from the machine that
        # exports it. Its counter must not require that machine's NVRTC leaf.
        if not stored and not grid_software_carrier(spec, config.config):
            raise exc.InvalidConfig(
                "Private grid initialization needs a cooperative barrier schedule"
            )
        carrier = config.config.copy()
        carrier.pop(GRID_INIT_KEY)
        if stored and spec.cute_dependent_phase_launches:
            from .materialized_fission_codegen import project_flat_stage_pid

            # A private grid schedule can only have used the barrier policy.
            # A separate ordered launch no longer has that config field.
            for key in ("cross_loop_pipeline", "cross_loop_schedule"):
                if key in carrier and carrier.pop(key) != "barrier":
                    raise exc.InvalidConfig(
                        "A stored private grid schedule requires the barrier policy"
                    )
            # Validate the original resident-only choices before projecting
            # them away, and retain the other tuned math and layout fields.
            ordered = spec.normalized_config(carrier)
            project_flat_stage_pid(ordered)
            for key in ("cute_pdl", "tcgen05_materialized_pdl"):
                if ordered.get(key) is True:
                    ordered.config[key] = False
            return spec.normalized_config(ordered)
        # This is also a public explicit config: do not repair unrelated errors.
        normalized = spec.normalized_config(carrier)
        # A selected contraction schedule can split phases and normalize an
        # explicitly persistent PID to flat. It has no grid join to preserve.
        if not stored and not grid_software_carrier(spec, normalized.config):
            raise exc.InvalidConfig(
                "Private grid initialization needs a normalized cooperative barrier schedule"
            )
        return normalized

    def validate_aot_bundle_config(self, config: Mapping[str, object]) -> None:
        from .cooperative_grid_init import grid_init_requested

        if grid_init_requested(config):
            raise exc.InvalidConfig(
                "An unversioned AOT standalone bundle cannot export private grid initialization; "
                "bind the desired shape with static_shapes=True, then use "
                "bound.to_code(config, options=OutputCodeOptions(allow_helion_deps=False)) "
                "for the portable program of one binding"
            )
        if config.get("cross_loop_pipeline") == "companion":
            # The bundle's standalone module asks no call which of its
            # tensors share memory, and the join is refused there
            # (``companion_pipeline.generate_companion_pipeline``).
            raise exc.InvalidConfig(
                "An unversioned AOT standalone bundle cannot export the companion "
                'pipeline (cross_loop_pipeline="companion"): its standalone module '
                "does not ask a call which of its tensors share memory; use "
                'cross_loop_pipeline="barrier"'
            )

    def aot_fallback_config(self, spec: ConfigSpec, config: Config) -> Config:
        from .cooperative_grid_init import grid_init_requested

        # A config with the knob spelled False (as search configs spell it)
        # requests nothing of it, and takes the default like one without it.
        if grid_init_requested(config):
            # A stored slot can normalize its geometry for this binding;
            # unrelated validation failures must still surface to the caller.
            return self.standalone_config(spec, config, stored=True)
        return super().aot_fallback_config(spec, config)

    def autotune_config_is_viable(
        self, config_spec: ConfigSpec, config: Config
    ) -> bool:
        from .autotune.config_keys import GRID_INIT_KEY
        from .cooperative_grid_init import grid_init_schedule
        from .cute_mma_dag import AXIS_LEAD
        from .cute_mma_dag import AXIS_LOOP
        from .cute_mma_dag import AXIS_ROOT
        from .cute_mma_dag import MMA_DAG_ATTENTION_PASS_WARPS
        from .cute_mma_dag import MMA_DAG_AUX_KEY
        from .cute_mma_dag import MMA_DAG_AUX_REGISTER
        from .cute_mma_dag import MMA_DAG_CHAIN_GROUPS_KEY
        from .cute_mma_dag import MMA_DAG_CLUSTER_KEY
        from .cute_mma_dag import MMA_DAG_DERIVED_EXCHANGE
        from .cute_mma_dag import MMA_DAG_DERIVED_KEY
        from .cute_mma_dag import MMA_DAG_EPILOGUE_KEY
        from .cute_mma_dag import MMA_DAG_EPILOGUE_ROW
        from .cute_mma_dag import MMA_DAG_KEY
        from .cute_mma_dag import MMA_DAG_LOOKAHEAD_KEY
        from .cute_mma_dag import MMA_DAG_LOOKAHEAD_OFF
        from .cute_mma_dag import MMA_DAG_PASS_WARPS_KEY
        from .cute_mma_dag import MMA_DAG_PASS_WARPS_OFF
        from .cute_mma_dag import MMA_DAG_SPLIT_CLUSTER
        from .cute_mma_dag import MMA_DAG_SPLIT_KEY
        from .cute_mma_dag import MMA_DAG_SPLIT_PAIR
        from .cute_mma_dag import MMA_DAG_TCGEN05
        from .cute_mma_dag import MMA_DAG_WARP
        from .cute_mma_dag import apply_mma_dag_cluster
        from .cute_mma_dag import mma_dag_config_reason
        from .paged_attention_config import paged_attention_config_reason
        from .pdl_ops import config_conflicts_with_required_owner

        if config.get(GRID_INIT_KEY) and not grid_init_schedule(
            config_spec, config.config
        ):
            return False

        if config_conflicts_with_required_owner(config_spec, config):
            return False
        facts = config_spec.cute_mma_dag_facts
        mode = config.config.get(MMA_DAG_KEY)
        if facts is None or mode not in (MMA_DAG_WARP, MMA_DAG_TCGEN05):
            return True
        # Pre-screen the register / shared-memory budget of the warp-MMA
        # dataflow owner (``normalize`` repairs or refuses the same configs)
        # under the config's own routes and layouts: the split epilogue
        # admits the 128-column tensor-memory tiles the row layout's budget
        # refuses (the indexer's 128 x 128 split at (512, 4096) screened
        # under the row layout never reached a benchmark), the lookahead
        # schedule doubles the dot slot, the pass route sizes the chains'
        # tiles.
        block_sizes = config.config.get("block_sizes")
        if not isinstance(block_sizes, list):
            return True
        # Fixed blocks (a lead tile of one row) have no config slot: the
        # facts resolve them without a lookup.
        tunable = config_spec.block_sizes.valid_block_ids()
        sizes: dict[int, object] = {}
        for axis in facts.axes:
            if axis.kind not in (AXIS_ROOT, AXIS_LOOP, AXIS_LEAD):
                continue
            if axis.block_id not in tunable:
                if axis.kind == AXIS_LEAD:
                    # A lead fixed to one row by the kernel (``block_size=1``).
                    sizes[axis.block_id] = 1
                continue
            try:
                sizes[axis.block_id] = block_sizes[
                    config_spec.block_sizes.block_id_to_index(axis.block_id)
                ]
            except (KeyError, IndexError):
                return True
        for block_id in facts.configured_blocks:
            # The blocks the configured rdims are multiples of.
            try:
                sizes[block_id] = block_sizes[
                    config_spec.block_sizes.block_id_to_index(block_id)
                ]
            except (KeyError, IndexError):
                return True
        if (
            apply_mma_dag_cluster(
                facts,
                sizes,
                config.config.get(MMA_DAG_CLUSTER_KEY, 1),
                config.config.get(MMA_DAG_SPLIT_KEY, MMA_DAG_SPLIT_CLUSTER),
            )
            is not None
        ):
            return False
        if (
            config.config.get(MMA_DAG_PASS_WARPS_KEY) in MMA_DAG_ATTENTION_PASS_WARPS
            and paged_attention_config_reason(
                facts, sizes, config.config, before_inert_globals=True
            )
            is not None
        ):
            return False
        return (
            mma_dag_config_reason(
                facts,
                sizes,
                config.config.get("cute_mma_dag_warps"),
                config.config.get("cute_mma_dag_stages"),
                cast("str", mode),
                cast(
                    "str",
                    config.config.get(MMA_DAG_DERIVED_KEY, MMA_DAG_DERIVED_EXCHANGE),
                ),
                epilogue=cast(
                    "str", config.config.get(MMA_DAG_EPILOGUE_KEY, MMA_DAG_EPILOGUE_ROW)
                ),
                lookahead=cast(
                    "str",
                    config.config.get(MMA_DAG_LOOKAHEAD_KEY, MMA_DAG_LOOKAHEAD_OFF),
                ),
                aux=cast(
                    "str",
                    config.config.get(MMA_DAG_AUX_KEY, MMA_DAG_AUX_REGISTER),
                ),
                pass_warps=(
                    cast("str", config.config[MMA_DAG_PASS_WARPS_KEY])
                    if config.config.get(MMA_DAG_PASS_WARPS_KEY)
                    in MMA_DAG_ATTENTION_PASS_WARPS
                    else MMA_DAG_PASS_WARPS_OFF
                ),
                chain_groups=cast(
                    "int", config.config.get(MMA_DAG_CHAIN_GROUPS_KEY, 1)
                ),
                # (The pair split's ring slots are smaller than the one-CTA
                # grid's: its deeper rings fit only under its own layout.)
                pair=config.config.get(MMA_DAG_SPLIT_KEY) == MMA_DAG_SPLIT_PAIR
                and config.config.get(MMA_DAG_CLUSTER_KEY, 1) != 1,
            )
            is None
        )

    def codegen_node(self, interp: GraphInterpreter, node: torch.fx.Node) -> object:
        if CUTE_MASK_COLUMN_VALUES in node.meta:
            from .table_column_masks import capture_pointwise

            capture_pointwise(interp, node)
        return NotImplemented

    @property
    def lowers_device_assertions(self) -> bool:
        return True

    def pre_inductor_lowering(self, node: torch.fx.Node) -> Lowering | None:
        from ..aten_lowering import sort_lowering
        from ..inductor_lowering_extra import float_power_by_a_scalar_of_both_arms
        from .aten_lowering import NumericExtremumLowering
        from .scalar_fragment_assertion import ScalarFragmentAssertionLowering
        from .static_indexing import StaticIndexLowering
        from .static_indexing import static_tensor_index
        from .uniform_comparison import UniformComparisonLowering
        from .uniform_comparison import match_uniform_float_gt

        if node.target is torch.ops.aten._assert_async.msg:
            # This impure FX node returns None, not a value for Inductor.
            return ScalarFragmentAssertionLowering(node)
        if node.target is torch.ops.aten.sort.stable:
            # CuTe's rank/fragment sorting already breaks ties by input index.
            return sort_lowering
        if node.target is torch.ops.aten.ldexp.Tensor:
            # The backend has no ``ldexp`` (a float ``x`` with an integer
            # ``n`` raised an internal error).  With a float ``n`` or an
            # integer ``x`` Inductor lowers the op as ``x * 2.0 ** n``, the
            # power of a float ``n`` in the dtype of ``x``, where eager
            # computes it in the dtype of ``n``: that did not compile, since
            # the DSL has no ``**`` for the number base, and the backend's
            # ``pow`` (``CuteHandlerOpOverrides.pow``) would let it through.
            # The refusal names the product that is eager's, where there is
            # one (``ldexp_product``).
            x, n = (arg.meta["val"] for arg in node.args[:2])  # pyrefly: ignore [missing-attribute]
            product = ldexp_product(x, n)
            raise self.unsupported("torch.ldexp" + (f". {product}" if product else ""))
        if float_power_by_a_scalar_of_both_arms(node):
            # The DSL refused every read of such a name (a NameError of its
            # compile), a power or not, until the branch bound each arm's
            # number to a variable: no kernel of this backend had such a
            # power, and it would be the ``pow`` that stands for a root.
            # The backends that compiled the form keep their ``pow``.
            raise self.unsupported(
                "a float power by a scalar that both arms of a branch of the "
                "device loop assign (`if c: e = a` / `else: e = b`, then "
                "`x ** e`). PyTorch computes a power by 0.5 or -0.5 as a root, "
                "which differs from `pow` at -0.0 and -inf, and which exponent "
                "the name holds is known when the kernel runs. Compute the power "
                "in each arm (`y = x ** e` in both)"
            )
        if (lowering := super().pre_inductor_lowering(node)) is not None:
            return lowering
        if node.target in (torch.ops.aten.fmin.default, torch.ops.aten.fmax.default):
            return NumericExtremumLowering()
        if static_tensor_index(node) is not None:
            return StaticIndexLowering()
        if match_uniform_float_gt(node) is not None:
            return UniformComparisonLowering()
        return None

    def argreduce_uses_aten_lowering(self, node: torch.fx.Node) -> bool:
        from .argreduce import _should_use_cute_argreduce_lowering

        return _should_use_cute_argreduce_lowering(node)

    def emit_virtual_clone(
        self, ctx: LoweringContext, node: torch.fx.Node
    ) -> object | None:
        from .cute_reshape import codegen_cute_virtual_clone

        return codegen_cute_virtual_clone(ctx, node)

    def emit_completed_matmul_sum(
        self, ctx: LoweringContext, node: torch.fx.Node
    ) -> ast.AST | None:
        from .completed_matmul_sum import completed_matmul_sum_input

        return completed_matmul_sum_input(ctx, node)

    def validate_reduction_input(
        self, state: CodegenState, block_index: int, value: torch.Tensor, dim: int
    ) -> None:
        from .reduction_emitter import check_merged_tiles_have_their_own_block

        check_merged_tiles_have_their_own_block(state, block_index, value, dim)

    def reduction_active_block_id(
        self, state: CodegenState, node: torch.fx.Node, dim: int, size: object
    ) -> int | None:
        from ..compile_environment import CompileEnvironment
        from ..inductor_lowering import ReductionLowering
        from .active_blocks import match_active_reduction_block_id
        from .literal_dims import reduced_tile_block

        lowering = node.meta["lowering"]
        assert isinstance(lowering, ReductionLowering)
        block_id = reduced_tile_block(node, dim)
        block = CompileEnvironment.current().block_sizes[lowering.block_index]
        if block_id is None and not block.reduction:
            block_id = match_active_reduction_block_id(state, node, size)
        return block_id

    def handler_op_overrides(self) -> HandlerOpOverrides:
        from .handler_ops import CuteHandlerOpOverrides

        return CuteHandlerOpOverrides()

    def deferred_node_codegen(
        self,
        cg: CodegenInterface,
        node: torch.fx.Node,
        operand_env: Mapping[torch.fx.Node, object],
    ) -> object | None:
        from ...language import _tracing_ops
        from ...language import memory_ops as lang_memory_ops
        from .carried_fold_lowering import DEFERRED_CARRIED_FOLD
        from .carried_fold_lowering import is_deferred
        from .device_state import DEFERRED_TCGEN05_FRAGMENT_EPILOGUE
        from .device_state import DEFERRED_TCGEN05_ROW_REDUCTION
        from .device_state import DEFERRED_TCGEN05_ROW_SCATTER
        from .tcgen05.row_reduction import TCGEN05_2D_SINK_OWNER_KEY

        if is_deferred(cast("GenerateAST", cg), node):
            # A node of a carried update: the fold computes it behind the
            # loop (``carried_fold_lowering``).
            return DEFERRED_CARRIED_FOLD
        cute_state = cg.device_function.cute_state
        if (
            node in cute_state.tcgen05.prologue_suppressed_nodes
            or node in cute_state.tcgen05.colvec_row_reduce_suppressed_root_nodes
        ):
            if (
                node in cute_state.tcgen05.prologue_suppressed_nodes
                and node.op == "call_function"
                and node.target is _tracing_ops._if
            ):
                return []
            return expr_from_string("cutlass.Float32(0.0)")
        if node in cute_state.tcgen05.side_k_reduction_suppressed_root_nodes:
            if node.op == "call_function" and node.target is lang_memory_ops.store:
                return DEFERRED_TCGEN05_ROW_REDUCTION
            return expr_from_string("cutlass.Float32(0.0)")
        if cute_state.tcgen05.matmul_fx_nodes and node.op == "call_function":
            staged = cute_state.tcgen05_staged_epilogue(
                cg.device_function.codegen.codegen_graphs, node
            )
            if staged is not None and node in staged.owned_nodes:
                return DEFERRED_TCGEN05_ROW_REDUCTION
            sink = cute_state.tcgen05_row_reduction_sink(
                cg.device_function.codegen.codegen_graphs, node
            )
            if sink is not None and node in sink.owned:
                return DEFERRED_TCGEN05_ROW_REDUCTION
            scatter_sink = cute_state.tcgen05_row_scatter_sink(
                cg.device_function.codegen.codegen_graphs, node
            )
            if scatter_sink is not None and node in scatter_sink.owned:
                return DEFERRED_TCGEN05_ROW_SCATTER
        if node.meta.get(TCGEN05_2D_SINK_OWNER_KEY) is not None:
            raise exc.BackendUnsupported(
                self.name,
                "multi-dimensional 2-D tile reduction was deferred for a "
                "tcgen05 matmul epilogue sink that did not claim it",
            )
        if cute_state.has_tcgen05_fragment_epilogue_plan:
            if cute_state.is_deferred_tcgen05_fragment_epilogue_node(node):
                return DEFERRED_TCGEN05_FRAGMENT_EPILOGUE
            if (
                any(
                    operand_env.get(input_node) is DEFERRED_TCGEN05_FRAGMENT_EPILOGUE
                    for input_node in node.all_input_nodes
                )
                and cute_state.tcgen05_fragment_epilogue_plan_for_store(node) is None
            ):
                raise exc.BackendUnsupported(
                    self.name,
                    "deferred tcgen05 fragment epilogue escaped its committed store",
                )
        return None

    def exchanged_node_operands(
        self,
        cg: CodegenInterface,
        node: torch.fx.Node,
        operand_env: Mapping[torch.fx.Node, object],
    ) -> dict[torch.fx.Node, ast.AST]:
        # Local imports: at module level, cute.repeated_block_ids ->
        # completed_matmul_sum -> device_ir -> ``from helion import Config``
        # fails while helion/__init__ is still importing.
        from ..compile_environment import CompileEnvironment
        from ..inductor_lowering import PointwiseLowering
        from ..rebound_dims import REBOUND_CHECK_TARGETS
        from ..rebound_dims import renamed_tile_dims
        from .cute_reshape import check_pointwise_rebound_block_ids
        from .repeated_block_ids import check_repeated_block_ids
        from .view_subtile import check_view_coord_consumers

        check_repeated_block_ids(cg, node)
        check_view_coord_consumers(cg, node)
        if (
            isinstance(node.meta["lowering"], PointwiseLowering)
            or node.target in REBOUND_CHECK_TARGETS
            or renamed_tile_dims(
                CompileEnvironment.current(), node, cg.device_function.config
            )
        ):
            return check_pointwise_rebound_block_ids(cg, node, operand_env=operand_env)
        return {}

    def prepare_graph_codegen(self, cg: GenerateAST, graph: torch.fx.Graph) -> None:
        from .cute_mma import prepare_cute_collective_lane_loop_suppression
        from .simt_gemm import prepare_cute_simt_gemm_loads

        prepare_cute_collective_lane_loop_suppression(cg, graph)
        prepare_cute_simt_gemm_loads(cg, graph)
        if gathers := graph.find_nodes(
            op="call_function", target=torch.ops.aten.gather.default
        ):
            from .order_gathers import order_gathers

            order_gathers(cg, gathers)

    def tile_loop_paths(
        self, fn: DeviceFunction
    ) -> tuple[tuple[tuple[int, ...], ...], ...]:
        from ..host_function import HostFunction
        from .loop_nesting import tile_loop_paths

        return tile_loop_paths(
            HostFunction.current().device_ir, fn.codegen.codegen_graphs
        )

    def config_live_graph_ids(
        self, device_ir: DeviceIR, graphs: Sequence[GraphInfo], config: Config
    ) -> frozenset[int] | None:
        from .loop_nesting import constexpr_live_graph_ids

        return constexpr_live_graph_ids(device_ir, graphs, config)

    def constexpr_live_block_ids(
        self, fn: DeviceFunction, live_graph_ids: frozenset[int]
    ) -> frozenset[int]:
        from ..active_blocks import active_block_ids
        from ..active_blocks import full_slice_block_ids
        from ..compile_environment import CompileEnvironment
        from ..host_function import HostFunction

        env = CompileEnvironment.current()
        graphs = [
            graph
            for graph in fn.codegen.codegen_graphs
            if graph.graph_id in live_graph_ids
        ]
        # A full slice of a host tensor dim sized by a block reuses its
        # variable for its own reduction block, which the liveness analysis
        # records as the block it aliases: keep that block live too.
        sliced = {
            block_id
            for graph in graphs
            for node in graph.graph.nodes
            for block_id in full_slice_block_ids(node)
        }
        return active_block_ids(
            graphs,
            (
                block_id
                for ids in HostFunction.current().device_ir.grid_block_ids
                for block_id in ids
            ),
            env,
        ) | {
            block.block_id
            for block in env.block_sizes
            if block.reduction and env.canonical_block_id(block.block_id) in sliced
        }

    def shares_sibling_thread_axes(self) -> bool:
        return True

    def check_reduction_blocks(
        self,
        fn: DeviceFunction,
        block_ids: Sequence[int],
        live_graph_ids: frozenset[int] | None,
    ) -> None:
        from .active_blocks import reject_tile_alias_reductions

        reject_tile_alias_reductions(fn, block_ids, live_graph_ids)

    def roots_may_reserve_distinct_thread_axes(self) -> bool:
        return True

    def pointwise_op_is_pure_scalar(self, node: torch.fx.Node) -> bool:
        from ...language.inline_asm_ops import inline_asm_elementwise
        from .pure_lane_packets import is_pure_scalar_assembly

        if (
            node.target is not inline_asm_elementwise
            or len(node.args) != 6
            or node.args[5] != 1
        ):
            return False
        return is_pure_scalar_assembly(node.args[0], node.args[1], node.args[4])

    def rolls_free_iota_reductions(self) -> bool:
        return True

    def boundary_only_grid_block_ids(self, fn: DeviceFunction) -> set[int]:
        from ..compile_environment import CompileEnvironment
        from ..host_function import HostFunction
        from .loop_nesting import boundary_only_grid_blocks

        return boundary_only_grid_blocks(
            CompileEnvironment.current(),
            HostFunction.current().device_ir,
            fn.codegen.codegen_graphs,
        )

    def tile_loop_thread_count(
        self, fn: DeviceFunction, config: Config, inactive_grid_block_ids: set[int]
    ) -> int:
        # Budget simultaneously active grid/device-loop axes. Sibling
        # passes reuse axes; multiplying all their tile sizes would turn
        # otherwise legal threaded reductions into serial lane loops.
        from ..compile_environment import CompileEnvironment
        from ..host_function import HostFunction
        from .thread_budget import tile_loop_thread_count

        return tile_loop_thread_count(
            CompileEnvironment.current(),
            HostFunction.current().device_ir,
            fn.codegen.codegen_graphs,
            config,
            inactive_block_ids=inactive_grid_block_ids,
        )

    def thread_axis_extent_limits(self) -> tuple[int, ...] | None:
        return MAX_THREAD_BLOCK_DIMS

    def per_thread_reduction_lays_out_tiles(
        self, config_spec: ConfigSpec, config: Config, tile_threads: int
    ) -> bool:
        """A persistent reduction the config spells as a register tile
        (``cute_config_forms_register_tile``).  This approximates the
        register-tile decision of ``normalize_reduction_threads``: it budgets
        the threads the active tiles leave (``tile_loop_thread_count``),
        where the normalizer multiplies every tile axis, siblings and
        inactive ones too (``_tile_axis_threads``), and it skips neither a
        pinned reduction nor the normalizer's ``register_tiles=False``
        retry.  Its budget is usually the larger, so it errs toward yes,
        where the planner caps nothing: a config it wrongly says yes to keeps
        the launch it had without the cap."""
        from .autotune.search_surface import cute_config_forms_register_tile

        available = max(1, MAX_THREADS_PER_BLOCK // max(tile_threads, 1))
        return any(
            config_spec.reduction_loops.config_get(
                config.reduction_loops, spec.block_id, None
            )
            is None
            and cute_config_forms_register_tile(
                config_spec, config.config, spec, available
            )
            for spec in config_spec.reduction_loops
        )

    def packed_grid_block(self, config: Config) -> tuple[int, int] | None:
        from ..compile_environment import CompileEnvironment
        from .tile_packing import packed_grid_block

        return packed_grid_block(CompileEnvironment.current().config_spec, config)

    # Tensor-core policy of the shared per-thread planner
    # (``per_thread_planning.plan_per_thread_loop_strategy``).  The detectors
    # are this module's globals, read at call time (tests patch them here).

    def per_thread_mma_candidate_loop(
        self,
        fn: DeviceFunction,
        block_ids: list[int],
        *,
        block_sizes: Sequence[int | torch.SymInt],
        num_threads_config: Sequence[int],
        grid_ids: set[int],
    ) -> bool:
        return _is_mma_candidate_loop(
            fn,
            block_ids,
            block_sizes=block_sizes,
            num_threads_config=num_threads_config,
            grid_ids=grid_ids,
        )

    def per_thread_matmul_loop_has_mma_path(
        self, fn: DeviceFunction, block_ids: list[int], config: Config
    ) -> bool:
        forced_mma_impl = os.environ.get("HELION_CUTE_MMA_IMPL", "auto")
        return _kernel_has_specialized_mma_path(fn, config=config) or (
            _loop_may_use_mma(fn, block_ids)
            and not _loop_contains_atomic(fn, block_ids)
            and forced_mma_impl.strip().lower() != "auto"
        )

    def per_thread_mma_mode(
        self,
        fn: DeviceFunction,
        block_ids: list[int],
        config: Config,
        *,
        block_sizes: Sequence[int | torch.SymInt],
    ) -> bool:
        # Detect MMA-compatible K-loops: device loops containing addmm/mm
        # with float16/bfloat16 operands.
        from .cute_simt_gemv import detect_simt_gemv
        from .cute_warp_mma_gemm import MATMUL_FAMILY_SIMT_GEMV
        from .cute_warp_mma_gemm import MATMUL_FAMILY_WARP_MMA
        from .cute_warp_mma_gemm import WARP_MMA_FAMILY_KEY
        from .cute_warp_mma_gemm import detect_warp_mma_gemm

        if config.get(WARP_MMA_FAMILY_KEY) == MATMUL_FAMILY_WARP_MMA:
            # The register-MMA GEMM family: the dedicated codegen
            # emits the whole device body (``32 * warps`` threads);
            # a kernel that is not the plain GEMM it lowers fails
            # closed with the reason instead of running tcgen05.
            return detect_warp_mma_gemm(fn, block_ids, config=config)
        if config.get(WARP_MMA_FAMILY_KEY) == MATMUL_FAMILY_SIMT_GEMV:
            return detect_simt_gemv(fn, block_ids, config=config)
        if _detect_attention_mma_loop(fn, block_ids, config=config):
            # Fused tcgen05 flash-attention: suppress synthetic lane
            # loops (mma_mode) and run a single 128-thread warpgroup
            # like the spike. The dedicated flash codegen emits the
            # whole device body; the FX-graph statement walk is bypassed.
            # The flex envelope records every loop it owns up front
            # (two nests); keep that list instead of the current loop.
            if fn.cute_state.flash.block_ids is None:
                fn.cute_state.flash.block_ids = list(block_ids)
            return True
        if _detect_attention_bwd_mma_loop(fn, block_ids, config=config):
            # Fused tcgen05 attention BACKWARD: the dedicated bwd
            # codegen emits the whole device body. The flex envelope
            # records every loop it owns up front; keep that list.
            if fn.cute_state.flash.bwd_block_ids is None:
                fn.cute_state.flash.bwd_block_ids = list(block_ids)
            return True
        return _detect_specialized_mma_loop(
            fn,
            block_ids,
            block_sizes=block_sizes,
            config=config,
        )

    def per_thread_root_thread_counts(
        self,
        fn: DeviceFunction,
        block_ids: list[int],
        config: Config,
        *,
        block_sizes: Sequence[int | torch.SymInt],
        num_threads_config: Sequence[int],
        original_num_threads_config: Sequence[int],
    ) -> list[int] | None:
        specialized_mma_plan = _kernel_specialized_mma_plan(fn, config=config)
        if specialized_mma_plan is None or specialized_mma_plan.impl != "tcgen05":
            return None
        from ..compile_environment import CompileEnvironment
        from .cute_mma import _tcgen05_root_m_threads
        from .cute_mma import _tcgen05_root_n_threads

        env = CompileEnvironment.current()
        m_axis = block_ids.index(specialized_mma_plan.m_block_id)
        n_axis = (
            block_ids.index(specialized_mma_plan.n_block_id)
            if specialized_mma_plan.n_block_id >= 0
            else None
        )
        m_block_size = block_sizes[m_axis]
        n_block_size = (
            specialized_mma_plan.fixed_n_width
            if specialized_mma_plan.fixed_n_width is not None
            else (block_sizes[n_axis] if n_axis is not None else None)
        )
        # The generic SIMT budget above can resolve an automatic
        # M axis before this specialized plan is known. Preserve
        # the original auto setting: that temporary width is not
        # an explicit request for multiple lanes per warp slot.
        # TCgen05's role launch multiplies this width by its warp
        # count, so retaining (for example) 64 would double it.
        requested_m_threads = env.config_spec.num_threads.config_get(
            config.num_threads, specialized_mma_plan.m_block_id, 0
        )
        root_m_threads = (
            _tcgen05_root_m_threads(int(m_block_size), int(n_block_size))
            if requested_m_threads == 0
            and isinstance(m_block_size, int)
            and isinstance(n_block_size, int)
            else num_threads_config[m_axis]
        )
        result = list(num_threads_config)
        result[m_axis] = root_m_threads
        if n_axis is not None:
            root_n_threads = (
                _tcgen05_root_n_threads(
                    int(n_block_size),
                    epi_warp_groups=launch_epi_warp_groups_knob(config),
                )
                if original_num_threads_config[n_axis] == 0
                and isinstance(n_block_size, int)
                else num_threads_config[n_axis]
            )
            if (
                env.config_spec.tcgen05.prologue_active
                and original_num_threads_config[n_axis] == 0
                and isinstance(n_block_size, int)
            ):
                # Operand prologues launch up to 16 warps (4 epi + 4 ctrl + up to 8
                # transform warps); widen the auto SIMT N axis to 16 so the final
                # compact launch check never rejects a 12- or 16-warp role launch.
                root_n_threads = min(int(n_block_size), max(root_n_threads, 16))
            result[n_axis] = root_n_threads
        return result

    def free_iota_reductions(
        self, graphs: list[GraphInfo]
    ) -> Mapping[torch.fx.Node, tuple[torch.fx.Node, ...]]:
        from ..compile_environment import CompileEnvironment
        from .reduction_coordinates import free_iota_reductions

        return free_iota_reductions(CompileEnvironment.current(), graphs)

    def customize_ast(self, hf: HostFunction) -> bool:
        """CuTe-specific AST rewrites that rewrite high-level patterns into
        equivalent forms that compile to materially faster code.

        Currently:
          * ``rewrite_online_to_3pass`` rewrites the online two-pass
            softmax pattern into the 3-pass form (max-only, then
            sum-only, then consume).  The 3-pass form's two reductions
            are independent and compile to a more efficient layout on
            the CuTe backend.
          * ``write_product_for_the_mma`` gives the sum of a plain
            product ``acc = acc + hl.dot(...)`` to the MMA, the form
            that the tcgen05 pipeline takes.
          * ``stage_unaligned_matmul_operands`` pads matmul operands whose
            strides or bound base pointers fail the TensorMap proof through
            a host copy so the tcgen05 pipeline keeps its TMA producers.
        """
        from ..compile_environment import CompileEnvironment
        from .online_to_3pass import rewrite_online_to_3pass

        state = cute_env_state(CompileEnvironment.current())
        # Planned on the kernel as written, so ahead of the other rewrites.
        sweep = state.dependent_sweep_fission
        if sweep is not None:
            from .dependent_sweep_fission import apply_dependent_sweep_fission

            apply_dependent_sweep_fission(hf, sweep)
        rewritten = rewrite_online_to_3pass(hf, state=state) or sweep is not None
        plan = state.fission_plan
        if plan is not None:
            from .materialized_fission import apply_materialized_fission

            apply_materialized_fission(hf, plan)
            rewritten = True

        from .full_slice_matmul import stripmine_full_slice_matmuls

        rewritten |= stripmine_full_slice_matmuls(hf) > 0

        from .segmented_matmul import normalize_segmented_matmuls

        rewritten |= normalize_segmented_matmuls(hf)

        from .flatten_nested_reductions import flatten_nested_reductions

        rewritten |= flatten_nested_reductions(hf) > 0

        from .plain_products import write_product_for_the_mma

        rewritten |= write_product_for_the_mma(hf)

        # Last: the staging statements it prepends are not part of the pure
        # host preludes the passes above analyze.
        from .stage_aligned_operands import stage_unaligned_matmul_operands

        rewritten |= stage_unaligned_matmul_operands(hf)
        return rewritten

    def decomp_table_overrides(
        self, table: dict[torch._ops.OpOverload, Callable[..., object]]
    ) -> None:
        from ..device_ir import keep_integer_masked_fill

        keep_integer_masked_fill(table)
        # CuTe lowers these native numeric extrema directly. Preserve their
        # distinction from NaN-propagating minimum/maximum during tracing.
        table.pop(torch.ops.aten.fmin.default, None)
        table.pop(torch.ops.aten.fmax.default, None)

    def rewrite_device_ir(
        self,
        stage: DeviceIRStage,
        func: HostFunction | None,
        device_ir: DeviceIR,
        analysis: DeviceIRAnalysis | None = None,
    ) -> None:
        from .ir_passes import rewrite_device_ir

        rewrite_device_ir(stage, func, device_ir, analysis)
        if stage is DeviceIRStage.AFTER_GRAPH_LOWERINGS:
            from ..compile_environment import CompileEnvironment
            from .handler_ops import prepare_integer_promotions

            prepare_integer_promotions(device_ir, CompileEnvironment.current())

    def register_search_surface(
        self, device_ir: DeviceIR, config_spec: ConfigSpec
    ) -> None:
        from ..compile_environment import CompileEnvironment
        from .host_values import CALLER_NOT_KEYED
        from .search_surface import register_search_surface

        register_search_surface(device_ir, config_spec)
        state = cute_env_state(CompileEnvironment.current())
        if state.pending_row_view_hold:
            state.unheld_host_value = CALLER_NOT_KEYED
            state.pending_row_view_hold = False

    def register_reduction_loop_config_slots(
        self,
        env: CompileEnvironment,
        block_id: int,
        size_hint: int,
    ) -> None:
        from ..device_ir import DeviceIR
        from .search_surface import admit_register_tile_reduction

        admit_register_tile_reduction(env, DeviceIR.current(), block_id)
        extent = env.block_sizes[block_id].numel
        if isinstance(extent, sympy.Expr) and not extent.free_symbols.isdisjoint(
            env.host_layout_samples
        ):
            for slot in env.config_spec.reduction_loops:
                if slot.block_id == block_id:
                    slot.runtime_extent = True

    def pre_codegen(
        self,
        graphs: list[GraphInfo],
        config: Config,
        tile_strategy: TileStrategyDispatch,
    ) -> None:
        from ..compile_environment import CompileEnvironment
        from ..device_function import DeviceFunction
        from ..device_ir import RootGraphInfo
        from ..node_masking import mask_bare_dot_operands
        from ..packed_values import refuse_packed_operations
        from .block_scaled_mma import plan_block_scaled
        from .chunk_prepare import plan_chunk_prepare
        from .chunk_recurrence import plan_chunk_recurrence
        from .cute_mma_dag import plan_mma_dag
        from .direct_affine_candidate import discover_direct_affine_candidates
        from .execution_plans import plan_execution
        from .fixed_token_rank1_recurrence import plan_fixed_token_rank1_recurrence
        from .gdn_recurrence import mark_gdn_recurrence_exponentials
        from .gdn_recurrence import plan_gdn_recurrence
        from .literal_dims import annotate_literal_dims
        from .pdl_ops import has_explicit_pdl
        from .register_region import plan_register_region
        from .selection.radix_selection import plan_radix_selection_root
        from .selection.topk import plan_topk_root
        from .single_token_rank1_recurrence import plan_single_token_rank1_recurrence
        from .split_single_token_rank1_recurrence import (
            plan_split_single_token_rank1_recurrence,
        )
        from .view_subtile import annotate_view_subtiles

        refuse_packed_operations(graphs, self.name)
        device_function = DeviceFunction.current()
        # The marks depend on the graphs and the target only, so every config
        # lowers the marked exps alike, whichever planner below takes the root.
        gdn_admission = mark_gdn_recurrence_exponentials(graphs)
        device_function.cute_state.root_plans.radix_selection_plan = (
            plan_radix_selection_root(graphs, tile_strategy)
        )
        if device_function.cute_state.root_plans.radix_selection_plan is not None:
            return
        device_function.cute_state.root_plans.topk_plan = plan_topk_root(
            graphs, tile_strategy
        )
        if device_function.cute_state.root_plans.topk_plan is not None:
            return
        device_function.cute_state.root_plans.register_region_plan = (
            plan_register_region(graphs, tile_strategy)
        )
        if device_function.cute_state.root_plans.register_region_plan is not None:
            return
        direct_affine_requested = (
            config.cute_affine_scan_schedule != DIRECT_AFFINE_ORDINARY_SCHEDULE
        )
        if direct_affine_requested:
            direct_affine_candidates = discover_direct_affine_candidates(graphs)
            device_function.cute_state.root_plans.direct_affine_candidates = (
                direct_affine_candidates
            )
            if not CompileEnvironment.current().settings.fast_math:
                raise self.unsupported("direct affine scan requires fast_math=True")
            root_graphs = tuple(
                graph for graph in graphs if isinstance(graph, RootGraphInfo)
            )
            if (
                len(direct_affine_candidates) != 1
                or len(root_graphs) != 1
                or direct_affine_candidates[0].graph_id != root_graphs[0].graph_id
            ):
                raise self.unsupported(
                    "direct affine scan requires one compatible single-root region",
                )
            mask_bare_dot_operands(graphs)
            annotate_view_subtiles(graphs, config)
            annotate_literal_dims(graphs, config)
            plan_execution(graphs, tile_strategy)
            return

        device_function.cute_state.root_plans.direct_affine_candidates = ()
        from .cute_register_subblocks import plan_register_subblocks

        device_function.cute_state.root_plans.register_subblocks_plan = (
            plan_register_subblocks(graphs, config)
        )
        if device_function.cute_state.root_plans.register_subblocks_plan is not None:
            return
        from .nvfp4_attention_sm120 import plan_nvfp4_attention_sm120

        device_function.cute_state.root_plans.nvfp4_attention_plan = (
            plan_nvfp4_attention_sm120(graphs)
        )
        if device_function.cute_state.root_plans.nvfp4_attention_plan is not None:
            return
        from .bf16_kv_attention import plan_bf16_kv_attention

        device_function.cute_state.root_plans.bf16_kv_attention_plan = (
            plan_bf16_kv_attention(graphs)
        )
        if device_function.cute_state.root_plans.bf16_kv_attention_plan is not None:
            return
        plan_block_scaled(graphs)
        if DeviceFunction.current().cute_state.root_plans.block_scaled_plan is not None:
            return
        plan_chunk_prepare(graphs, tile_strategy)
        if (
            DeviceFunction.current().cute_state.root_plans.chunk_prepare_plan
            is not None
        ):
            return
        plan_chunk_recurrence(graphs, tile_strategy)
        if (
            DeviceFunction.current().cute_state.root_plans.chunk_recurrence_plan
            is not None
        ):
            return
        plan_gdn_recurrence(gdn_admission, tile_strategy)
        if (
            DeviceFunction.current().cute_state.root_plans.gdn_recurrence_plan
            is not None
        ):
            return
        device_function.cute_state.root_plans.mma_dag_plan = plan_mma_dag(
            graphs, config
        )
        mma_plan = device_function.cute_state.root_plans.mma_dag_plan
        if mma_plan is not None:
            if mma_plan.attention is not None and mma_plan.attention.paired_items:
                device_function.cute_state.lanes.attention_item_group = 2
            return
        # The single-token schedules use ld.global.nc. An explicit wait
        # requires a schedule whose input loads stay behind it.
        if not has_explicit_pdl():
            plans = device_function.cute_state.root_plans
            plan_single_token_rank1_recurrence(graphs, tile_strategy)
            if plans.single_token_rank1_plan is not None:
                return
            plans.split_single_token_rank1_plan = (
                plan_split_single_token_rank1_recurrence(graphs, tile_strategy)
            )
            if plans.split_single_token_rank1_plan is not None:
                return

        plan_fixed_token_rank1_recurrence(graphs, tile_strategy)
        if device_function.cute_state.root_plans.fixed_token_rank1_plan is not None:
            return
        mask_bare_dot_operands(graphs)
        device_function.cute_state.split_store_owners = annotate_view_subtiles(
            graphs, config, generic=config.get("tcgen05_grouped_mode") is None
        )
        annotate_literal_dims(graphs, config)
        plan_execution(graphs, tile_strategy)

    def pdl_capability(self, env: CompileEnvironment) -> tuple[int, int] | None:
        return env.config_spec.target_device_capability

    def pdl_instruction(self, operation: str) -> str:
        return {
            "wait": "cute.arch.griddepcontrol_wait()",
            "launch_dependents": "cute.arch.griddepcontrol_launch_dependents()",
        }[operation]

    def finalize_device_body(
        self, body: list[ast.stmt], ctx: DeviceBodyContext
    ) -> tuple[list[ast.stmt], list[ast.arg]]:
        # The pass tables live in ``passes.pipeline``, imported at call time:
        # ``pipeline`` imports ``compile_environment`` and ``device_function``
        # at module level, and this module is loaded through
        # ``backend_registry`` (imported at the top of ``compile_environment``)
        # while ``compile_environment`` is still initializing.
        from ..compile_environment import CompileEnvironment
        from .cooperative_grid_init import initialize_grid_counter
        from .idle_blocks import insert_idle_tests
        from .passes import pdl
        from .passes.pipeline import run_device_body_passes

        fn = ctx.device_function
        body, late = pdl.prepare_device_body(fn, body, ctx.body_start)
        body, extra_args = run_device_body_passes(body, ctx)
        if late is not None:
            body = pdl.place_late_wait(body, late)
        insert_idle_tests(fn, body)
        initialize_grid_counter(body, fn, CompileEnvironment.current().config_spec)
        return body, extra_args

    def finalize_kernel_def(
        self,
        fn_def: ast.FunctionDef,
        prefix: list[ast.stmt],
        ctx: DeviceBodyContext,
    ) -> list[ast.stmt]:
        from ..uint64_grid import narrow_uint64_grid_uses
        from . import pdl_defer_wait
        from .autotune.config_keys import EARLY_INDEXED_INPUT_KEY
        from .autotune.config_keys import SELECTION_HANDOFF_KEY
        from .autotune.config_keys import SPARE_ROW_PREFETCH_KEY
        from .fallback_cluster import outline_fallback_cluster_bodies
        from .host_partial_sums import check_kernel_keeps_partial_sums
        from .idle_threads import end_idle_threads
        from .passes import launch_attributes
        from .passes import pdl
        from .passes.pipeline import hold_atomic_adds
        from .passes.pipeline import run_kernel_def_passes
        from .passes.pipeline import run_scalar_store_policy
        from .pdl_ops import validate_explicit_launch
        from .scalar_fragment_assertion import requires_assertion_owner
        from .smem_footprint import check_smem_budget

        run_kernel_def_passes(fn_def, prefix, ctx)
        fn = ctx.device_function
        if axes := fn.cute_state.root_plans.unbounded_uint64_axes:
            narrow_uint64_grid_uses(
                fn_def,
                axes,
                lambda v: expr_from_string("cutlass.Int64({v})", v=v),
                {"_cute_python_mod": 1},
                "CuTe",
            )
        pdl.insert_spread_pad(fn, fn_def, ctx.constexpr_values)
        validate_explicit_launch(
            fn, fn_def, scalar_assertion=requires_assertion_owner()
        )
        # The final body, the spread pad included: a kernel whose shared
        # memory cannot fit one block fails here, not in libNVVM.
        check_smem_budget(
            fn_def,
            ctx.constexpr_values,
            fn.pid,
            register_tile_smem=fn.cute_state.lanes.register_tile_smem,
        )
        check_kernel_keeps_partial_sums(fn, fn_def)
        wide_loops = fn.cute_state.lanes.wide_pid_loops
        if wide_loops:
            for node in ast.walk(fn_def):
                if (
                    isinstance(node, ast.For)
                    and isinstance(node.target, ast.Name)
                    and node.target.id in wide_loops
                ):
                    self._lower_wide_pid_loop(node, fn)
        # Inspect the kernel before outlining moves its joins into a helper.
        statements = launch_attributes.module_statements(fn, fn_def)
        if fn.config.get("cute_cooperative_row_norm"):
            from .cooperative_row_normalization import install

            install(fn, fn_def)
        if fn.config.get(EARLY_INDEXED_INPUT_KEY):
            from .early_indexed_input import install as install_early_input

            install_early_input(fn, fn_def)
        # One body per cluster shape sharing that shared memory
        # (``tcgen05_fallback_cluster``).
        outline_fallback_cluster_bodies(fn, fn_def, prefix)
        launch_attributes.project_launch_block(fn)
        launch_attributes.cap_pipelined_row_packets(fn)
        if fn.config.get(SELECTION_HANDOFF_KEY):
            from .selection_handoff import install as install_selection_handoff

            install_selection_handoff(fn, fn_def)
            check_smem_budget(
                fn_def,
                ctx.constexpr_values,
                fn.pid,
                register_tile_smem=fn.cute_state.lanes.register_tile_smem,
            )
        if fn.config.get(SPARE_ROW_PREFETCH_KEY):
            from .spare_row_prefetch import install as install_spare_row_prefetch

            install_spare_row_prefetch(fn, fn_def)
        if (staged_block := fn.cute_state.staged_indexed_block) is not None:
            from .thread_block_projection import literal_launch_block

            if (
                literal_launch_block(fn.codegen.host_statements, fn.name)
                != staged_block
            ):
                raise exc.InvalidConfig(
                    "staged indexed rows require their exact final launch block"
                )
        # Every pass and installer above reads or writes plain ``.store``
        # statements (``run_scalar_store_policy``).
        run_scalar_store_policy(fn_def, ctx)
        # Behind all of them, as each can give the threads work together.
        end_idle_threads(fn, fn_def.body)
        # Behind that last store rewrite, on the definition every pass has
        # seen with the plain entry wait: ``cute_pdl_defer_wait``'s two
        # waits.  (The second one stands ahead of what ends a thread, too.)
        # The contract follows with the host-side metadata
        # (``finalize_host_statements``).
        pdl_defer_wait.finalize(fn, fn_def)
        # Behind everything that reads or moves an atomic add: none of it knows the
        # adds that a thread holds back.
        hold_atomic_adds(fn_def, ctx)
        return statements

    tells_views_apart = True

    def launches_keep_views_apart(self, env: CompileEnvironment) -> bool:
        from ..host_function import HostFunction
        from .promote_output_axis import read_only_host

        # An export without a structural policy asks no call where its tensors
        # lie, and a binding of its cache is tuned as it is exported.  A wrapper
        # may move an argument: ``x.as_strided_(x.shape, x.stride(), 0)``, which a
        # trace with static shapes does not show.
        return (
            env.storage_facts_enforced
            and not env.config_spec.unversioned_aot_code
            and read_only_host(
                HostFunction.current(), integer_metadata_calls=True, allow_barrier=True
            )
            is not None
        )

    def tensors_proven_disjoint(
        self,
        env: CompileEnvironment,
        left: torch.Tensor,
        right: torch.Tensor,
        *,
        allow_unbound: bool = False,
    ) -> bool:
        from ..runtime_tensor_guards import runtime_tensors_are_proven_disjoint

        return runtime_tensors_are_proven_disjoint(
            env, left, right, allow_unbound=allow_unbound
        )

    def new_env_state(self) -> CuteEnvState:
        return new_env_state()

    def new_codegen_state(self) -> CuteCodegenState:
        return new_codegen_state()

    def new_device_state(self, config: Config) -> CuteDeviceFunctionState:
        return new_device_state(config)

    def root_emitters(self) -> tuple[RootEmitter, ...]:
        from .emitters import ROOT_EMITTERS

        return ROOT_EMITTERS

    def kernel_generators(self) -> tuple[KernelGenerator, ...]:
        from .kernel_generators import KERNEL_GENERATORS
        from .mixed_tile_order import refuse_kernel_generators
        from .pdl_ops import guard_kernel_generators
        from .scalar_fragment_assertion import requires_assertion_owner

        return refuse_kernel_generators(
            guard_kernel_generators(
                KERNEL_GENERATORS, scalar_assertion=requires_assertion_owner()
            )
        )

    def retry_policy(self) -> RetryPolicy:
        from .kernel_generators import REGENERATION

        return REGENERATION

    def reference_override(
        self, function: object, args: tuple[object, ...]
    ) -> tuple[bool, object]:
        from ..compile_environment import CompileEnvironment
        from .philox_stream import reference_override

        policy = CompileEnvironment.current().settings.cute_rng_stream
        if policy in ("auto", "philox4"):
            return reference_override(function, args, strict=policy == "philox4")
        return False, None

    def validate_implicit_rng_reference(self) -> None:
        from ..compile_environment import CompileEnvironment

        if CompileEnvironment.current().settings.cute_rng_stream == "philox4":
            raise self.unsupported("philox4 supports explicit uniform hl.rand only")

    def autotuner_heuristics(self) -> tuple[AutotunerHeuristicType, ...]:
        # Imported here: the heuristics pull the config spec and most of the
        # backend, which import this module first.
        from .autotune.heuristics import CUTE_HEURISTICS

        return CUTE_HEURISTICS

    @property
    def falls_back_from_refused_default(self) -> bool:
        # The reference config is the one whose results a search checks every
        # other config against, and no seed put its lanes, packets or native
        # products into it. So it can stand in for a refused seed.
        return True

    def seed_fact_heuristics(self) -> tuple[AutotunerHeuristicType, ...]:
        from .autotune.heuristics import CUTE_SEED_FACT_HEURISTICS

        return CUTE_SEED_FACT_HEURISTICS

    def register_seed_facts(
        self, env: CompileEnvironment, device_ir: DeviceIR
    ) -> frozenset[CompilerHeuristicSpecializationFact]:
        from .autotune.heuristics import register_seed_facts
        from .autotune.heuristics.cute_launch_bounds import tile_is_modelled
        from .loop_launch_config import loop_launches_of
        from .loop_launches import offer_loop_launches
        from .state import cute_env_state

        facts = register_seed_facts(env, device_ir)
        offer_loop_launches(env, device_ir)
        state = cute_env_state(env)
        # What an untuned kernel runs with is a seed, and these are ranked anew.
        state.unsearched_seed = None
        num_sm: CompilerHeuristicSpecializationFact = "config_num_sm"
        loops = loop_launches_of(env.config_spec)
        if state.stages_by_num_sm or (
            loops is not None
            and any(
                # (A search starts from what each loop runs with untuned.)
                tile_is_modelled(loop.env)
                or num_sm
                in (
                    extractor.fact
                    for extractor in loop._compiler_seed_specialization_extractors
                )
                for loop in loops.loops
            )
        ):
            return facts | {num_sm}
        return facts

    def postprocess_seed_configs(
        self, env: CompileEnvironment, device_ir: DeviceIR, configs: list[Config]
    ) -> list[Config]:
        from .autotune.heuristics import CuteCollectiveMatmulHeuristic
        from .autotune.heuristics import postprocess_seed_configs
        from .autotune.heuristics.cute_matmul_lead_seeds import mark_matmul_lead_seeds
        from .autotune.heuristics.cute_registered_ranges import keep_registered_ranges
        from .pdl_ops import config_conflicts_with_required_owner
        from .scalar_fragment_assertion import requires_assertion_owner

        configs = postprocess_seed_configs(env, device_ir, configs)
        spec = env.config_spec
        if spec.has_explicit_pdl or requires_assertion_owner(spec):
            # Promotion precedes this hook; the no-autotuning path consumes
            # that default without calling autotune_config_is_viable.
            default = spec.compiler_default_config
            if default is not None and config_conflicts_with_required_owner(
                spec, default
            ):
                spec.compiler_default_config = None
            configs = [
                config
                for config in configs
                if not config_conflicts_with_required_owner(spec, config)
            ]
        if spec.tcgen05.grouped_scalar_offset_pair_reopened:
            from .tcgen05_config.knobs import GROUPED_SPECIALIZED_INT
            from .tcgen05_config.surface import scalar_offset_pair_config

            configs = [
                type(seed).from_dict({**seed.config, GROUPED_SPECIALIZED_INT: True})
                if scalar_offset_pair_config(spec.tcgen05, seed.config)
                else seed
                for seed in configs
            ]
        # Last of the filters: the gathered pipeline's knobs open on the
        # gathered seeds that every step above left in the list.
        configs = CuteCollectiveMatmulHeuristic.withhold_unproved_gathered_seeds(
            env, device_ir, configs
        )
        # No later step filters out a seed or the promoted default (those above
        # can, and the grouped offset pair's tag replaces the seeds it marks):
        # which of the matmul lists' seeds lead.  (A seed that the heuristics'
        # postprocessing names as it appends it, the two-group GELU seed, was
        # named ahead of the filters.)
        mark_matmul_lead_seeds(env, device_ir, configs)
        # This one shortens blocks, those of the lead seeds and the default, too.
        return keep_registered_ranges(spec, configs)

    def register_coverage_groups(
        self, env: CompileEnvironment, device_ir: DeviceIR
    ) -> None:
        from .autotune.heuristics import register_coverage_groups

        register_coverage_groups(env, device_ir)

    # -- runtime hooks: see ``cute/runtime_hooks.py`` -------------------------

    def on_bind(
        self,
        bound: BoundKernel[Any],
        args: tuple[object, ...],
        *,
        rewrite_ast: bool,
    ) -> None:
        from . import runtime_hooks
        from .host_values import remember_the_bind

        remember_the_bind(bound)
        runtime_hooks.plan_bound_kernel(bound, args, rewrite_ast=rewrite_ast)

    def unsearched_default_config(self, bound: BoundKernel[Any]) -> Config:
        from .autotune.heuristics.cute_lane_carry_rows import unsearched_row_defaults
        from .autotune.heuristics.cute_launch_bounds import unsearched_gather_default
        from .autotune.pointwise_cost import unsearched_pointwise_default
        from .loop_launch_config import unsearched_loop_default

        default = super().unsearched_default_config(bound)
        if bound.host_function is None:
            return default
        if (apart := unsearched_loop_default(bound)) is not None:
            return apart
        env = bound.env
        state = cute_env_state(env)
        if state.unsearched_seed is None:
            device_ir = bound.host_function.device_ir
            config = unsearched_gather_default(env, device_ir)
            if config is None:
                config = unsearched_pointwise_default(env, device_ir)
            configs = [config] if config else unsearched_row_defaults(env, device_ir)
            state.unsearched_seed = (
                next((seed for seed in configs if self._renders(bound, seed)), None),
            )
        (seed,) = state.unsearched_seed
        return default if seed is None else deepcopy(seed)

    def _renders(self, bound: BoundKernel[Any], config: Config) -> bool:
        """Whether ``bound`` has code with ``config``, one of several to choose from.

        Where all are refused the spec's default runs, and not the reference that
        ``BoundKernel._with_fallback`` would take. Try the render once, and take any error
        for a refusal: the user did not ask for this config. Compilation renders again to
        record its own shape guards, not those of the trial."""
        facts = bound.env.codegen_facts()
        try:
            bound.to_code(config)
        except exc.Base as error:
            log.info("Refused a config to run without a search (%s)", error)
            log.debug("Where the render failed", exc_info=True)
            return False
        finally:
            bound.env.restore_codegen_facts(facts)
        return True

    def refuses_a_row_inside_lanes(self, refusal: Exception) -> bool:
        from .nested_lane_reductions import RowInsideLanes

        return isinstance(refusal, RowInsideLanes)

    def after_bind(self, bound: BoundKernel[Any], args: tuple[object, ...]) -> None:
        from .q4_kv_attention import check_q4_views_follow_their_storage

        check_q4_views_follow_their_storage(bound, args)

    def guard_launches(
        self, bound: BoundKernel[Any], run: Callable[..., Any]
    ) -> Callable[..., Any]:
        from .host_values import refuse_unheld_launches

        return refuse_unheld_launches(bound, run)

    def host_structural_facts(
        self, host_function: HostFunction, config_spec: ConfigSpec
    ) -> None:
        from . import runtime_hooks

        runtime_hooks.record_host_structural_facts(host_function, config_spec)

    def before_codegen(self, bound: BoundKernel[Any], config: Config) -> None:
        from . import runtime_hooks
        from .tcgen05_config.knobs import GROUPED_SPECIALIZED_INT

        if (
            config.get(GROUPED_SPECIALIZED_INT) is True
            and not bound.env.per_call_facts_enforced
        ):
            raise exc.InvalidConfig(
                "a scalar-keyed CuTe worklist requires the ordinary per-call checks"
            )
        runtime_hooks.begin_codegen(bound)

    def after_codegen(self, bound: BoundKernel[Any], config: Config) -> None:
        from . import runtime_hooks

        runtime_hooks.finish_codegen(bound, config)

    def after_compile(self, bound: BoundKernel[Any], config: Config) -> None:
        from . import runtime_hooks

        runtime_hooks.register_compiled(bound, config)

    def after_failed_search(
        self, bound: BoundKernel[Any], args: Sequence[object]
    ) -> None:
        from . import runtime_hooks

        runtime_hooks.register_outgrown_reduction_extents(bound, args)

    def render_record(self, bound: BoundKernel[Any], config: Config) -> object:
        from . import runtime_hooks

        return runtime_hooks.render_record(bound, config)

    def adopt_render_record(
        self, bound: BoundKernel[Any], config: Config, record: object
    ) -> None:
        from . import runtime_hooks

        runtime_hooks.adopt_render_record(bound, config, record)

    def decorator_settings(self, settings: Settings) -> list[str]:
        from . import runtime_hooks

        return runtime_hooks.decorator_settings(settings)

    def structural_policy_type(self) -> type[CuteStructuralPolicy]:
        from . import runtime_hooks

        return runtime_hooks.structural_policy_type()

    def llm_prompt_profile(self) -> LlmPromptProfile:
        from .autotune.llm_profile import CuteLlmPromptProfile

        return CuteLlmPromptProfile()

    def final_rebenchmark_top_k(self) -> int | None:
        # The flash-attention search surface has a wide config space where
        # verifying more finalists materially improves the final pick; the
        # other backends do not need the extra rebenchmark cost (it ~2.5x'd
        # autotune wall-time on cheap kernels).
        return 32

    def final_rebenchmark_isolated(self) -> bool:
        # The interleaved bench lets L2 cache-POLICY state leak between
        # candidates that read the same input tensors (an ``l2_last``
        # candidate pins its inputs in L2 and every rival free-rides on the
        # hits, so the config CAUSING the speedup can never out-measure the
        # others).  Isolated mode times each finalist in its own steady
        # window -- the same regime the deployment-style do_bench measures --
        # with suspicious-result confirmation guarding against thermal drift
        # between windows.
        return True

    def final_selection_seed_spread(self) -> float | None:
        # A tcgen05 kernel's heuristics plant 50 to 170 seeds, every one
        # pinned, and each shortlisted config costs the final selection's
        # screen a window of about a second. The configs the screen ranks
        # into the rounds are read within a few percent of the search's best
        # reading, and the best pinned seed, which reaches the rounds by
        # rule, a little further behind; 1.25x adds to that the 10 to 15%
        # that the clock regimes a search spans move a reading by
        # (``base_search._FINAL_REBENCHMARK_MAX_SPREAD_DEFAULT``).
        return 1.25

    def autotune_path_restart_rounds(self) -> int:
        # A SIMT kernel's first population is its compiler seeds and a
        # hundred random configs, and the paths of its five best members end
        # by generation 2 to 10 of 20: which layouts a search times is its
        # draw's, and two cold searches of one kernel end in layouts the
        # other never timed (the last kernels of four better-benchmark
        # BatchNorm ports: 3.7 to 4.9 us, 6.0 to 7.4, 20.1 to 26.5, 48.1 to
        # 51.5).  Two more rounds use the generations that are left.
        # Paired cold searches on a GB300 (one seed with and without the
        # rounds, behind the port's earlier kernels; the picks then timed
        # side by side in one process): an InstanceNorm-ReLU reflection pad
        # 3.87, 4.14 and 4.73 us without the rounds and 3.47, 3.94 and 3.26
        # with them (four searches of earlier campaigns: 3.82 to 4.96), a
        # BatchNorm-add-ReLU spatial mean 6.49 and 6.13 (six earlier
        # searches: 6.09 to 7.02).  The first round found the pick's layout
        # in two of the four and the second in the other two.  The searches
        # took 961 to 999 s for 430 to 642 and 1591 s for 834.
        return 2

    def config_spec_extension(self) -> BackendSearchSurface:
        # Imported here: the surface pulls the config spec and most of the
        # backend, which import this module first.
        from .autotune.search_surface import CUTE_SEARCH_SURFACE

        return CUTE_SEARCH_SURFACE

    def supports_config_key(self, key: str) -> bool:
        if key == "reduction_fusion":
            # The CuTe reduction emitters fuse on their own terms.
            return False
        return super().supports_config_key(key)

    def cross_loop_pipelines(self) -> tuple[str, ...]:
        # Implicit tile dependencies lower like explicit ``hl.barrier()``
        # phases (persistent phase loops + grid barrier).  The static/dynamic
        # pipelines' readiness counters, task events and outlined roots are
        # Triton codegen.
        return ("barrier",)

    def tile_index_dtype(
        self, index_dtype: torch.dtype, *, serial_device_lane: bool = False
    ) -> torch.dtype:
        # Without a thread coordinate to promote the sum, both the native
        # range counter and lane_offset_expr are signed Int32.
        if serial_device_lane and index_dtype == torch.uint32:
            return torch.int32
        # CuTe ranges and pointer coordinates need at least 32 bits, even
        # when the kernel uses narrower integer tensors for index values.
        if index_dtype in (torch.int8, torch.uint8, torch.int16, torch.uint16):
            return torch.int32
        return index_dtype

    def dtype_str(self, dtype: torch.dtype) -> str:
        from torch._inductor.codegen.cutedsl.cutedsl_op_overrides import (
            CuteDSLOpOverrides,
        )

        if (
            inductor_dtype := CuteDSLOpOverrides.TORCH_TO_CUTE_DTYPE.get(dtype)
        ) is not None:
            return inductor_dtype
        if dtype is torch.float4_e2m1fn_x2:
            # PyTorch's shell dtype stores two E2M1 values in one byte.  CuTe
            # does not support scalar dereference for its 4-bit type yet, so
            # SIMT scalar loads treat the tensor as raw byte storage.
            return "cutlass.Uint8"
        if dtype is torch.float8_e8m0fnu:
            return "cutlass.Float8E8M0FNU"
        if dtype is torch.uint32:
            return "cutlass.Uint32"
        if dtype is torch.uint64:
            return "cutlass.Uint64"

        raise ValueError(f"Unsupported dtype for Cute backend: {dtype}")

    def acc_type(self, dtype: torch.dtype) -> str:
        if dtype in (torch.float16, torch.bfloat16):
            return "cutlass.Float32"
        return self.dtype_str(dtype)

    def supports_precompile(self) -> bool:
        # The CuTe DSL does not expose a Triton-style precompile entry point;
        # the autotuner has to compile + benchmark each config inline.
        return False

    def probe_long_autotune_kernels(self, config_spec: ConfigSpec) -> bool:
        # A SIMT default config can run 1000x slower than the kernel's best
        # (an fp8 attention default at 1.5-11 s per launch): the timer's
        # five-launch estimate plus its warmup then exceeds the benchmark
        # timeout, the default and every seed are dropped, and the search
        # ends in NoConfigFound. A launch that already exceeds the timing
        # window is its own sample (the regular path times one repetition of
        # such a kernel too), so probing first costs nothing in precision and
        # keeps a slow seed inside the timeout.
        return True

    def autotune_short_kernel_below_us(self, config_spec: ConfigSpec) -> float | None:
        # A row-reduction or pointwise kernel of 3-30 us has dozens of
        # configs within a few percent of each other. The search's event
        # timer reads them in steps of about 2 us, launch latency included
        # (every finalist of a 13 us LayerNorm read 16.4 us while the final
        # selection's trace separated them over 12.8-14.0 us), so the search
        # walked over ties and the final selection picked among a random
        # handful of them. A search whose best initial config reads below
        # 64 us, where an event step is over 3% of a reading, reads its
        # candidates' kernel durations from the trace, the timer of this
        # backend's final selection (``default_final_selection_regime``).
        # One that times its candidates in its own process reads them from
        # batched graph replays, below a replay batch's kernel time
        # (``PopulationBasedSearch._settle_on_graph_replays``).
        # Not the flash search: its terminal refinement re-times members
        # with mirrored wall-clock sweeps in this process
        # (``mirrored_rebenchmark``) and ranks its history by the latest
        # reading, so its candidates stay on one scale with those sweeps.
        if config_spec.cute_flash_search_enabled:
            return None
        return 64.0

    def supports_parallel_render(self) -> bool:
        # Code generation only reads the device facts the render pool
        # captures (the MMA-support probe's current device, device properties
        # for shared-memory and SM budgets). The DSL's compile runs in the worker
        # too (``compile_in_render_worker``), else at the first call in the
        # parent. A forked worker renders the source the parent would at
        # the moment of the fork.
        return True

    def compile_in_render_worker(
        self,
        bound: BoundKernel[Any],
        config: Config,
        code: str,
        args: Sequence[object],
    ) -> None:
        # The DSL compile (tracing, NVVM, ptxas) is most of a candidate's time in a
        # search, and it is serial in the process that times the candidates. Here
        # it goes to the disk cache that process looks in first.
        from ...runtime.cute.compile_ahead import compile_launches

        bound.prime_rendered_code(config, code)
        compile_launches(bound.compile_config(config, allow_print=False), args)

    def setup_compile_cache_dir(self, device_index: int) -> None:
        in_search = variable_here("CUTE_DSL_CACHE_DIR") is not None
        if "CUTE_DSL_CACHE_DIR" not in os.environ and not in_search:
            from ...autotuner.local_cache import helion_cute_cache_dir

            cute_dir = helion_cute_cache_dir(device_index)
            os.environ["CUTE_DSL_CACHE_DIR"] = cute_dir
            log.debug("Set CUTE_DSL_CACHE_DIR=%s", cute_dir)

    def make_ephemeral_cache(
        self,
    ) -> contextlib.AbstractContextManager[None] | None:
        if self.keep_compile_cache_requested():
            return None
        return self._ephemeral_cute_cache()

    @contextlib.contextmanager
    def _ephemeral_cute_cache(self) -> Generator[None, None, None]:
        """Redirect the CuTe DSL on-disk cache to a temporary dir during
        autotuning so candidate compilations don't pollute the real cache.

        The winning config's artifact is re-persisted from memory into the
        real cache afterward (see :meth:`finalize_ephemeral_cache`).
        """
        with temporary_cache_directory(
            "CUTE_DSL_CACHE_DIR", "helion_cute_autotune_"
        ) as ephemeral:
            log.debug("Ephemeral CuTe cache: %s", ephemeral)
            yield

    def finalize_ephemeral_cache(
        self, bound_kernel: BoundKernel[Any], config: Config
    ) -> None:
        """Persist the winning config's compiled artifact into the real cache.

        Candidate artifacts died with the ephemeral dir, but the winner's
        launcher still holds the compiled module in memory and the disk-cache
        key excludes ``CUTE_DSL_CACHE_DIR``, so re-persisting from memory
        writes the exact artifact a later process will look up.  Launchers and
        compile-cache entries are kept so the winner launches without
        recompiling.
        """
        kernels = tuple(
            kernel
            for _, compiled_fn in bound_kernel._matching_compiled_configs(config)
            for kernel in self._compiled_kernels(compiled_fn, bound_kernel.kernel.name)
        )
        if not kernels:
            return
        device_index = (
            bound_kernel.env.device.index
            if bound_kernel.env.device.index is not None
            else 0
        )
        # The ephemeral context has ended; this sets the real per-device dir
        # when the user did not provide one.
        self.setup_compile_cache_dir(device_index)
        for cute_kernel in kernels:
            launchers = getattr(cute_kernel, "_helion_cute_compiled_launchers", {})
            for launcher in launchers.values():
                launcher.persist_compiled()

    @staticmethod
    def _compiled_kernels(compiled_fn: object, kernel_name: str) -> tuple[object, ...]:
        """The CuTe kernel objects the generated host function launches: the
        kernel proper and its helper kernels -- the zero-fill kernels its
        host zero fills launch as under ``cute_pdl``
        (``host_zero_fill_launches``) and the staging copies of its
        unaligned operands (``stage_aligned_operands``) -- found by the rule
        the benchmark worker finds them by, the names the generator gives the
        helper kernels of this kernel (``helper_kernel_names``: another
        kernel's helper kernel in the same globals is not one), or the
        bundle a multi-stage module declares (``_helion_cute_kernels``)."""
        bundled = getattr(compiled_fn, "_helion_cute_kernels", None)
        if isinstance(bundled, tuple):
            return bundled
        fn_globals = getattr(compiled_fn, "__globals__", None)
        if not isinstance(fn_globals, dict):
            return ()
        kernel = fn_globals.get(f"_helion_{kernel_name}")
        if kernel is None:
            return ()
        return (
            kernel,
            *(
                fn_globals[name]
                for name in helper_kernel_names(fn_globals, kernel_name)
            ),
        )

    def compiled_cache_key(
        self, bound_kernel: BoundKernel[Any], compiled_fn: object
    ) -> str | None:
        keys = []
        for cute_kernel in self._compiled_kernels(
            compiled_fn, bound_kernel.kernel.name
        ):
            launchers = getattr(cute_kernel, "_helion_cute_compiled_launchers", {})
            key = next(
                (
                    key
                    for launcher in launchers.values()
                    if (key := getattr(launcher, "_cache_key", None)) is not None
                ),
                None,
            )
            if key is None:
                return None
            keys.append(key)
        if not keys:
            return None
        if len(keys) == 1:
            return keys[0]
        return hashlib.sha256(repr(tuple(keys)).encode("utf-8")).hexdigest()

    def annotate_compiled_module(
        self, module: object, source: str, kernel_name: str
    ) -> None:
        compiled_fn = getattr(module, kernel_name, None)
        kernels = self._compiled_kernels(compiled_fn, kernel_name)
        source_hash = self.rendered_source_hash(source)
        # Shared stage modules retain their own source hash. Two bundles may
        # reuse the same stage while differing in another stage's configuration.
        targets = (
            (compiled_fn,)
            if isinstance(getattr(compiled_fn, "_helion_cute_kernels", None), tuple)
            else (compiled_fn, *kernels)
        )
        for target in targets:
            with contextlib.suppress(AttributeError, TypeError):
                target._helion_cute_source_hash = source_hash  # type: ignore[attr-defined]

    def rendered_source_hash(self, source: str) -> str:
        # What ``annotate_compiled_module`` attaches to the module loaded
        # from ``source``.
        return hashlib.sha256(source.encode("utf-8")).hexdigest()

    def generated_source_hash(self, compiled_fn: object) -> str | None:
        source_hash = getattr(compiled_fn, "_helion_cute_source_hash", None)
        if isinstance(source_hash, str):
            return source_hash
        fn_name = getattr(compiled_fn, "__name__", None)
        if not isinstance(fn_name, str):
            return None
        kernels = self._compiled_kernels(compiled_fn, fn_name)
        # One module, one hash: the kernel proper and its zero-fill kernels
        # carry the same one (``annotate_compiled_module``).
        hashes = {
            getattr(cute_kernel, "_helion_cute_source_hash", None)
            for cute_kernel in kernels
        }
        if len(hashes) != 1:
            return None
        (source_hash,) = hashes
        return source_hash if isinstance(source_hash, str) else None

    def should_deduplicate_generated_sources(self, config_spec: ConfigSpec) -> bool:
        # A candidate is its generated module (``BenchmarkJob`` takes the
        # source and the arguments, never the config), so two configs with one
        # source are one kernel.  Many are: a ``load_eviction_policies`` slot
        # whose load the layout serves from registers, an L2 policy on a
        # packet width without a hinted load, a knob of a pass the config
        # leaves off.
        return True

    def collapses_generated_source_aliases(self, config_spec: ConfigSpec) -> bool:
        # The flash search runs its own alias policy (structural lanes,
        # source quarantine); every other search drops the aliases.
        return not config_spec.cute_flash_search_enabled

    def simplified_selected_config(
        self,
        config_spec: ConfigSpec,
        config: Config,
        same_source: Callable[[Config], bool],
    ) -> Config:
        # A ``load_eviction_policies`` slot is dead when the selected layout
        # serves its load from registers, or when its packet width has no
        # hinted load: the policy leaves no trace in the code.  Which slots
        # those are is decided by the lane passes after codegen, so it is
        # read off renders: every policy reset at once first (one render when
        # all are dead), else in groups, keeping each reset that leaves the
        # source as it is.  A group whose reset changes the source is halved
        # down to its first live slot, and the group size follows the dead
        # and live slots found so far (Hwang's generalized binary splitting,
        # with what was found standing in for the number of live slots it
        # needs): one slot at a time while live slots are as common as dead
        # ones, as the slot-by-slot resets this replaces went, and at most
        # about 2 k log2(n / k) renders for a few (k) live slots among n set
        # ones, where one per slot took n.  (A hinted 2-byte tensor keeps
        # its packets' hint only while all of its slots agree,
        # ``record_element_packet_policy``, so each of its slots is live: a
        # selection that hints such tensors throughout still takes about a
        # render per slot.)  Where resetting a group changes the source
        # exactly when it holds a slot whose reset alone does, every dead
        # slot is reset and every live one kept, as the slot-by-slot resets
        # did.  The load-form knobs the search set for the policies go with
        # them where the source allows.  What is returned is a config
        # ``same_source`` accepted, as it was asked about, or ``config``
        # itself.  Nothing but the answers decides what is asked next, as
        # the contract requires: the search may run this again for each
        # wave of renders.
        policies = config.config.get("load_eviction_policies")
        if not isinstance(policies, list) or not any(policies):
            return config
        from .autotune.config_keys import CUTE_LOAD_HINT_FORM_KEYS

        def with_policies(values: list[object]) -> Config:
            return config.from_dict(
                {**config.config, "load_eviction_policies": [*values]}
            )

        cleared = config.from_dict(
            {
                **{
                    name: value
                    for name, value in config.config.items()
                    if name not in CUTE_LOAD_HINT_FORM_KEYS
                },
                "load_eviction_policies": [""] * len(policies),
            }
        )
        if same_source(cleared):
            return cleared
        # ``cleared`` dropped the form knobs too.  Where the config names
        # one, the policies may all be dead with the knob alive (it also
        # predicates a masked element whose hint the kernel spells out), so
        # resetting every policy is asked about as well.
        forms = any(config.config.get(key) is True for key in CUTE_LOAD_HINT_FORM_KEYS)
        accepted = config
        live = list(policies)

        def reset(group: Sequence[int]) -> bool:
            """Reset the policies of ``group`` where the source allows;
            whether it did."""
            nonlocal accepted, live
            trial = [*live]
            for index in group:
                trial[index] = ""
            # Without a form knob every policy reset is ``cleared``, which
            # is answered.
            if not (forms or any(trial)):
                return False
            candidate = with_policies(trial)
            if not same_source(candidate):
                return False
            live = trial
            accepted = candidate
            return True

        pending = [index for index, policy in enumerate(policies) if policy != ""]
        dead = kept = 0
        while pending:
            ratio = (dead + 1) // (kept + 1)
            group = pending[: 1 << max(0, ratio.bit_length() - 1)]
            settled = set(group)
            if reset(group):
                dead += len(group)
            else:
                # The group holds a live slot: its first one is in the half
                # whose reset changes the source, or past the half whose
                # reset does not (where slots act each on its own).  The
                # slots after it are asked about again.
                while len(group) > 1:
                    half = group[: len(group) // 2]
                    if reset(half):
                        dead += len(half)
                        group = group[len(half) :]
                    else:
                        settled -= set(group[len(half) :])
                        group = half
                kept += 1
            pending = [index for index in pending if index not in settled]
        # A load-form knob the search set for the policies (``open_load_hint_
        # forms``) is dead when no policy that stays needs its form.
        for key in CUTE_LOAD_HINT_FORM_KEYS:
            if accepted.config.get(key) is not True:
                continue
            candidate = config.from_dict(
                {name: value for name, value in accepted.config.items() if name != key}
            )
            if same_source(candidate):
                accepted = candidate
        return accepted

    def classify_autotune_exception(self, err: BaseException) -> str | None:
        # Exceptions raised from inside the cute/cutlass DSL during compile or
        # launch are expected when an invalid config is tried; treat them as
        # benign so the autotuner moves on. Anything else (AssertionError,
        # NameError/TypeError/AttributeError from generated code, ...) is
        # almost certainly a real Helion bug and is surfaced at warn level so
        # it gets noticed without terminating tuning.
        cls = type(err)
        module = getattr(cls, "__module__", "") or ""
        if module.startswith(("cutlass", "cute")):
            return "debug"
        if isinstance(err, Exception):
            return "warn"
        return None

    # Note: this backend intentionally does NOT override get_do_bench /
    # get_interleaved_bench. CUDA-event timing once mis-read CuTe launches
    # (~5ms reported for 250ms kernels) because the pre-compiled-launcher
    # per-call ``@cute.jit`` dispatch path spent ~200ms on the host per
    # launch; with ``_CompiledCuteLauncher`` kernels launch on the Torch
    # current stream and event timing matches synchronized wall-clock timing
    # to <0.1ms on B200 across flash families (including CLC+PDL and
    # multi-second launches). Event timing avoids charging per-launch host
    # overhead to the kernel, which the wall path does.

    def separate_loops(self, bound_kernel: BoundKernel[Any]) -> SeparateLoops | None:
        from .loop_launch_config import loop_launches_of
        from .loop_launches import LoopsInTurn

        if loop_launches_of(bound_kernel.config_spec) is None:
            return None
        return LoopsInTurn(bound_kernel)

    def default_autotuner(
        self, bound_kernel: BoundKernel[Any]
    ) -> tuple[str, Mapping[str, object]] | None:
        """At every effort LoopSearch for a kernel whose top-level loops can launch
        one after another (``separate_loops``); each loop has the search that this
        gives its own kernel. Other kernels have, at ``autotune_effort="quick"``,
        HeuristicSearch with the full
        effort's budget of timed configs (``HEURISTIC_SEARCH_DEFAULTS``, 100),
        under the time budget that ``autotune`` gives an effort below
        ``full``. Two kinds of kernel keep LFBOTreeSearch (``None``):

        - the kernel of a ``torch.distributed`` process group: HeuristicSearch
          has not been run across real ranks;
        - a kernel that another kernel of its sequence runs right behind
          (``benchmark_prelude.followed_in_sequence``, the mark that
          helion.inductor gives a kernel of a compiled graph which the next
          kernel's first call is timed behind, or which the graph calls
          back to back; it is set around this call
          in the process that runs the graph and in the tuner process
          alike, so both build the same search). LFBOTreeSearch's final
          verification (``final_rebenchmark_best``) times the releasing twin
          of such a kernel's fastest finalist and prefers a releasing config
          within a wider band, because the kernel's own timing cannot see
          what its release saves the kernel launched behind it. (A search
          keeps ``cute_pdl`` off for a threaded resident or reload
          reduction sequence, so a finalist that is one has no twin to
          time.)
          HeuristicSearch reads the mark nowhere, and no kernel of the
          measurement behind this default carried it. A helion.inductor
          kernel without the mark, the last or only kernel of its graph
          among them unless the graph calls it back to back, gets the
          answer above.

        The answer chooses the search that runs, not the result a kernel
        uses. An ordinary kernel's cache entry names neither its search nor
        the mark (``local_cache._search_and_timing_policy_hash``; a flash
        kernel's names the search), so a result that a search outside the
        mark stored is a hit under it, and is used as stored, where the
        rest of the key is the same. The key also names the kernels that a
        search is timed behind (``BenchmarkPrelude.fingerprint``): this is
        a graph's first kernel that was tuned on its own, or a later kernel
        whose result was stored behind the same kernels in another graph.
        That was so before this default as well: both searches were
        LFBOTreeSearch then, and the entry of the one outside the mark had
        no releasing twin either. What is new is that such an entry can be
        HeuristicSearch's.

        docs/api/autotuner.md ("The default search at quick effort on
        CuTe") has what was measured, on B200s against LFBOTreeSearch at
        quick effort, and what this default changes for a kernel. The
        measured search is this one run by name at full effort, which
        differs from the default in the effort's re-timing threshold.
        HeuristicSearch reads it in one place, as one term of the cutoff of
        the first readings that are read again when a search changes timers
        (``PopulationBasedSearch._settled_reach``); the section says from
        which readings that term decides.
        ``HELION_AUTOTUNER=LFBOTreeSearch`` is the search that quick effort
        ran until then.
        """
        from ...autotuner.benchmark_prelude import is_followed_in_sequence
        from ...autotuner.effort_profile import HEURISTIC_SEARCH_DEFAULTS

        if self.separate_loops(bound_kernel) is not None:
            return "LoopSearch", {}
        if (
            bound_kernel.settings.autotune_effort != "quick"
            or bound_kernel.env.process_group_name is not None
            or is_followed_in_sequence()
        ):
            return None
        return "HeuristicSearch", dataclasses.asdict(HEURISTIC_SEARCH_DEFAULTS)

    @with_own_settings
    def autotune(
        self,
        bound_kernel: BoundKernel[Any],
        args: Sequence[object],
        *,
        force: bool = True,
        **kwargs: object,
    ) -> Config:
        from . import runtime_hooks
        from .host_values import refuse_an_unheld_search

        # A held bind launches only the calls that its proof is of, a
        # search's among them; asked ahead of everything the search sets up.
        refuse_an_unheld_search(bound_kernel, args)
        # Ahead of the budget below: a start that raises leaves the settings
        # as they are.
        runtime_hooks.begin_search(bound_kernel, args)
        original_budget = bound_kernel.settings.autotune_budget_seconds
        # "full" should mean the search algorithms run to completion unless the
        # caller explicitly provides a budget. Keep the defensive default budget
        # only for cheaper efforts where bounded local iteration is expected.
        if (
            bound_kernel.settings.autotune_budget_seconds is None
            and bound_kernel.settings.autotune_effort != "full"
        ):
            bound_kernel.settings.autotune_budget_seconds = (
                _CUTE_DEFAULT_AUTOTUNE_BUDGET_SECONDS
            )
        try:
            return super().autotune(bound_kernel, args, force=force, **kwargs)
        finally:
            bound_kernel.settings.autotune_budget_seconds = original_budget

    @property
    def function_decorator(self) -> str:
        return "cute.kernel"

    @property
    def constexpr_type(self) -> str:
        return "cutlass.Constexpr"

    def inline_constexpr(self, name: str, value: str) -> str:
        return f"{name} = {value}"

    @property
    def default_launcher_name(self) -> str:
        return "_default_cute_launcher"

    @property
    def library_imports(self) -> dict[str, str]:
        return {
            "math": "import math",
            "operator": "import operator",
            "torch": "import torch",
            "helion": "import helion",
            "hl": "import helion.language as hl",
            "cutlass": "import cutlass",
            "cute": "import cutlass.cute as cute",
            "ir": "from cutlass._mlir import ir",
            "mlir_math": "from cutlass._mlir.dialects import math as mlir_math",
            "_default_cute_launcher": "from helion.runtime import default_cute_launcher as _default_cute_launcher",
            "_cute_check_held_grouped_call": "from helion._compiler.cute.host_values import check_held_grouped_call as _cute_check_held_grouped_call",
            "_cute_checked_block_dims": "from helion._compiler.cute.thread_budget import checked_thread_block_dims as _cute_checked_block_dims",
            "_cute_constant_bits": "from helion._compiler.cute.dtypes import constant_bits as _cute_constant_bits",
            "_next_power_of_2": "from helion._utils import next_power_of_2 as _next_power_of_2",
            "_cute_argreduce_index": "from helion._compiler.cute.reduce_helpers import _cute_argreduce_index",
            "_cute_end_block": "from helion._compiler.cute.device.ptx import end_thread as _cute_end_block",
            "_cute_nan_max": "from helion._compiler.cute.reduce_helpers import _cute_nan_max",
            "_cute_nan_min": "from helion._compiler.cute.reduce_helpers import _cute_nan_min",
            "_cute_warp_reduce_max_redux": (
                "from helion._compiler.cute.reduce_helpers import "
                "_warp_reduce_max_native_fp32 as _cute_warp_reduce_max_redux"
            ),
            "_cute_warp_reduce_min_redux": (
                "from helion._compiler.cute.reduce_helpers import "
                "_warp_reduce_min_native_fp32 as _cute_warp_reduce_min_redux"
            ),
            "_cute_warp_reduce_or_redux": (
                "from helion._compiler.cute.reduce_helpers import "
                "_warp_reduce_or_native as _cute_warp_reduce_or_redux"
            ),
            "_helion_pdl_spread_keep": "from helion._compiler.cute._pdl_spread_runtime import keep_smem_live as _helion_pdl_spread_keep",
            "_cute_select_small_alloc_class": (
                "from helion._compiler.cute.tensormap_alloc_class import "
                "select_small_alloc_class as _cute_select_small_alloc_class"
            ),
            "_cute_aux_copy_layout": "from helion._compiler.cute.aux_copy_layout import select_aux_copy_layout as _cute_aux_copy_layout",
            "_cute_aux_launch_copy_bits": "from helion._compiler.cute.aux_copy_layout import launch_row_copy_bits as _cute_aux_launch_copy_bits",
            "_cute_erf_exact_f32x2": (
                "from helion._compiler.cute.epilogue_helpers import "
                "erf_exact_f32x2 as _cute_erf_exact_f32x2"
            ),
            "_cute_exp_exact_f32x2": (
                "from helion._compiler.cute.epilogue_helpers import "
                "exp_exact_f32x2 as _cute_exp_exact_f32x2"
            ),
            "_cute_stg_v2_f32": (
                "from helion._compiler.cute.device.ptx import "
                "stg_v2_f32 as _cute_stg_v2_f32"
            ),
            "_cute_i8x8_to_bf16x8": (
                "from helion._compiler.cute.tcgen05.prologue_math import "
                "i8x8_to_bf16x8 as _cute_i8x8_to_bf16x8"
            ),
            "_cute_i8x16_to_bf16x16": (
                "from helion._compiler.cute.tcgen05.prologue_math import "
                "i8x16_to_bf16x16 as _cute_i8x16_to_bf16x16"
            ),
            "_cute_u4sym_x8_to_bf16x8": (
                "from helion._compiler.cute.tcgen05.prologue_math import "
                "u4sym_x8_to_bf16x8 as _cute_u4sym_x8_to_bf16x8"
            ),
            "_cute_u4sym_x16_to_bf16x16": (
                "from helion._compiler.cute.tcgen05.prologue_math import "
                "u4sym_x16_to_bf16x16 as _cute_u4sym_x16_to_bf16x16"
            ),
            "_cute_u4_x8_to_bf16x8_bias128": (
                "from helion._compiler.cute.tcgen05.prologue_math import "
                "u4_x8_to_bf16x8_bias128 as _cute_u4_x8_to_bf16x8_bias128"
            ),
            "_cute_u4_x16_to_bf16x16_bias128": (
                "from helion._compiler.cute.tcgen05.prologue_math import "
                "u4_x16_to_bf16x16_bias128 as _cute_u4_x16_to_bf16x16_bias128"
            ),
            "_cute_e4m3x8_to_f32x8": (
                "from helion._compiler.cute.tcgen05.prologue_math import "
                "e4m3x8_to_f32x8 as _cute_e4m3x8_to_f32x8"
            ),
            "_cute_e4m3x16_to_f32x16": (
                "from helion._compiler.cute.tcgen05.prologue_math import "
                "e4m3x16_to_f32x16 as _cute_e4m3x16_to_f32x16"
            ),
            "_cute_f32x8_to_bf16x8": (
                "from helion._compiler.cute.tcgen05.prologue_math import "
                "f32x8_to_bf16x8 as _cute_f32x8_to_bf16x8"
            ),
            "_cute_ldsm_x2_trans_b8": (
                "from helion._compiler.cute.tcgen05.prologue_math import "
                "ldsm_x2_trans_b8 as _cute_ldsm_x2_trans_b8"
            ),
            "_cute_i8x4_word_to_bf16x4": (
                "from helion._compiler.cute.tcgen05.prologue_math import "
                "i8x4_word_to_bf16x4 as _cute_i8x4_word_to_bf16x4"
            ),
            "_cute_e4m3x4_word_to_f32x4": (
                "from helion._compiler.cute.tcgen05.prologue_math import "
                "e4m3x4_word_to_f32x4 as _cute_e4m3x4_word_to_f32x4"
            ),
            "_cute_bf16x4_to_i32x2": (
                "from helion._compiler.cute.tcgen05.prologue_math import "
                "bf16x4_to_i32x2 as _cute_bf16x4_to_i32x2"
            ),
            "_cute_tmem_st_16x256b_x2": (
                "from helion._compiler.cute.tcgen05.prologue_math import "
                "tmem_st_16x256b_x2 as _cute_tmem_st_16x256b_x2"
            ),
            "_cute_cpasync_bulk_s2cluster": (
                "from helion._compiler.cute._flash_runtime import "
                "cpasync_bulk_s2cluster as _cute_cpasync_bulk_s2cluster"
            ),
            "_cute_tma_l2_evict_first": (
                "from helion._compiler.cute.device.ptx import "
                "l2_policy_evict_first as _cute_tma_l2_evict_first"
            ),
            "_cute_tma_l2_evict_last": (
                "from helion._compiler.cute.device.ptx import "
                "l2_policy_evict_last as _cute_tma_l2_evict_last"
            ),
            "_cute_gelu_erf_exact_f32x2": (
                "from helion._compiler.cute.epilogue_helpers import "
                "gelu_erf_exact_f32x2 as _cute_gelu_erf_exact_f32x2"
            ),
            "_cute_gelu_tanh_exact_f32x2": (
                "from helion._compiler.cute.epilogue_helpers import "
                "gelu_tanh_exact_f32x2 as _cute_gelu_tanh_exact_f32x2"
            ),
            "_cute_log1p_exact_f32x2": (
                "from helion._compiler.cute.epilogue_helpers import "
                "log1p_exact_f32x2 as _cute_log1p_exact_f32x2"
            ),
            "_cute_sigmoid_approx_ftz_f32": (
                "from helion._compiler.cute.epilogue_helpers import "
                "sigmoid_approx_ftz_f32 as _cute_sigmoid_approx_ftz_f32"
            ),
            "_cute_bf16_roundtrip_f32x2": (
                "from helion._compiler.cute.epilogue_helpers import "
                "bf16_roundtrip_f32x2 as _cute_bf16_roundtrip_f32x2"
            ),
            "_cute_rounded_mul_f32x2": (
                "from helion._compiler.cute.epilogue_helpers import "
                "rounded_mul_f32x2 as _cute_rounded_mul_f32x2"
            ),
            "_cute_silu_exact_f32x2": (
                "from helion._compiler.cute.epilogue_helpers import "
                "silu_exact_f32x2 as _cute_silu_exact_f32x2"
            ),
            "_cute_tanh_exact_f32x2": (
                "from helion._compiler.cute.epilogue_helpers import "
                "tanh_exact_f32x2 as _cute_tanh_exact_f32x2"
            ),
            "_cute_mma_f16": "from helion._compiler.cute._flash_row_mma_runtime import mma_f16 as _cute_mma_f16",
            "_cute_mma_bf16": "from helion._compiler.cute._flash_row_mma_runtime import mma_bf16 as _cute_mma_bf16",
            "_cute_cp_async_shared_global": (
                "from cutlass.experimental.primitives import "
                "cp_async_shared_global as _cute_cp_async_shared_global"
            ),
            "_cute_stage_cp_async_16": "from helion._compiler.cute.device.ptx import cp_async_16 as _cute_stage_cp_async_16",
            "_cute_ring_cp_async_16": "from helion._compiler.cute._flash_row_mma_runtime import cp_async_16 as _cute_ring_cp_async_16",
            "_cute_ring_cp_async_16_zfill": "from helion._compiler.cute._mma_dag_runtime import cp_async_16_zfill as _cute_ring_cp_async_16_zfill",
            "_cute_ring_ldmatrix_x4": "from helion._compiler.cute._flash_row_mma_runtime import ldmatrix_x4 as _cute_ring_ldmatrix_x4",
            "_cute_ring_lds_b32": "from helion._compiler.cute._mma_dag_runtime import lds_b32 as _cute_ring_lds_b32",
            "_cute_ring_lds_f32": "from helion._compiler.cute._flash_row_mma_runtime import lds_f32 as _cute_ring_lds_f32",
            "_cute_ring_sts_f32": "from helion._compiler.cute._flash_row_mma_runtime import sts_f32 as _cute_ring_sts_f32",
            "_cute_lds_v2_b32": "from helion._compiler.cute._warp_mma_runtime import lds_v2_b32 as _cute_lds_v2_b32",
            "_cute_lds_v4_b32": "from helion._compiler.cute._warp_mma_runtime import lds_v4_b32 as _cute_lds_v4_b32",
            "_cute_sts_v4_b32": "from helion._compiler.cute._warp_mma_runtime import sts_v4_b32 as _cute_sts_v4_b32",
            "_cute_mask_bool_zero_true_u4_b16": "from helion._compiler.cute._warp_mma_runtime import mask_bool_zero_true_u4_b16 as _cute_mask_bool_zero_true_u4_b16",
            "_cute_mask_bool_zero_false_u4_b16": "from helion._compiler.cute._warp_mma_runtime import mask_bool_zero_false_u4_b16 as _cute_mask_bool_zero_false_u4_b16",
            "_cute_mask_range_u4_b16": "from helion._compiler.cute._warp_mma_runtime import mask_range_u4_b16 as _cute_mask_range_u4_b16",
            "_cute_grouped_reduce_shared_tree": "from helion._compiler.cute.reduce_helpers import _cute_grouped_reduce_shared_tree",
            "_cute_grouped_reduce_shared_two_stage": "from helion._compiler.cute.reduce_helpers import _cute_grouped_reduce_shared_two_stage",
            "_cute_grouped_reduce_shared_two_stage_fragment": "from helion._compiler.cute.reduce_helpers import _cute_grouped_reduce_shared_two_stage_fragment",
            "_cute_grouped_reduce_shared_columns": "from helion._compiler.cute.reduce_helpers import _cute_grouped_reduce_shared_columns",
            "_cute_resident_load_vector": "from helion._compiler.cute.resident_reduction_runtime import _cute_resident_load_vector",
            "_cute_resident_store_vector": "from helion._compiler.cute.resident_reduction_runtime import _cute_resident_store_vector",
            "_cute_resident_copy_async": "from helion._compiler.cute.resident_reduction_runtime import _cute_resident_copy_async",
            "_cute_resident_sums": "from helion._compiler.cute.resident_reduction_runtime import _cute_resident_sums",
            "_cute_resident_sums_disjoint": "from helion._compiler.cute.resident_reduction_runtime import _cute_resident_sums_disjoint",
            "_cute_try_paired_sum_cast": "from helion.runtime.cute.paired_sum import try_paired_sum_cast as _cute_try_paired_sum_cast",
            "_cute_try_single_sum_cast": "from helion.runtime.cute.single_sum import try_single_sum_cast as _cute_try_single_sum_cast",
            "_cute_try_full_sum": "from helion.runtime.cute.full_sum import try_full_sum as _cute_try_full_sum",
            "_cute_padded_rows": "from helion.runtime.cute.staged_operand import padded_rows as _cute_padded_rows",
            "_cute_remainder_fill": "from helion._compiler.cute.remainder_fill_runtime import _cute_remainder_fill",
            "_cute_partial_sum_helper": "from helion._compiler.cute.partial_sum_runtime import _cute_partial_sum_helper",
            "_cute_partial_sum_last": "from helion._compiler.cute.partial_sum_runtime import _cute_partial_sum_last",
            "_cute_partial_sum_done": "from helion._compiler.cute.partial_sum_runtime import _cute_partial_sum_done",
            "_cute_partial_sum_release": "from helion._compiler.cute.partial_sum_runtime import _cute_partial_sum_release",
            "_cute_partial_column_sum_vector": "from helion._compiler.cute.partial_sum_runtime import _cute_partial_column_sum_vector",
            "_cute_partial_column_sum_scalar": "from helion._compiler.cute.partial_sum_runtime import _cute_partial_column_sum_scalar",
            "_cute_partial_sum_state": "from helion.runtime.cute.partial_sums import partial_sum_state as _cute_partial_sum_state",
            "_cute_partial_sum_empty_like": "from torch import empty_like as _cute_partial_sum_empty_like",
            "_cute_grouped_reduce_warp": "from helion._compiler.cute.reduce_helpers import _cute_grouped_reduce_warp",
            "_cute_complete_row_tensor_copy": "from helion._compiler.cute.tensor_copy_helpers import _cute_complete_row_tensor_copy",
            "_cute_grouped_reduce_cluster": "from helion._compiler.cute.reduce_helpers import _cute_grouped_reduce_cluster",
            "_cute_grouped_reduce_block": "from helion._compiler.cute.reduce_helpers import _cute_grouped_reduce_block",
            "_cute_grouped_reduce_cluster_warp_online_pair": "from helion._compiler.cute.reduce_helpers import _cute_grouped_reduce_cluster_warp_online_pair",
            "_cute_grouped_reduce_cluster_online_pair": "from helion._compiler.cute.reduce_helpers import _cute_grouped_reduce_cluster_online_pair",
            "_cute_store_shared_remote_x4": "from helion._compiler.cute.cluster_helpers import store_shared_remote_x4 as _cute_store_shared_remote_x4",
            "_cute_cluster_load_remote_f32": "from helion._compiler.cute.cluster_helpers import load_shared_remote_f32 as _cute_cluster_load_remote_f32",
            "_cute_fence_release_shared_cluster": "from helion._compiler.cute.cluster_helpers import fence_release_shared_cluster as _cute_fence_release_shared_cluster",
            "_cute_mbar_arrive_relaxed_cluster": "from helion._compiler.cute.cluster_helpers import mbar_arrive_relaxed_cluster as _cute_mbar_arrive_relaxed_cluster",
            "_cute_mbar_wait_shared_cluster": "from helion._compiler.cute.cluster_helpers import mbar_wait_shared_cluster as _cute_mbar_wait_shared_cluster",
            "_cute_issue_clc_query_nomulticast": "from helion._compiler.cute.clc_helpers import issue_clc_query_nomulticast as _cute_issue_clc_query_nomulticast",
            "_cute_python_mod": "from helion._compiler.cute.integer_helpers import python_mod as _cute_python_mod",
            "_cute_flex_tanh": "from helion._compiler.cute.flex_score_mod_runtime import tanh_f32 as _cute_flex_tanh",
            "_cute_flex_load_vec": "from helion._compiler.cute.flex_score_mod_runtime import load_vec as _cute_flex_load_vec",
            "_cute_flex_load_run": "from helion._compiler.cute.flex_score_mod_runtime import load_run as _cute_flex_load_run",
            "_cute_flex_load_window": "from helion._compiler.cute.flex_score_mod_runtime import load_window as _cute_flex_load_window",
            "_cute_flex_coop_lane": "from helion._compiler.cute.flex_score_mod_runtime import coop_lane_map as _cute_flex_coop_lane",
            "_cute_flex_coop_issue": "from helion._compiler.cute.flex_score_mod_runtime import coop_issue as _cute_flex_coop_issue",
            "_cute_flex_lane_below": "from helion._compiler.cute.flex_score_mod_runtime import lane_below as _cute_flex_lane_below",
            "_cute_flex_lane_limit": "from helion._compiler.cute.flex_score_mod_runtime import lane_limit as _cute_flex_lane_limit",
            "_cute_flex_fmod": "from helion._compiler.cute.flex_score_mod_runtime import fmod as _cute_flex_fmod",
            "_cute_flex_remainder": "from helion._compiler.cute.flex_score_mod_runtime import remainder_float as _cute_flex_remainder",
            "_cute_inline_asm_elementwise": "from helion._compiler.cute.inline_asm_helpers import inline_asm_elementwise as _cute_inline_asm_elementwise",
            "_cute_fp8e4m3fn_to_float32": "from helion._compiler.cute.quantized_helpers import fp8e4m3fn_to_float32 as _cute_fp8e4m3fn_to_float32",
            "_cute_fp8e4m3fn_x2_to_float32": "from helion._compiler.cute.quantized_helpers import fp8e4m3fn_x2_to_float32 as _cute_fp8e4m3fn_x2_to_float32",
            "_cute_simt_gemm_runtime": "import helion._compiler.cute._simt_gemm_runtime as _cute_simt_gemm_runtime",
            "_cute_fold_dot": "from helion._compiler.cute.fold_helpers import fold_dot as _cute_fold_dot",
            "_cute_float4_e2m1fn_x2_to_float32": "from helion._compiler.cute.quantized_helpers import float4_e2m1fn_x2_to_float32 as _cute_float4_e2m1fn_x2_to_float32",
            "_cute_float4_e2m1fn_x16_to_float16": "from helion._compiler.cute.quantized_helpers import float4_e2m1fn_x16_to_float16 as _cute_float4_e2m1fn_x16_to_float16",
            "_cute_float4_e2m1fn_x16_dot_float32": "from helion._compiler.cute.quantized_helpers import float4_e2m1fn_x16_dot_float32 as _cute_float4_e2m1fn_x16_dot_float32",
            "_cute_bfloat16_x16_to_float16": "from helion._compiler.cute.quantized_helpers import bfloat16_x16_to_float16 as _cute_bfloat16_x16_to_float16",
            "_cute_signed_bitfield_to_bf16_packed": "from helion._compiler.cute.vec_utils import signed_bitfield_to_bf16_packed as _cute_signed_bitfield_to_bf16_packed",
            "_cute_signed_bytes_to_bf16_words": "from helion._compiler.cute.vec_utils import signed_bytes_to_bf16_words as _cute_signed_bytes_to_bf16_words",
            "_cute_signed_bytes_to_f16_words": "from helion._compiler.cute.vec_utils import signed_bytes_to_f16_words as _cute_signed_bytes_to_f16_words",
            "_cute_store_u16_vec": "from helion._compiler.cute.vec_utils import store_u16_vec as _cute_store_u16_vec",
            "_cute_realigned_packet_load": "from helion._compiler.cute.realigned_packet_load import realigned_packet_load as _cute_realigned_packet_load",
            "_cute_store_u8_vec": "from helion._compiler.cute.vec_utils import store_u8_vec as _cute_store_u8_vec",
            "_cute_store_u8_vec_l2_evict_last": "from helion._compiler.cute.packet_store_helpers import store_u8_vec_l2_evict_last as _cute_store_u8_vec_l2_evict_last",
            "_cute_store_u8_vec_streaming": "from helion._compiler.cute.packet_store_helpers import store_u8_vec_streaming as _cute_store_u8_vec_streaming",
            "_cute_store_fp8e4m3fn_vec": "from helion._compiler.cute.vec_utils import store_fp8e4m3fn_vec as _cute_store_fp8e4m3fn_vec",
            "_cute_store_fp8e5m2_vec": "from helion._compiler.cute.vec_utils import store_fp8e5m2_vec as _cute_store_fp8e5m2_vec",
            "_cute_store_fp8e4m3fn_vec_l2_evict_last": "from helion._compiler.cute.packet_store_helpers import store_fp8e4m3fn_vec_l2_evict_last as _cute_store_fp8e4m3fn_vec_l2_evict_last",
            "_cute_store_fp8e5m2_vec_l2_evict_last": "from helion._compiler.cute.packet_store_helpers import store_fp8e5m2_vec_l2_evict_last as _cute_store_fp8e5m2_vec_l2_evict_last",
            "_cute_store_u32_vec": "from helion._compiler.cute.vec_utils import store_u32_vec as _cute_store_u32_vec",
            "_cute_store_u64_vec": "from helion._compiler.cute.vec_utils import store_u64_vec as _cute_store_u64_vec",
            "_cute_store_u64_vec_l2_evict_last": "from helion._compiler.cute.packet_store_helpers import store_u64_vec_l2_evict_last as _cute_store_u64_vec_l2_evict_last",
            "_cute_store_u64_vec_streaming": "from helion._compiler.cute.packet_store_helpers import store_u64_vec_streaming as _cute_store_u64_vec_streaming",
            "_cute_red_add_f32_vec": "from helion._compiler.cute.vec_utils import red_add_f32_vec as _cute_red_add_f32_vec",
            "_cute_red_add_f16_vec": "from helion._compiler.cute.vec_utils import red_add_f16_vec as _cute_red_add_f16_vec",
            "_cute_red_add_bf16_vec": "from helion._compiler.cute.vec_utils import red_add_bf16_vec as _cute_red_add_bf16_vec",
            "_cute_column_pack_bf16x2": "from helion._compiler.cute._flash_row_mma_runtime import pack_bf16x2 as _cute_column_pack_bf16x2",
            "_cute_col_sum_unpack_bf16x2": "from helion._compiler.cute._warp_mma_runtime import unpack_bf16x2 as _cute_col_sum_unpack_bf16x2",
            "_cute_col_sum_unpack_f16x2": "from helion._compiler.cute.device.ptx import unpack_f16x2 as _cute_col_sum_unpack_f16x2",
            "_cute_column_unpack_bf16x2": "from helion._compiler.cute._flash_row_mma_runtime import unpack_bf16x2 as _cute_column_unpack_bf16x2",
            "_cute_rank1_pack_bf16x2": "from helion._compiler.cute.single_token_rank1_recurrence import rank1_pack_bf16x2 as _cute_rank1_pack_bf16x2",
            "_cute_rank1_mul_bf16x2": "from helion._compiler.cute.single_token_rank1_recurrence import rank1_mul_bf16x2 as _cute_rank1_mul_bf16x2",
            "_cute_rank1_add_bf16x2": "from helion._compiler.cute.single_token_rank1_recurrence import rank1_add_bf16x2 as _cute_rank1_add_bf16x2",
            "_cute_rank1_fma_bf16x2": "from helion._compiler.cute.single_token_rank1_recurrence import rank1_fma_bf16x2 as _cute_rank1_fma_bf16x2",
            "_cute_rank1_load_u32x2_nc": "from helion._compiler.cute.single_token_rank1_recurrence import rank1_load_u32x2_nc as _cute_rank1_load_u32x2_nc",
            "_cute_rank1_load_f32x4_nc": "from helion._compiler.cute.single_token_rank1_recurrence import rank1_load_f32x4_nc as _cute_rank1_load_f32x4_nc",
            "_cute_rank1_load_f32_nc": "from helion._compiler.cute.single_token_rank1_recurrence import rank1_load_f32_nc as _cute_rank1_load_f32_nc",
            "_cute_rank1_load_u16_nc": "from helion._compiler.cute.single_token_rank1_recurrence import rank1_load_u16_nc as _cute_rank1_load_u16_nc",
            "_cute_rank1_load_i32_nc": "from helion._compiler.cute.single_token_rank1_recurrence import rank1_load_i32_nc as _cute_rank1_load_i32_nc",
            "_cute_rank1_load_i64_nc": "from helion._compiler.cute.single_token_rank1_recurrence import rank1_load_i64_nc as _cute_rank1_load_i64_nc",
            "_cute_rank1_load_u32x4_if_valid": "from helion._compiler.cute.single_token_rank1_recurrence import rank1_load_u32x4_if_valid as _cute_rank1_load_u32x4_if_valid",
            "_cute_rank1_store_u32x4_if_valid": "from helion._compiler.cute.single_token_rank1_recurrence import rank1_store_u32x4_if_valid as _cute_rank1_store_u32x4_if_valid",
            "_cute_rank1_store_u16_or_zero": "from helion._compiler.cute.single_token_rank1_recurrence import rank1_store_u16_or_zero as _cute_rank1_store_u16_or_zero",
            **{helper.name: helper.import_line for helper in PACKET_LOAD_HELPERS},
            "_cute_store_u16x8_l2_evict_last": "from helion._compiler.cute.l2_policy import store_u16x8_l2_evict_last as _cute_store_u16x8_l2_evict_last",
            "_cute_store_u32x4_l2_evict_last": "from helion._compiler.cute.l2_policy import store_u32x4_l2_evict_last as _cute_store_u32x4_l2_evict_last",
            "_cute_store_u16x8_streaming": "from helion._compiler.cute.l2_policy import store_u16x8_streaming as _cute_store_u16x8_streaming",
            "_cute_store_u32x4_streaming": "from helion._compiler.cute.l2_policy import store_u32x4_streaming as _cute_store_u32x4_streaming",
            "_cute_store_scalar_l2_evict_last": "from helion._compiler.cute.l2_policy import store_scalar_l2_evict_last as _cute_store_scalar_l2_evict_last",
            "_cute_store_scalar_l2_evict_first": "from helion._compiler.cute.l2_policy import store_scalar_l2_evict_first as _cute_store_scalar_l2_evict_first",
            "_cute_store_scalar_streaming": "from helion._compiler.cute.l2_policy import store_scalar_streaming as _cute_store_scalar_streaming",
            "_cute_row_slot_load16": "from helion._compiler.cute.row_lookahead_runtime import load_slot_16b as _cute_row_slot_load16",
            "_cute_row_slot_copy16": "from helion._compiler.cute.row_lookahead_runtime import copy_slot_16b as _cute_row_slot_copy16",
            "_cute_row_slot_copy16_evict_first": "from helion._compiler.cute.row_lookahead_runtime import copy_slot_16b_evict_first as _cute_row_slot_copy16_evict_first",
            "_cute_row_slot_copy16_evict_last": "from helion._compiler.cute.row_lookahead_runtime import copy_slot_16b_evict_last as _cute_row_slot_copy16_evict_last",
            "_cute_ctc_stg_u32x4": "from helion._compiler.cute.l2_policy import store_u32x4 as _cute_ctc_stg_u32x4",
            "_cute_ctc_ldg_u32": "from helion._compiler.cute.l2_policy import load_u32_evict_first as _cute_ctc_ldg_u32",
            "_cute_ctc_ldg_u32x2": "from helion._compiler.cute.l2_policy import load_u32x2_evict_first as _cute_ctc_ldg_u32x2",
            "_cute_ctc_ldg_u32x4": "from helion._compiler.cute.l2_policy import load_u32x4_evict_first as _cute_ctc_ldg_u32x4",
            "_cute_ctc_ldg_f32x4_to_e4m3x4": "from helion._compiler.cute.l2_policy import load_f32x4_to_e4m3x4_evict_first as _cute_ctc_ldg_f32x4_to_e4m3x4",
            "_cute_ctc_ldg_f32x2_to_bf16x2": "from helion._compiler.cute.l2_policy import load_f32x2_to_bf16x2_evict_first as _cute_ctc_ldg_f32x2_to_bf16x2",
            "_cute_ctc_ldg_f32x2_to_fp16x2": "from helion._compiler.cute.l2_policy import load_f32x2_to_fp16x2_evict_first as _cute_ctc_ldg_f32x2_to_fp16x2",
            "_cute_store_fp8e4m3fn_vec_streaming": "from helion._compiler.cute.packet_store_helpers import store_fp8e4m3fn_vec_streaming as _cute_store_fp8e4m3fn_vec_streaming",
            "_cute_store_fp8e5m2_vec_streaming": "from helion._compiler.cute.packet_store_helpers import store_fp8e5m2_vec_streaming as _cute_store_fp8e5m2_vec_streaming",
            "_cute_toolkit_grid_sync": "from helion._compiler.cute.cooperative_grid_op import toolkit_grid_sync as _cute_toolkit_grid_sync",
            "_cute_publication_unpack": "from helion._compiler.cute._flash_row_mma_runtime import unpack_bf16x2 as _cute_publication_unpack",
            "_cute_publication_pack": "from helion._compiler.cute._flash_row_mma_runtime import pack_bf16x2 as _cute_publication_pack",
            "_cute_publication_mul": "from helion._compiler.cute.device.ptx import mul_bf16x2 as _cute_publication_mul",
            "_cute_join_active": "from helion._compiler.cute.device.active_phase_barrier import join_active as _cute_join_active",
            "_cute_grid_barrier": "from helion._compiler.cute.grid_barrier import grid_barrier as _cute_grid_barrier",
            "_cute_tmem_store_atom": "from helion._compiler.cute.split_k_exchange import tmem_store_atom as _cute_tmem_store_atom",
            "_cute_lane_value": "from helion._compiler.cute.lane_value import lane_value as _cute_lane_value",
            "_cute_join_cast": "from helion._compiler.cute.join_cast import join_cast as _cute_join_cast",
            "_cute_fold_device_value": "from helion._compiler.cute.fold_valid_groups import device_value as _cute_fold_device_value",
            "_cute_fold_all_hold": "from helion._compiler.cute.fold_valid_groups import all_hold as _cute_fold_all_hold",
            "_cute_warp_mma_s8": "from helion._compiler.cute.warp_int8_mma import MmaS8Op as _cute_warp_mma_s8",
            "_cute_exact_div_bounds_f32": "from helion._compiler.cute.exact_division import exact_div_bounds_f32 as _cute_exact_div_bounds_f32",
            "_cute_exact_div_fast_f32": "from helion._compiler.cute.exact_division import exact_div_fast_f32 as _cute_exact_div_fast_f32",
            "_cute_exact_div_redo_f32": "from helion._compiler.cute.exact_division import exact_div_redo_f32 as _cute_exact_div_redo_f32",
            "_cute_exact_div_fast_f32x2": "from helion._compiler.cute.device.ptx import exact_div_fast_f32x2 as _cute_exact_div_fast_f32x2",
            "_cute_exp_f32x2_parts": "from helion._compiler.cute.device.ptx import exp_f32x2_parts as _cute_exp_f32x2_parts",
            "_cute_erf_f32x2": "from helion._compiler.cute.epilogue_helpers import erf_f32x2 as _cute_erf_f32x2",
            "_cute_ldsm_x4_trans_b16": "from helion._compiler.cute.vec_utils import ldsm_x4_trans_b16 as _cute_ldsm_x4_trans_b16",
            "_cute_log1p_f32x2": "from helion._compiler.cute.epilogue_helpers import log1p_f32x2 as _cute_log1p_f32x2",
            "_cute_tanh_f32x2": "from helion._compiler.cute.epilogue_helpers import tanh_f32x2 as _cute_tanh_f32x2",
            "_cute_half_packet_extremum_f32": "from helion._compiler.cute.device.half_extrema import half_packet_extremum_f32 as _cute_half_packet_extremum_f32",
            "_cute_copysign": "from helion._compiler.cute.copysign import copysign as _cute_copysign",
            **FIXED_POINT_SUM_IMPORTS,
            **FIXED_POINT_FOLD_IMPORTS,
            **COMPENSATED_SUM_IMPORTS,
            **LANE_QUOTIENT_IMPORTS,
            **HALF_ATOMIC_IMPORTS,
            "_cute_atomic_add_slots": "from helion._compiler.cute.atomic_add_slots_runtime import atomic_add_slots as _cute_atomic_add_slots",
            "_cute_hypot": "from helion._compiler.cute.hypot import hypot as _cute_hypot",
            "_cute_atomic_max_float32": "from helion._compiler.cute.atomic_helpers import atomic_max_float32 as _cute_atomic_max_float32",
            "_cute_atomic_min_float32": "from helion._compiler.cute.atomic_helpers import atomic_min_float32 as _cute_atomic_min_float32",
            "_cute_atomic_warp_fetch_add_int32": "from helion._compiler.cute.warp_atomic_runtime import warp_fetch_add_int32 as _cute_atomic_warp_fetch_add_int32",
            "_cute_ld_acquire_gpu_u32": "from helion._compiler.cute.device.ptx import ld_acquire_gpu_u32 as _cute_ld_acquire_gpu_u32",
            "_cute_st_release_gpu_u32": "from helion._compiler.cute.device.ptx import st_release_gpu_u32 as _cute_st_release_gpu_u32",
            "_cute_st_relaxed_gpu_u32": "from helion._compiler.cute.device.ptx import st_relaxed_gpu_u32 as _cute_st_relaxed_gpu_u32",
            "_cute_atom_add_acq_rel_gpu_u32": "from helion._compiler.cute.device.ptx import atom_add_acq_rel_gpu_u32 as _cute_atom_add_acq_rel_gpu_u32",
            "_cute_ld_relaxed_gpu_f32": "from helion._compiler.cute.device.ptx import ld_relaxed_gpu_f32 as _cute_ld_relaxed_gpu_f32",
            "_cute_st_relaxed_gpu_f32": "from helion._compiler.cute.device.ptx import st_relaxed_gpu_f32 as _cute_st_relaxed_gpu_f32",
        }

    def flat_tile_coordinate_expr(
        self, expr: str, count: int | None, *, index_dtype: str
    ) -> str:
        from ..device_function import DeviceFunction
        from .mixed_tile_order import mixed_tile_coordinate_expr

        if count is None or not DeviceFunction.current().config.cute_mixed_tile_order:
            return expr
        return mixed_tile_coordinate_expr(expr, count, index_dtype=index_dtype)

    def program_id_expr(self, dim: int, *, index_dtype: str) -> str:
        if dim == 0:
            from ..device_function import DeviceFunction

            divisor = DeviceFunction.current().cute_state.tcgen05.program_id_divisor
            if divisor > 1:
                # ``tcgen05_split_k``: ``divisor`` consecutive CTAs share one
                # output tile (the split index is ``block_idx % divisor``).
                return f"{index_dtype}(cute.arch.block_idx()[0] // {divisor})"
        return f"{index_dtype}(cute.arch.block_idx()[{dim}])"

    def inductor_matmul_plan(self, facts: MatmulFacts) -> MatmulPlan:
        from .inductor_plan import matmul_plan

        return matmul_plan(facts)

    def inductor_rules_key(self) -> str:
        from .inductor_plan import rules_key

        return rules_key()

    def inductor_op_overrides(self) -> InductorOpOverrides:
        from torch._inductor.codegen.cutedsl.cutedsl_op_overrides import CuteDSLArg
        from torch._inductor.codegen.cutedsl.cutedsl_op_overrides import (
            CuteDSLOpOverrides,
        )
        from torch._inductor.codegen.cutedsl.cutedsl_op_overrides import (
            upcast_compute_type,
        )

        class HelionCuteDSLOpOverrides(CuteDSLOpOverrides):
            @staticmethod
            # pyrefly: ignore [bad-override]
            def isnan(x: CuteDSLArg) -> CuteDSLArg:
                # Ordered values, including infinities and signed zeros, equal
                # themselves. Reuse the typed unordered comparison for NaNs.
                return CuteDSLOpOverrides.ne(x, x)

            @staticmethod
            def _current_node_marked(key: str) -> bool:
                from torch._inductor.virtualized import V

                node = V.current_node
                return node is not None and bool(node.meta.get(key))

            @staticmethod
            def exp(x: CuteDSLArg) -> CuteDSLArg:
                # A float64 exp stays in float64, and there is no float64
                # ex2.approx: it is the exact exp under fast_math too.
                expected = CuteDSLOpOverrides._expected_tensor_val()
                float64 = expected is not None and expected.dtype == torch.float64
                if CuteDSLOpOverrides._get_cse_var(x) is None:
                    x = CuteDSLOpOverrides._cast_expr(
                        str(x), torch.float64 if float64 else torch.float32
                    )
                if HelionCuteDSLOpOverrides._fastmath_on() and not float64:
                    return CuteDSLOpOverrides._apply_unary_op(
                        x,
                        f"cute.math.exp2({{x}} * {CuteDSLOpOverrides.LOG2_E}, fastmath=True)",
                    )
                if HelionCuteDSLOpOverrides._current_node_marked(
                    TEMPLATE_EXP2_META_KEY
                ):
                    # A whole-root template's exp (``TEMPLATE_EXP2_META_KEY``):
                    # the configs it declines compute it as it does.
                    return CuteDSLOpOverrides._apply_unary_op(
                        x, f"cute.math.exp2({{x}} * {CuteDSLOpOverrides.LOG2_E})"
                    )
                # Not the base lowering's exp2(x * log2(e)): rounding the
                # product costs |x| * 2**-24 of relative error, over 60 ulp
                # near the overflow threshold (CUDA's ``__expf``).
                # ``cute.math.exp`` is libdevice's expf, which reduces the
                # argument exactly (eager's and Inductor's ``libdevice.exp``,
                # within 2 ulp) and has no denormal fixup for an FTZ-safe
                # site to skip (see exp2_fastmath.py).
                return CuteDSLOpOverrides._apply_unary_op(x, "cute.math.exp({x})")

            @staticmethod
            def exp2(x: CuteDSLArg) -> CuteDSLArg:
                if (
                    HelionCuteDSLOpOverrides._current_node_marked(
                        FTZ_SAFE_EXP2_META_KEY
                    )
                    or HelionCuteDSLOpOverrides._fastmath_on()
                ):
                    return CuteDSLOpOverrides._apply_unary_op(
                        x, "cute.math.exp2({x}, fastmath=True)"
                    )
                # Not Inductor's exp(x * ln2) decomposition: rounding x * ln2
                # costs |x| * ln(2) * 2**-24 of relative error.
                return CuteDSLOpOverrides._apply_unary_op(x, "cute.math.exp2({x})")

            @staticmethod
            def _fastmath_on() -> bool:
                from ..compile_environment import CompileEnvironment

                return CompileEnvironment.current().settings.fast_math

            @staticmethod
            def constant(value: bool | float, dtype: torch.dtype) -> str:
                from ..compile_environment import CompileEnvironment
                from ..inductor_lowering_extra import keeps_negative_nan_literal
                from .dtypes import round_scalar
                from .handler_ops import reads_constant_in_fp32

                # Above 2**24 fp32 can lose integer bits. Round the operand
                # first, including where the DSL would promote it to Float64.
                if (
                    type(value) is int
                    and abs(value) > 2**24
                    and reads_constant_in_fp32(dtype)
                ):
                    value = round_scalar(value, torch.float32)

                # The DSL types a Python int as Int32, or Int64 outside that
                # range. Eager first converts the scalar to the tensor dtype,
                # wrapping it (x_uint8 % -7 divides by 249). Comparisons need
                # this before promotion: int32(0) < 2**31 compares against
                # -2**31, rather than widening both operands to Int64, and
                # uint32(0) == 2**32 is true. So does arithmetic: an Int64
                # literal makes x_uint32 * 4294967295 an Int64 product.
                # A kernel that computes on unsigned pointer-table members
                # also wraps uint32 literals at comparisons.
                member_values = (
                    dtype is torch.uint32
                    and cute_env_state(
                        CompileEnvironment.current()
                    ).uses_unsigned_member_values
                )
                if isinstance(value, int) and (
                    dtype in _NARROW_INTEGER_DTYPES
                    or (
                        dtype in _INT32_WIDE_INTEGER_DTYPES
                        and not member_values
                        and not -(2**31) <= value < 2**31
                    )
                    or (
                        member_values
                        and not 0 <= value < 2**31
                        and (expected := CuteDSLOpOverrides._expected_tensor_val())
                        is not None
                        and expected.dtype is torch.bool
                    )
                ):
                    bits = torch.iinfo(dtype).bits
                    value &= (1 << bits) - 1
                    if dtype.is_signed and value >= 1 << (bits - 1):
                        value -= 1 << bits
                    # Inductor's table of DSL types has no uint32.
                    return f"{self.dtype_str(dtype)}({value!r})"
                if member_values and type(value) is int and not 0 <= value < 2**31:
                    # Keep the former arithmetic carrier at subsequent raw
                    # joins. A literal that originally needed Int64 can hold
                    # every wrapped uint32 value in that same signed type.
                    if not -(2**31) <= value < 2**31:
                        return f"cutlass.Int64({value % (2**32)})"
                if keeps_negative_nan_literal(value):
                    return "-float('nan')"
                if _is_negative_zero(value):
                    return CuteDSLOpOverrides._cast_expr(
                        self.scalar_literal_expr(value), dtype
                    )
                if type(value) is float and dtype in (
                    torch.float32,
                    torch.float16,
                    torch.bfloat16,
                ):
                    # Beside numbers alone the DSL computes with the double.
                    from ..device_function import DeviceFunction
                    from ..device_function import NoCurrentFunction
                    from .handler_ops import number_operand_in_fp32

                    try:
                        device_function = DeviceFunction.current()
                    except NoCurrentFunction:
                        pass
                    else:
                        value = number_operand_in_fp32(value, device_function, dtype)
                return CuteDSLOpOverrides.constant(value, dtype)

            @staticmethod
            def mul(a: CuteDSLArg, b: CuteDSLArg) -> CuteDSLArg:
                from torch._inductor.virtualized import V

                from .scalar_recipe_rounding import FP32_MULTIPLY_ROUNDING_EXPR
                from .scalar_recipe_rounding import FP32_MULTIPLY_ROUNDING_META_KEY
                from .scalar_recipe_rounding import NARROW_MULTIPLY_ROUNDING_EXPR
                from .scalar_recipe_rounding import NARROW_MULTIPLY_ROUNDING_META_KEY

                node = V.current_node
                expected = CuteDSLOpOverrides._expected_tensor_val()
                if isinstance(node, torch.fx.Node):
                    # A product of numbers in a power that eager multiplies
                    # out is rounded to the dtype, as eager rounds each one.
                    from ..device_function import DeviceFunction
                    from ..device_function import NoCurrentFunction
                    from .handler_ops import product_in_a_power_of_a_number

                    try:
                        device_function = DeviceFunction.current()
                    except NoCurrentFunction:
                        pass
                    else:
                        product = product_in_a_power_of_a_number(
                            node, str(a), str(b), device_function
                        )
                        if product is not None:
                            return CuteDSLOpOverrides._apply_binary_op(
                                a, b, ast.unparse(product)
                            )
                if (
                    not HelionCuteDSLOpOverrides._fastmath_on()
                    and isinstance(node, torch.fx.Node)
                    and node.meta.get(NARROW_MULTIPLY_ROUNDING_META_KEY)
                    and expected is not None
                    and expected.dtype in NARROW_MULTIPLY_ROUNDING_EXPR
                ):
                    # The 16-bit product ``narrow_exact_products`` made of an
                    # explicitly rounded FP32 product and its cast: ``mul.rn``
                    # in the dtype keeps the single rounding and, like the
                    # FP32 form, cannot be contracted into an FMA.
                    return CuteDSLOpOverrides._apply_binary_op(
                        a, b, NARROW_MULTIPLY_ROUNDING_EXPR[expected.dtype]
                    )
                if (
                    not HelionCuteDSLOpOverrides._fastmath_on()
                    and isinstance(node, torch.fx.Node)
                    and node.meta.get(FP32_MULTIPLY_ROUNDING_META_KEY)
                    and expected is not None
                    and expected.dtype == torch.float32
                ):
                    # A separately rounded multiply must not contract with a
                    # later add across its narrowing cast: a recipe moved to
                    # its own launch, or a product an explicit cast rounds
                    # before more arithmetic (``mark_narrowed_fp32_multiplies``).
                    return CuteDSLOpOverrides._apply_binary_op(
                        a, b, FP32_MULTIPLY_ROUNDING_EXPR
                    )
                return CuteDSLOpOverrides.mul(a, b)

            @staticmethod
            def _computation_dtype() -> tuple[torch.fx.Node | None, torch.dtype | None]:
                """The FX node being lowered and the dtype it computes in
                (``division_dtype``, which is not about divisions only):
                fp32 for a compound operation of 16-bit floats, which is
                lowered on operands widened to fp32
                (``compound_sixteen_bit_dtype``).  ``(None, None)`` outside
                a node."""
                from torch._inductor.virtualized import V

                from ..inductor_lowering import computes_in_fp32
                from ..inductor_lowering import division_dtype

                node = V.current_node
                if not isinstance(node, torch.fx.Node):
                    return None, None
                if computes_in_fp32(node):
                    return node, torch.float32
                return node, division_dtype(node)

            @staticmethod
            # pyrefly: ignore [bad-override]
            def mul_rn(a: CuteDSLArg, b: CuteDSLArg) -> CuteDSLArg:
                """The product a lowering rounds before it uses it, for a
                node that computes in fp32 or fp64.

                ``ops.mul_rn`` is the product of ``torch.addcmul`` with a
                ``value`` other than 1, ``fma(value, mul_rn(y, z), x)``:
                eager rounds ``y * z`` and fuses the scaling with the sum.
                The base lowering is a plain ``*``, which the device compiler
                may fuse instead: NVVM folds ``fma(-1, y * z, x)`` to
                ``x - y * z`` and contracts that into ``fma(-y, z, x)``, the
                unrounded product.  ``mul.rn`` is not contracted.

                As for ``fma``, the dtype is the one the node computes in.
                ``fast_math`` keeps the plain product, and so does a floor
                division's product with a host scalar's reciprocal, which
                NVVM leaves as it is (its quotients are eager's on a B200).
                """
                from ..inductor_lowering import rounds_its_quotient
                from .scalar_recipe_rounding import FP32_MULTIPLY_ROUNDING_EXPR

                node, dtype = HelionCuteDSLOpOverrides._computation_dtype()
                if (
                    HelionCuteDSLOpOverrides._fastmath_on()
                    or dtype not in (torch.float32, torch.float64)
                    or (node is not None and rounds_its_quotient(node))
                ):
                    return HelionCuteDSLOpOverrides.mul(a, b)
                if dtype == torch.float32:
                    return CuteDSLOpOverrides._apply_binary_op(
                        a, b, FP32_MULTIPLY_ROUNDING_EXPR
                    )
                return CuteDSLOpOverrides._apply_binary_op(
                    a,
                    b,
                    "cute.math.mul(cutlass.Float64({a}), cutlass.Float64({b}), "
                    "rounding=cute.math.RoundingMode.NEAREST_EVEN)",
                )

            @staticmethod
            def _unary_math(x: CuteDSLArg, name: str) -> CuteDSLArg:
                suffix = (
                    ", fastmath=True" if HelionCuteDSLOpOverrides._fastmath_on() else ""
                )
                return CuteDSLOpOverrides._apply_unary_op(
                    x, f"cute.math.{name}({{x}}{suffix})"
                )

            @staticmethod
            def sqrt(x: CuteDSLArg) -> CuteDSLArg:
                return HelionCuteDSLOpOverrides._unary_math(x, "sqrt")

            @staticmethod
            def log(x: CuteDSLArg) -> CuteDSLArg:
                return HelionCuteDSLOpOverrides._unary_math(x, "log")

            @staticmethod
            def log2(x: CuteDSLArg) -> CuteDSLArg:
                return HelionCuteDSLOpOverrides._unary_math(x, "log2")

            @staticmethod
            def log10(x: CuteDSLArg) -> CuteDSLArg:
                return HelionCuteDSLOpOverrides._unary_math(x, "log10")

            @staticmethod
            def cos(x: CuteDSLArg) -> CuteDSLArg:
                return HelionCuteDSLOpOverrides._unary_math(x, "cos")

            @staticmethod
            def sin(x: CuteDSLArg) -> CuteDSLArg:
                return HelionCuteDSLOpOverrides._unary_math(x, "sin")

            @staticmethod
            def tan(x: CuteDSLArg) -> CuteDSLArg:
                return HelionCuteDSLOpOverrides._unary_math(x, "tan")

            @staticmethod
            def acos(x: CuteDSLArg) -> CuteDSLArg:
                return HelionCuteDSLOpOverrides._unary_math(x, "acos")

            @staticmethod
            def asin(x: CuteDSLArg) -> CuteDSLArg:
                return HelionCuteDSLOpOverrides._unary_math(x, "asin")

            @staticmethod
            def atan(x: CuteDSLArg) -> CuteDSLArg:
                return HelionCuteDSLOpOverrides._unary_math(x, "atan")

            @staticmethod
            # pyrefly: ignore [bad-override]
            def sinh(x: CuteDSLArg) -> CuteDSLArg:
                return HelionCuteDSLOpOverrides._unary_math(x, "sinh")

            @staticmethod
            # pyrefly: ignore [bad-override]
            def cosh(x: CuteDSLArg) -> CuteDSLArg:
                return HelionCuteDSLOpOverrides._unary_math(x, "cosh")

            @staticmethod
            # pyrefly: ignore [bad-override]
            def asinh(x: CuteDSLArg) -> CuteDSLArg:
                return HelionCuteDSLOpOverrides._unary_math(x, "asinh")

            @staticmethod
            # pyrefly: ignore [bad-override]
            def acosh(x: CuteDSLArg) -> CuteDSLArg:
                return HelionCuteDSLOpOverrides._unary_math(x, "acosh")

            @staticmethod
            # pyrefly: ignore [bad-override]
            def atanh(x: CuteDSLArg) -> CuteDSLArg:
                return HelionCuteDSLOpOverrides._unary_math(x, "atanh")

            @staticmethod
            def atan2(a: CuteDSLArg, b: CuteDSLArg) -> CuteDSLArg:
                suffix = (
                    ", fastmath=True" if HelionCuteDSLOpOverrides._fastmath_on() else ""
                )
                return CuteDSLOpOverrides._apply_binary_op(
                    a, b, f"cute.math.atan2({{a}}, {{b}}{suffix})"
                )

            @staticmethod
            # pyrefly: ignore [bad-override]
            def copysign(a: CuteDSLArg, b: CuteDSLArg) -> CuteDSLArg:
                # Both operands take the compute type: a Python number
                # operand is untyped.
                expected = CuteDSLOpOverrides._expected_tensor_val()
                result_dtype = expected.dtype if expected is not None else None
                dtype = upcast_compute_type(result_dtype or torch.float32)
                mag = CuteDSLOpOverrides._cast_expr("{a}", dtype)
                sign = CuteDSLOpOverrides._cast_expr("{b}", dtype)
                # cute.math.copysign gives a NaN magnitude the canonical
                # positive NaN, which is what eager's rounding of a 16-bit
                # result gives; at fp32/fp64 eager keeps the copied sign.
                function = (
                    "cute.math.copysign"
                    if result_dtype in (torch.float16, torch.bfloat16)
                    else "_cute_copysign"
                )
                return CuteDSLOpOverrides._apply_binary_op(
                    a, b, f"{function}({mag}, {sign})"
                )

            @staticmethod
            # pyrefly: ignore [bad-override]
            def hypot(a: CuteDSLArg, b: CuteDSLArg) -> CuteDSLArg:
                # CuTe DSL has no hypot.  The helper is the CUDA math
                # library's routine, eager's, in the compute type; a 16-bit
                # result is its fp32 result rounded (FP32_FALLBACK_OPS_BINARY).
                expected = CuteDSLOpOverrides._expected_tensor_val()
                result_dtype = expected.dtype if expected is not None else None
                dtype = upcast_compute_type(result_dtype or torch.float32)
                return CuteDSLOpOverrides._apply_binary_op(
                    a,
                    b,
                    f"_cute_hypot({CuteDSLOpOverrides._cast_expr('{a}', dtype)}, "
                    f"{CuteDSLOpOverrides._cast_expr('{b}', dtype)})",
                )

            @staticmethod
            def erf(x: CuteDSLArg) -> CuteDSLArg:
                return HelionCuteDSLOpOverrides._unary_math(x, "erf")

            # Inductor decomposes erfc, expm1 and log1p into 1 - erf(x),
            # exp(x) - 1 and log(1 + x), which cancel catastrophically for
            # large x (erfc) and for x near 0 (expm1, log1p).

            @staticmethod
            # pyrefly: ignore [bad-override]
            def erfc(x: CuteDSLArg) -> CuteDSLArg:
                return HelionCuteDSLOpOverrides._unary_math(x, "erfc")

            @staticmethod
            # pyrefly: ignore [bad-override]
            def expm1(x: CuteDSLArg) -> CuteDSLArg:
                return HelionCuteDSLOpOverrides._unary_math(x, "expm1")

            @staticmethod
            # pyrefly: ignore [bad-override]
            def log1p(x: CuteDSLArg) -> CuteDSLArg:
                return HelionCuteDSLOpOverrides._unary_math(x, "log1p")

            @staticmethod
            # pyrefly: ignore [bad-override]
            def floor(x: CuteDSLArg) -> CuteDSLArg:
                return CuteDSLOpOverrides._apply_unary_op(x, "cute.math.floor({x})")

            @staticmethod
            # pyrefly: ignore [bad-override]
            def ceil(x: CuteDSLArg) -> CuteDSLArg:
                return CuteDSLOpOverrides._apply_unary_op(x, "cute.math.ceil({x})")

            @staticmethod
            # pyrefly: ignore [bad-override]
            def trunc(x: CuteDSLArg) -> CuteDSLArg:
                return CuteDSLOpOverrides._apply_unary_op(x, "cute.math.trunc({x})")

            @staticmethod
            # pyrefly: ignore [bad-override]
            def round(x: CuteDSLArg) -> CuteDSLArg:
                # torch.round rounds half to even (libdevice.nearbyint in triton).
                return CuteDSLOpOverrides._apply_unary_op(x, "cute.math.roundeven({x})")

            @staticmethod
            # pyrefly: ignore [bad-override]
            def fma(x: CuteDSLArg, y: CuteDSLArg, z: CuteDSLArg) -> CuteDSLArg:
                """``x * y + z`` rounded once, for a node that computes in fp32
                or fp64.

                ``ops.fma`` is what Inductor lowers ``torch.addcmul``,
                ``add`` with ``alpha``, ``addcdiv`` with a value and
                ``prims.fma`` to on a CUDA device, and its Triton form is
                ``tl.fma``.  The base ``add(mul(x, y), z)`` is a separate
                product and sum in the source, which NVVM and ptxas contract
                or not: where the addend is a product too (the softmax
                backward's ``fma(-p, total, grad * p)``) they may fuse that
                one and round this.

                The dtype is the one the node computes in
                (``division_dtype``, which is not about divisions only):
                ``x.add_(y, alpha=2)`` with an fp32 ``x`` and an fp64 ``y``
                is an fp64 fma whose result alone is cast to fp32.

                Like integers, two forms keep the base lowering:

                * a bf16 or fp16 computation.  ``cute.math.fma`` of 16-bit
                  operands is the fp32 fma of the widened operands, and
                  rounding that to the dtype rounds twice (Inductor's
                  result, and eager CUDA's for ``addcmul``).  A product and
                  sum in the dtype is contracted to one 16-bit fma, which
                  rounds once, as ``tl.fma`` of 16-bit operands does.  Which
                  product that fma fuses when the addend is a product too
                  stays the assembler's choice there.
                * ``torch.add(x, 2.5, alpha=0.3)`` in fp32, whose
                  multiplicands are both Python scalars: their product is
                  folded in double precision when the kernel is traced and
                  one add remains, where the fma multiplies by ``alpha``
                  rounded to fp32 (eager CUDA's result).  In fp64 neither
                  scalar is rounded: it is the fma, eager's result, where
                  the folded sum would add the rounded product.

                A compound operation of 16-bit floats is no 16-bit
                computation: its lowering widens the operands to fp32 and
                rounds the fp32 result (``compound_sixteen_bit_dtype``), so
                the fma of ``torch.addcmul(x, y, z, value=0.5)`` or of
                ``torch.addcdiv`` with a value is the fp32 one, as in
                eager's kernels.
                """
                node, dtype = HelionCuteDSLOpOverrides._computation_dtype()
                # A Python scalar as the second argument is ``add``'s
                # ``other``, beside its scalar ``alpha``: the other nodes
                # that reach ``ops.fma`` take tensors there.  With a scalar
                # kernel argument for ``alpha`` (``torch.sub(x, 2.5,
                # alpha=s)``) nothing is folded.
                if (
                    node is None
                    or dtype is None
                    or dtype not in (torch.float32, torch.float64)
                    or (
                        dtype == torch.float32
                        and isinstance(node.args[1], (int, float))
                        and isinstance(node.kwargs.get("alpha", 1), (int, float))
                        and not isinstance(node.args[-1], torch.fx.Node)
                    )
                ):
                    # pyrefly: ignore [bad-argument-type]
                    return CuteDSLOpOverrides.fma(x, y, z)
                operands = [
                    CuteDSLOpOverrides._cast_expr(
                        CuteDSLOpOverrides._as_expr(operand), dtype
                    )
                    for operand in (x, y, z)
                ]
                if (
                    node.target is torch.ops.prims.fma.default
                    and isinstance(node.args[0], torch.fx.Node)
                    and node.args[0].target is torch.ops.aten.neg.default
                ):
                    # ``fma(-p, t, c)`` as ``fma(p, -t, c)``, the same value
                    # bit for bit, where ``-(-p)`` folds back to ``p``: NVVM
                    # moves the negation of a quotient ``p = e / s`` into its
                    # dividend, and ``(-e) / s`` no longer shares the division
                    # with the other uses of ``p`` (the softmax backward's
                    # ``fma(-p, total, grad * p)`` recomputes ``p``).
                    operands[0] = f"-{operands[0]}"
                    operands[1] = f"-{operands[1]}"
                return f"cute.math.fma({', '.join(operands)})"

            @staticmethod
            def tanh(x0: CuteDSLArg) -> CuteDSLArg:
                return HelionCuteDSLOpOverrides._unary_math(x0, "tanh")

            @staticmethod
            # pyrefly: ignore [bad-override]
            def sigmoid(x: CuteDSLArg) -> CuteDSLArg:
                expected = CuteDSLOpOverrides._expected_tensor_val()
                if expected is not None and expected.dtype == torch.float64:
                    # There is no float64 ex2.approx (the f64 rcp.approx is a
                    # coarse approximation), and the fp32 contract below
                    # would round the result to fp32: compute a float64
                    # sigmoid in float64, as eager torch.sigmoid does, the
                    # IEEE quotient of the float64 exp.
                    if CuteDSLOpOverrides._get_cse_var(x) is None:
                        x = CuteDSLOpOverrides._cast_expr(str(x), torch.float64)
                    return CuteDSLOpOverrides._apply_unary_op(
                        x, "1.0 / (1.0 + cute.math.exp(-({x})))"
                    )
                # EX2.APPROX and one MUFU.RCP of the scaled denominator, with
                # the bits of triton's default tl.sigmoid (``ex2.approx`` and
                # ``div.full(1, d)``) for every fp32 input: see
                # ``SIGMOID_TEMPLATE``.  The base lowering's division
                # (``div.full.f32``, or under ``cute_exact_division`` the
                # IEEE one, a ~20-instruction BRANCHY SASS expansion with a
                # BSSY/BSYNC reconvergence per element) buys no accuracy
                # here: sigmoid's error is dominated by the shared x*log2e
                # argument rounding, and both forms measure max 64 ulp /
                # mean 3.5 ulp vs an fp64 reference on [-87, 87] (identical
                # distributions), with specials preserved (nan->nan,
                # +-inf->1/0, saturation->0) and denormal outputs kept, as
                # triton keeps them.
                x_cse = CuteDSLOpOverrides._get_cse_var(x)
                if x_cse is not None:
                    x_fp32: CuteDSLArg = CuteDSLOpOverrides.to_dtype(
                        x_cse,
                        torch.float32,
                        use_compute_types=False,
                    )
                else:
                    x_fp32 = CuteDSLOpOverrides._cast_expr(str(x), torch.float32)
                result = CuteDSLOpOverrides._apply_unary_op(
                    x_fp32,
                    SIGMOID_TEMPLATE,
                )
                expected_dtype = expected.dtype if expected is not None else None
                if expected_dtype is not None and expected_dtype != torch.float32:
                    result_cse = CuteDSLOpOverrides._get_cse_var(result)
                    if result_cse is not None:
                        return CuteDSLOpOverrides.to_dtype(
                            result_cse,
                            expected_dtype,
                            use_compute_types=False,
                        )
                    return CuteDSLOpOverrides._cast_expr(str(result), expected_dtype)
                return result

            @staticmethod
            def truediv(a: CuteDSLArg, b: CuteDSLArg) -> CuteDSLArg:
                """Divide as the Triton backend does.

                A 32-bit or 16-bit float ``/`` is ``div.full.f32``, what
                Triton's ``/`` compiles to: within 2 ulp over the full range
                and without a slow path (ptxas scales the operands, takes the
                divisor's reciprocal and multiplies, and hoists the
                reciprocal of a loop-invariant divisor itself).  The
                generated code spells it ``/``: the launcher compiles every
                CuTe kernel with libNVVM's ``-prec-div=0``
                (``helion.runtime.cute.compile_cache``), so the divisions the
                fused templates and the vector lanes emit round the same way.
                ``Settings.cute_exact_division`` compiles the kernel with the
                IEEE ``div.rn.f32`` instead, and float64 is IEEE under both.

                Under ``fast_math`` an fp32 quotient is ``div.approx.ftz``
                (Triton's ``fast_dividef``): an NVVM intrinsic that only
                accepts fp32 scalars, so the other dtypes keep ``/``.

                A quotient its node truncates or floors is the IEEE one in
                every mode: one wrong last bit there is a whole unit in the
                result (``div.full`` gives 33 / 33 just below 1, which
                truncates to 0).  The shared lowering asks
                ``CuteHandlerOpOverrides.div_rn`` for it, an intrinsic that
                no division option and no ``fast_math`` rewrite changes, so
                such a quotient arrives here only when it is computed in
                float64 (``division_dtype``: the operands of ``x.div_(y)``
                with a float64 ``y`` are float64 whatever the dtype of
                ``x``).  A float64 division is IEEE as it is, but under
                ``fast_math`` the reciprocal hoist turns a ``/`` by a
                loop-invariant divisor into a multiply, and 49 * (1 / 49)
                truncates to 0 in float64 too: this quotient is spelled as
                the call ``cute.math.div``, the same division, which that
                pass does not rewrite.

                ``cute.math.div`` takes two operands of one type, and reads
                a number literal as an fp32 or an int32 where ``/`` converts
                it: both calls spell their operands in the dtype they divide
                in (``x / 3`` under ``fast_math`` did not compile).
                """
                from torch._inductor.virtualized import V

                from ..inductor_lowering import division_dtype
                from ..inductor_lowering import rounds_its_quotient

                b = HelionCuteDSLOpOverrides._zero_divisor_of_numbers(a, b)
                node = V.current_node
                dtype = (
                    division_dtype(node) if isinstance(node, torch.fx.Node) else None
                )
                if dtype == torch.float64 and rounds_its_quotient(node):
                    return CuteDSLOpOverrides._apply_binary_op(
                        a,
                        b,
                        "cute.math.div(cutlass.Float64({a}), cutlass.Float64({b}))",
                    )
                if HelionCuteDSLOpOverrides._fastmath_on() and dtype == torch.float32:
                    return CuteDSLOpOverrides._apply_binary_op(
                        a,
                        b,
                        "cute.math.div(cutlass.Float32({a}), cutlass.Float32({b}), "
                        "approx=True, ftz=True)",
                    )
                return CuteDSLOpOverrides.truediv(a, b)

            @staticmethod
            # pyrefly: ignore [bad-override]
            def isinf(x: CuteDSLArg) -> CuteDSLArg:
                return CuteDSLOpOverrides._apply_unary_op(x, "cute.math.isinf({x})")

            @staticmethod
            # pyrefly: ignore [bad-override]
            def sign(x: CuteDSLArg) -> CuteDSLArg:
                # ``(x > 0) - (x < 0)``: NaN and -0.0 map to +0 like torch.sign.
                expected = CuteDSLOpOverrides._expected_tensor_val()
                dtype = expected.dtype if expected is not None else torch.float32
                if dtype == torch.bool:
                    return x
                positive = CuteDSLOpOverrides._cast_expr("(({x}) > 0)", dtype)
                negative = CuteDSLOpOverrides._cast_expr("(({x}) < 0)", dtype)
                return CuteDSLOpOverrides._apply_unary_op(
                    x, f"({positive} - {negative})"
                )

            @staticmethod
            def _nonzero_divisor(b: CuteDSLArg) -> CuteDSLArg:
                # Integer division by zero is undefined behavior, and a
                # masked-off lane's divisor is its load's zero fill: the
                # compiler then drops the masks on that lane's loads and
                # stores, which write out of bounds.  Divide such a lane by
                # one (eager leaves a zero integer divisor undefined on CUDA).
                from torch._inductor.virtualized import V

                from ..compile_environment import CompileEnvironment

                expected = CuteDSLOpOverrides._expected_tensor_val()
                if expected is None or expected.dtype.is_floating_point:
                    return b
                # A provably nonzero divisor (``x // 2``, ``tile.index %
                # tile.block_size``) needs no guard.
                args = V.current_node.args
                source = args[1] if len(args) > 1 else None
                divisor = (
                    source.meta.get("val")
                    if isinstance(source, torch.fx.Node)
                    else source
                )
                env = CompileEnvironment.current()
                if cute_env_state(env).uses_unsigned_member_values:
                    from ..inductor_lowering import division_dtype

                    dtype = division_dtype(V.current_node)
                    if (
                        type(divisor) is int
                        and dtype is not None
                        and not (
                            dtype.is_floating_point
                            or dtype.is_complex
                            or dtype is torch.bool
                        )
                    ):
                        if divisor % (1 << torch.iinfo(dtype).bits):
                            return b
                elif (
                    type(divisor) is int
                    and divisor != 0
                    or isinstance(divisor, torch.SymInt)
                    and env.known_nonnegative(sympy.Add(divisor._sympy_(), -1))
                ):
                    return b
                # The divisor's DSL type can differ from the FX dtype (index
                # math on Int64 shape arguments).
                return CuteDSLOpOverrides._apply_unary_op(
                    b, "(({x}) if ({x}) != 0 else _cute_join_cast(1, {x}))"
                )

            @staticmethod
            def floordiv(a: CuteDSLArg, b: CuteDSLArg) -> CuteDSLArg:
                b = HelionCuteDSLOpOverrides._nonzero_divisor(b)
                return CuteDSLOpOverrides._apply_binary_op(a, b, "(({a}) // ({b}))")

            @staticmethod
            # pyrefly: ignore [bad-override]
            def truncdiv(a: CuteDSLArg, b: CuteDSLArg) -> CuteDSLArg:
                # The DSL's integer // floors; a minus its C remainder is an
                # exact multiple of b, which floors and truncates alike.
                from torch._inductor.virtualized import ops

                return ops.floordiv(ops.sub(a, ops.mod(a, b)), b)

            @staticmethod
            def _zero_divisor_of_numbers(a: CuteDSLArg, b: CuteDSLArg) -> CuteDSLArg:
                """``b``, the divisor of a float division or remainder of
                ``a``, or a zero of the kernel in its place where both are
                numbers to the DSL and ``b`` is zero: the DSL would divide
                them itself, in Python, which raises
                (``handler_ops.zero_divisor_of_numbers``).

                The rule reads the device function's graph and statements.
                A printer that is called for no device function (the
                score-mod emulation of the flex attention kernels prints
                its own graph) has neither: its divisor is left as it is."""
                from torch._inductor.virtualized import V

                from ..device_function import DeviceFunction
                from ..device_function import NoCurrentFunction
                from .handler_ops import zero_divisor_of_numbers

                node = V.current_node
                expected = CuteDSLOpOverrides._expected_tensor_val()
                if (
                    not isinstance(node, torch.fx.Node)
                    or expected is None
                    or not expected.dtype.is_floating_point
                ):
                    return b
                try:
                    device_function = DeviceFunction.current()
                except NoCurrentFunction:
                    return b
                dividend = ast.parse(str(a), mode="eval").body
                divisor = ast.parse(str(b), mode="eval").body
                zero = zero_divisor_of_numbers(
                    node, dividend, divisor, device_function, expected.dtype
                )
                return b if zero is None else ast.unparse(zero)

            @staticmethod
            def _remainder_of_numbers(
                a: CuteDSLArg, b: CuteDSLArg, floored: bool = False
            ) -> str | None:
                """The text of the remainder of ``a`` by ``b`` where both
                are numbers to the DSL, which would compute Python's ``%``
                of them, with the divisor's sign and of their doubles: the
                device's remainder, or ``floored`` ``torch.remainder``'s
                (``handler_ops.remainder_of_numbers``).  None for values of
                the kernel, whose ``%`` is the device's, and for a printer
                without a device function."""
                from torch._inductor.virtualized import V

                from ..device_function import DeviceFunction
                from ..device_function import NoCurrentFunction
                from .handler_ops import remainder_of_numbers

                node = V.current_node
                if not isinstance(node, torch.fx.Node):
                    return None
                try:
                    device_function = DeviceFunction.current()
                except NoCurrentFunction:
                    return None
                dividend = ast.parse(str(a), mode="eval").body
                divisor = ast.parse(str(b), mode="eval").body
                return remainder_of_numbers(
                    node, dividend, divisor, device_function, floored
                )

            @staticmethod
            def mod(a: CuteDSLArg, b: CuteDSLArg) -> CuteDSLArg:
                b = HelionCuteDSLOpOverrides._nonzero_divisor(b)
                b = HelionCuteDSLOpOverrides._zero_divisor_of_numbers(a, b)
                text = HelionCuteDSLOpOverrides._remainder_of_numbers(a, b)
                return CuteDSLOpOverrides._apply_binary_op(
                    a, b, "(({a}) % ({b}))" if text is None else text
                )

            @staticmethod
            # pyrefly: ignore [bad-override]
            def fmod(a: CuteDSLArg, b: CuteDSLArg) -> CuteDSLArg:
                # ``%`` truncates like C: the result takes a's sign.
                return HelionCuteDSLOpOverrides.mod(a, b)

            @staticmethod
            def remainder(a: CuteDSLArg, b: CuteDSLArg) -> CuteDSLArg:
                expected = CuteDSLOpOverrides._expected_tensor_val()
                if (
                    expected is not None
                    and not expected.dtype.is_floating_point
                    and expected.dtype != torch.bool
                ):
                    from ..compile_environment import CompileEnvironment

                    if not cute_env_state(
                        CompileEnvironment.current()
                    ).uses_unsigned_member_values:
                        b = HelionCuteDSLOpOverrides._nonzero_divisor(b)
                        left = CuteDSLOpOverrides._cast_expr("{a}", expected.dtype)
                        right = CuteDSLOpOverrides._cast_expr("{b}", expected.dtype)
                        return CuteDSLOpOverrides._apply_binary_op(
                            a, b, f"_cute_python_mod({left}, {right})"
                        )
                    # Scalar promotion takes place before integer division.
                    # Guard the divisor at the same width as the remainder.
                    left = CuteDSLOpOverrides._cast_expr("{a}", expected.dtype)
                    narrowed = CuteDSLOpOverrides._apply_unary_op(
                        b, CuteDSLOpOverrides._cast_expr("{x}", expected.dtype)
                    )
                    safe = HelionCuteDSLOpOverrides._nonzero_divisor(narrowed)
                    return CuteDSLOpOverrides._apply_binary_op(
                        a, safe, f"_cute_python_mod({left}, {{b}})"
                    )
                # A float remainder is Python-style too: a nonzero C remainder
                # whose sign differs from the divisor's moves by one divisor.
                # Of two numbers that is computed when the code is written:
                # the DSL would add the divisor to the doubles.
                from torch._inductor.virtualized import ops

                number = HelionCuteDSLOpOverrides._remainder_of_numbers(a, b, True)
                if number is not None:
                    return CuteDSLOpOverrides._apply_binary_op(a, b, number)
                result = ops.mod(a, b)
                zero = ops.constant(0, torch.int32)
                wrong_sign = ops.logical_and(
                    ops.ne(result, zero),
                    ops.ne(ops.lt(result, zero), ops.lt(b, zero)),
                )
                return ops.where(wrong_sign, ops.add(result, b), result)

            @staticmethod
            def where(
                condition: CuteDSLArg,
                a: CuteDSLArg,
                b: CuteDSLArg,
            ) -> CuteDSLArg:
                tensor_arg = (
                    HelionCuteDSLOpOverrides._get_cse_var(a)
                    or HelionCuteDSLOpOverrides._get_cse_var(b)
                    or HelionCuteDSLOpOverrides._get_cse_var(condition)
                )
                if tensor_arg is not None:
                    return CuteDSLOpOverrides.where(condition, a, b)
                return f"(({a}) if ({condition}) else ({b}))"

        return HelionCuteDSLOpOverrides()

    def uint64_expr(self, value: str) -> str:
        # uint64 scalar tensor storage uses a signed carrier, but division of
        # a range spanning both signed extremes needs real unsigned arithmetic.
        if value.isdecimal() and 2**63 <= (literal := int(value)) < 2**64:
            # MLIR's Python integer attribute constructor takes a signed int64.
            return f"cutlass.Uint64(cutlass.Int64({literal - 2**64}).ir_value())"
        return f"cutlass.Uint64({value})"

    def unbounded_uint64_grid_expr(self, name: str, value: str) -> str:
        from ..device_function import DeviceFunction

        DeviceFunction.current().cute_state.root_plans.unbounded_uint64_axes.add(name)
        return self.uint64_expr(value)

    def cast_expr(self, expr_str: str, dtype_str: str) -> str:
        return cute_cast_text(expr_str, dtype_str)

    def cast_ast(self, x: ast.AST, target_dtype: torch.dtype) -> ast.AST:
        from ..device_function import DeviceFunction
        from ..device_function import NoCurrentFunction

        if isinstance(x, ast.Name):
            try:
                df = DeviceFunction.current()
            except NoCurrentFunction:
                pass
            else:
                if (
                    df.cute_state.get_tcgen05_store_value(df.variable_aliases(x.id))
                    is not None
                ):
                    return x
        return super().cast_ast(x, target_dtype)

    def pointwise_result_ast(self, node: torch.fx.Node, result: ast.AST) -> ast.AST:
        # The DSL computes an operation of numbers alone in doubles, and its
        # constant keeps the double under any float type.
        from ..device_function import DeviceFunction
        from ..device_function import NoCurrentFunction
        from .handler_ops import number_result_in_dtype

        try:
            device_function = DeviceFunction.current()
        except NoCurrentFunction:
            return result
        rounded = number_result_in_dtype(node, result, device_function)
        return result if rounded is None else rounded

    def scalar_literal_expr(self, value: float | bool) -> str:
        if _is_negative_zero(value):
            # SDK arith.const caches by Python equality, aliasing +/-0. Emit
            # the sign bit as an integer so no negative float enters that cache.
            return "cutlass.Int32(-2147483648).bitcast(cutlass.Float32)"
        return super().scalar_literal_expr(value)

    def scalar_float_operand_ast(
        self, x: ast.AST, value: torch.SymFloat | float, *, computes_in_float64: bool
    ) -> ast.AST:
        from ..scalar_expressions import mixed_tunable_float

        # A sum of a tunable and an argument is evaluated in Float64.
        # Narrow it here so the tensor operation and any loop carry that
        # reads it keep their opmath dtype. Ordinary float arguments are
        # Float32, but mixing an Int and a Python float can also give
        # Float64 depending on the SDK version.
        float_symbols = (SymT.FLOAT, SymT.UNBACKED_FLOAT)
        if computes_in_float64 or (
            isinstance(value, torch.SymFloat)
            and not mixed_tunable_float(value._sympy_())
            and all(
                symbol_is_type(symbol, float_symbols)
                for symbol in value._sympy_().free_symbols
            )
        ):
            return x
        return self.cast_ast(x, torch.float32)

    def scalar_integer_operand_ast(self, x: ast.AST) -> ast.AST:
        # A constant of the config, and an int that the kernel's text
        # writes, is a Python int when the kernel is traced: the DSL's cast
        # rounds its double, where torch converts the integer.
        from ..device_function import DeviceFunction
        from .handler_ops import rounded_number

        converted = rounded_number(
            x, torch.float32, torch.int64, DeviceFunction.current()
        )
        return self.cast_ast(x, torch.float32) if converted is None else converted

    def transform_host_arg(
        self, arg: Argument, host_str: str, tensor_host_args: list[str]
    ) -> str:
        from ..device_function import DeviceFunction
        from .cooperative_grid_init import empty_private_counter

        fn = DeviceFunction.current()
        if arg.name == fn.cute_state.private_grid_init_arg:
            return empty_private_counter(arg, host_str)
        if cute_codegen_state(fn.codegen).reread_writers:
            from .view_ops import standalone_reread_arg

            return standalone_reread_arg(fn, arg, host_str)
        return host_str

    def grid_barrier_scratch_words(self, config: Config, joins: int) -> int:
        from .active_phase_joins import COUNTER_STRIDE
        from .autotune.config_keys import PHASE_PARTICIPATION_KEY

        if config.get("cute_cooperative_row_norm"):
            from ..compile_environment import CompileEnvironment
            from .cooperative_row_normalization import scratch_words

            fact = CompileEnvironment.current().config_spec.cute_normalizable_column
            if fact is None:
                raise exc.InvalidConfig(
                    "cooperative normalization requires a proven row extent"
                )
            return scratch_words(fact[1])
        return joins * COUNTER_STRIDE if config.get(PHASE_PARTICIPATION_KEY) else 1

    def grid_barrier_stmt(self, sem_arg: str) -> str | None:
        # ``sem_arg`` is a TensorArg that arrives as a ``cute.Tensor``; its
        # ``.iterator`` is the underlying ``cute.Pointer`` to the semaphore.
        from ..device_function import DeviceFunction
        from .autotune.config_keys import GRID_INIT_KEY

        fn = DeviceFunction.current()
        if fn.config.get(GRID_INIT_KEY):
            fn.cute_state.private_grid_init_arg = sem_arg
        return f"_cute_grid_barrier({sem_arg}.iterator)"

    def _check_thread_axis(self, axis: int) -> None:
        # ``cute.arch.thread_idx()`` is an (x, y, z) triple; indexing it with
        # a fourth axis fails deep inside DSL tracing with an IndexError.
        if axis >= 3:
            raise exc.BackendUnsupported(self.name, f"thread axis {axis}")

    def lane_index_expr(
        self, offset_var: str, elements_per_thread: int, *, axis: int
    ) -> str:
        from ..compile_environment import CompileEnvironment

        self._check_thread_axis(axis)
        index_dtype = CompileEnvironment.current().index_type()
        return (
            f"{offset_var} + {index_dtype}(cute.arch.thread_idx()[{axis}])"
            f" * {elements_per_thread}"
        )

    def lane_offset_expr(self, lane_var: str) -> str:
        return f"cutlass.Int32({lane_var})"

    def thread_index_expr(self, *, axis: int) -> str:
        from ..compile_environment import CompileEnvironment

        self._check_thread_axis(axis)
        index_dtype = CompileEnvironment.current().index_type()
        return f"{index_dtype}(cute.arch.thread_idx()[{axis}])"

    def sympy_printer_expr(self, expr: sympy.Expr) -> str:
        from .printer import cute_texpr

        return cute_texpr(expr)

    @property
    def double_tunable_math(self) -> bool:
        return True

    @property
    def rounds_floats_as_floats(self) -> bool:
        return True

    def float_rounding_expr(self, rounding: str, operand: str) -> str:
        # The rounding that a float takes, with no Int64 in between: a
        # whole float from 2**63 is itself.  Widened first, as the integer
        # rounding of the printer is.  ``+ 0.0`` makes a negative zero (the
        # ceiling of -0.25) the +0.0 of the integer.
        from .printer import cute_float_rounding

        return f"({cute_float_rounding(rounding, operand)} + 0.0)"

    def range_str(
        self,
        begin: str | None,
        end: str,
        step: str | None,
    ) -> str:
        return self._typed_range_str(begin, end, step, "cutlass.Int32")

    def pid_extent_expr(self, expr: str, dtype: str) -> str:
        """Evaluate integer extent arithmetic in the scheduling type, including end - begin.

        Leaves are already-typed bounds (e.g. a scalar tensor load); converting a
        subscript's value must not change how its independent address is computed.
        Constants alongside a converted operand retain the SDK's literal folding.
        """

        cast_type = ast.parse(dtype, mode="eval").body

        def widen(node: ast.expr) -> ast.expr:
            if isinstance(node, ast.BinOp):
                node.left, node.right = widen(node.left), widen(node.right)
            elif isinstance(node, ast.UnaryOp) and isinstance(
                node.op, (ast.UAdd, ast.USub)
            ):
                node.operand = widen(node.operand)
            elif (
                isinstance(node, ast.Call)
                and isinstance(node.func, ast.Name)
                and node.func.id in {"max", "min", "abs", "_cute_python_mod"}
            ):
                node.args = [widen(arg) for arg in node.args]
            elif not (isinstance(node, ast.Constant) and isinstance(node.value, int)):
                return ast.Call(cast_type, [node], [])
            return node

        root = ast.parse(expr, mode="eval").body
        if isinstance(root, ast.Constant):
            return self.cast_expr(expr, dtype)
        return ast.unparse(widen(root))

    def wide_cumulative_program_ids(self, counts: list[str], *, blocked: bool) -> bool:
        # Tensor address width is selected from individual inputs. Distinct
        # roots can have more program IDs in aggregate even if every tensor
        # fits in Int32. Unknown counts must cover that case too.
        if not counts:
            return False
        if not all(s.isdigit() for s in counts):
            # Dynamic specializations may serve larger extents than the bind
            # example. The device can also load a count unavailable to the host.
            return True
        total = sum(map(int, counts))
        # A blocked worker's exclusive endpoint may exceed the true total by
        # almost one grid. If grid <= total the padded end is less than twice
        # total, otherwise each worker handles at most one legal grid index.
        return total >= (2**30 if blocked else 2**31)

    def persistent_program_loop(
        self, loop: ast.For, device_function: DeviceFunction
    ) -> ast.For:
        # The SDK rewrites a strided range to max(trips, 0). Its literal
        # zero is Int32, which cannot join an Int64 dynamic trip count.
        # Its single-argument range lowers directly to a typed induction.
        if not (
            isinstance(loop.iter, ast.Call)
            and len(loop.iter.args) in (2, 3)
            and all(
                isinstance(arg, ast.Call) and ast.unparse(arg.func) == "cutlass.Int64"
                for arg in loop.iter.args
            )
        ):
            return loop
        assert isinstance(loop.target, ast.Name)
        device_function.cute_state.lanes.wide_pid_loops.add(loop.target.id)
        return loop

    @staticmethod
    def _lower_wide_pid_loop(loop: ast.For, device_function: DeviceFunction) -> None:
        # Passes can narrow or remove loops. Only a surviving original
        # multi-bound Int64 range needs the SDK's relative induction.
        if not (
            isinstance(loop.iter, ast.Call)
            and isinstance(loop.iter.func, ast.Name)
            and loop.iter.func.id == "range"
            and len(loop.iter.args) in (2, 3)
            and all(
                isinstance(arg, ast.Call) and ast.unparse(arg.func) == "cutlass.Int64"
                for arg in loop.iter.args
            )
        ):
            return
        begin, stop, *steps = map(ast.unparse, loop.iter.args)
        if begin == "cutlass.Int64(0)" and not steps:
            loop.iter.args = [loop.iter.args[1]]
            return
        step = steps[0] if steps else "cutlass.Int64(1)"
        delta = f"(({stop}) - ({begin}))"
        # No overrun by the last stride: compute the relative count with
        # division and remainder, before reconstructing only valid IDs.
        trips = f"(({delta}) // ({step}) + cutlass.Int64(({delta}) % ({step}) != 0))"
        assert isinstance(loop.target, ast.Name)
        relative = device_function.new_var("program_iteration")
        absolute = loop.target.id
        loop.target.id = relative
        loop.iter = ast.parse(
            f"range(cutlass.Int64(({delta}) > 0) * {trips})", mode="eval"
        ).body
        loop.body.insert(
            0, statement_from_string(f"{absolute} = {begin} + {relative} * {step}")
        )

    def program_id_range_str(
        self, begin: str | None, end: str, step: str | None
    ) -> str:
        from ..compile_environment import CompileEnvironment

        # A persistent loop carries the absolute program ID into its
        # dispatch tree. Its bounds and induction must match the phase offsets.
        from ..device_function import DeviceFunction
        from ..program_id import ForEachProgramID
        from ..program_id import L2GroupingProgramIDs
        from ..program_id import PersistentProgramIDs

        env = CompileEnvironment.current()
        pid = DeviceFunction.current().pid
        if isinstance(pid, L2GroupingProgramIDs) and pid.parent_strategy is not None:
            pid = pid.parent_strategy
        dtype = env.index_type()
        if isinstance(pid, ForEachProgramID):
            counts = [case.total_pids_expr(is_device=True) for case in pid.cases]
            dtype = pid.device_pid_type(counts)
            if step is not None and all(c.isdigit() for c in counts):
                # The same-phase shared strategy also emits a strided loop.
                if self.wide_cumulative_program_ids(counts, blocked=True):
                    dtype = self.dtype_str(torch.int64)
                elif counts:
                    step = f"min({step}, {max(1, sum(map(int, counts)))})"
        elif isinstance(pid, PersistentProgramIDs):
            total = pid.total_pids_expr(is_device=True)
            # The last positive stride must fit too. Once the total stays
            # below 2**30, a stride capped to total cannot cross INT32_MAX.
            # For an overprovisioned grid this changes no productive worker:
            # every such worker already executes exactly one iteration.
            if self.wide_cumulative_program_ids([total], blocked=True):
                dtype = self.dtype_str(torch.int64)
            elif not pid.is_blocked and step is not None and total.isdigit():
                step = f"min({step}, {max(1, int(total))})"
        return self._typed_range_str(begin, end, step, dtype)

    @staticmethod
    def _typed_range_str(
        begin: str | None, end: str, step: str | None, dtype: str
    ) -> str:
        args = [arg for arg in (begin, end) if arg is not None]
        if step is not None and step != "1":
            args.append(step)
        return f"range({', '.join(f'{dtype}({arg})' for arg in args)})"

    def double_from_bits(self, bits: str) -> str:
        return f"cutlass.Int64({bits}).bitcast(cutlass.Float64)"

    @property
    def _checks_scalar_errors(self) -> bool:
        return True

    def device_error_stmt(self, message: str) -> str:
        return (
            "_cute_inline_asm_elementwise((cutlass.Int32(0),), "
            "asm='mov.u32 $0, 0; trap;', constraints='=r,r', "
            "dtype=cutlass.Int32, is_pure=False)"
        )

    def persistent_range_str(self, begin: str, end: str, step: str | None) -> str:
        # The scheduler requests this hook for a wide count. Mark all
        # operands so persistent_program_loop also lowers this range safely.
        return self._typed_range_str(begin, end, step, self.dtype_str(torch.int64))

    def arange_expr(
        self,
        offsets_var: str,
        lid: str,
        block_size_var: str,
        dtype: str,
        *,
        axis: int = 0,
    ) -> str:
        # Complete root owners can discard this scalar grid setup. Validate
        # surviving coordinates after ownership lowering and dead-code removal.
        return (
            f"{offsets_var} = ({lid}) * ({block_size_var})"
            f" + {dtype}(cute.arch.thread_idx()[{axis}])"
        )

    def leading_virtual_pid_axis(
        self, device_function: DeviceFunction, block_ids: Sequence[int]
    ) -> tuple[str, int] | None:
        """A member-major members loop's member axis
        (``cute_mma.tcgen05_member_major``, or the ``tcgen05_member_major``
        knob where both forms are offered): each persistent tile is one
        member's, the scheduler's leading (batch) axis naming it, so the
        launch walks (member, m, n) as a batched GEMM's (batch, m, n)."""
        from ..compile_environment import CompileEnvironment
        from .cute_mma import _tcgen05_member_group_planned
        from .cute_mma import _tcgen05_member_major_tiles
        from .cute_mma import analyze_cute_mma_node

        env = CompileEnvironment.current()
        state = env.config_spec.tcgen05
        if (
            not state.member_major_tiles(device_function.config)
            or state.member_count <= 1
            or state.matmul_block_ids is None
            or device_function.config.get("pid_type")
            not in ("persistent_blocked", "persistent_interleaved")
        ):
            return None
        expected_grid = (
            (state.matmul_block_ids[1], state.matmul_block_ids[0])
            if state.swap_ab
            else state.matmul_block_ids[:2]
        )
        if tuple(block_ids) != expected_grid:
            return None
        sizes = [
            env.block_sizes[block_id].from_config(device_function.config)
            for block_id in state.matmul_block_ids
        ]
        if not all(isinstance(size, int) for size in sizes):
            return None
        bm, bn, bk = cast("list[int]", sizes)
        graphs = device_function.codegen.codegen_graphs
        # The axis exists exactly where the member-major plan runs: the
        # predicate every gate asks (a declined loop keeps its lowering on
        # the root's own grid, not on G copies of it).
        for graph_info in graphs:
            for node in graph_info.graph.nodes:
                candidate = analyze_cute_mma_node(node, graphs=graphs)
                if (
                    candidate is None
                    or not candidate.member_chains
                    or node is not candidate.member_chains[0]
                ):
                    continue
                # the candidate's own form, which the plan reads too
                if not _tcgen05_member_major_tiles(
                    candidate, device_function.config
                ) or not _tcgen05_member_group_planned(
                    device_function, candidate, bm=bm, bn=bn, bk=bk
                ):
                    return None
                var = device_function.new_var("tcgen05_member_idx", dce=False)
                device_function.cute_state.tcgen05.member_index_var = var
                return var, state.member_count
        return None

    def grid_index_expr(
        self, offset_var: str, block_size_var: str, dtype: str, *, axis: int
    ) -> str:
        if block_size_var == "1":
            return offset_var
        # Root emitters may replace the entire scalar schedule, making this
        # index dead. Validate surviving coordinates after final codegen/DCE.
        return f"{offset_var} + {dtype}(cute.arch.thread_idx()[{axis}])"

    def loop_index_expr(
        self, offset_var: str, block_size_var: str, dtype: str, *, axis: int
    ) -> str:
        return self.grid_index_expr(offset_var, block_size_var, dtype, axis=axis)

    def scalar_load_expr(self, tensor_name: str, index_expr: str | None = None) -> str:
        if index_expr is None:
            index_expr = "0"
        return f"({tensor_name})[{index_expr}]"

    def max_reduction_threads(self) -> int | None:
        return 1024

    def runs_rolled_stores_by_lane(self) -> bool:
        return True

    def loads_slices_fast(self, dtype: torch.dtype, columns: int) -> bool:
        from .inductor_plan import loads_slices_in_packets

        return loads_slices_in_packets(dtype, columns)

    def prefers_persistent_padded_reduction(
        self, extent: int, *, masked: bool, late_reads: int = 0, run: int = 0
    ) -> bool:
        # A padded persistent row keeps its values in registers on whole warps
        # (unrolled_masked_row_lanes(): at most MAX_VECTOR_ROW_LANES per
        # thread), its masked parts as predicated packets.  On the seeds'
        # first wide-row thread count it holds 256 * 32 = 8192 elements: a
        # wider row takes 512-thread CTAs, whose 16-warp combines and address
        # arithmetic ran 4-6% behind the two loops they replace at every such
        # row measured (rdim 12544: three bf16 BatchNorms over 128 channels),
        # while every narrower one measured ran level or ahead.  A measured
        # preference, then, not a capability: CuTe compiles both.
        if late_reads and (run % 2 == 0 or extent & (extent - 1) == 0):
            # Except a row that reads a tensor only after its reductions (a
            # residual BatchNorm's residual) over a power of two, which the
            # default never measured as one block, or in runs of an even
            # length, which the one-trip loop reads in packets
            # (one_trip_packets), loading that tensor in its first trip
            # beside the reductions' own.  Five such rows past the default's
            # 2048 padded elements (rdims 6144 and 6272, runs of 64, 196 and
            # 784) ran level with the loop or up to 11% behind it as one
            # block, with cute_early_sweep_loads in its search space too
            # (GB300, 3 fresh searches each).  Such a row keeps the default
            # rule: one block of at most 2048 padded elements without masked
            # parts, the loop otherwise.  Runs of an odd length the loop
            # reads an element at a time, where the persistent row's
            # predicated element loads, the late read among them
            # (cute_early_sweep_loads), issue together: a residual BatchNorm
            # over runs of 49 (rdim 4704) ran 36% ahead of the loop.
            return super().prefers_persistent_padded_reduction(extent, masked=masked)
        # Imported here, as in autotuner_heuristics(): the heuristics pull the
        # config spec.
        from .autotune.heuristics.cute_unrolled_masked_rows import WIDE_ROW_THREADS

        # A row with masked parts (a cat's) takes the wide-row threads too:
        # its loop loads each element of every part behind the part's mask,
        # where the persistent row loads each part as predicated packets.
        # DenseNet's BatchNorm over a cat of 64 + 32 + 32 bf16 channels of 4
        # images of 56 x 56 (rdim 12544) ran 4.27 us as one block on 512
        # threads against 25.4 us looped, each at its best of the default
        # and the seeds (GB300).
        threads = WIDE_ROW_THREADS[-1] if masked else WIDE_ROW_THREADS[0]
        if extent & (extent - 1) == 0:
            # A power-of-two row pads nothing and names no reduction dim that
            # Config.reduction_loops could roll: one block is its form in every
            # config, the loop gone from the search.  With masked parts its
            # threads hold it whole in packets (one chunk per thread or
            # several) within the lane budget, where the loop loads each
            # element of every part behind its mask: the cat BatchNorm of 16 +
            # 160 channels of 128 images of 8 x 8 (rdim 8192) ran 4.29 us as
            # one block against 6.91 us looped, both from cold full searches.
            # Without masked parts the loop loads packets too, and one block
            # wins only up to the default's padded bound: plain bf16
            # BatchNorms of rdim 2048 ran 2-4% ahead of their loop as one
            # block, those of rdim 8192 (32, 64 and 128 channels) 5-11%
            # behind.
            if masked:
                return extent <= threads * MAX_VECTOR_ROW_LANES
            return extent <= 2048
        return unrolled_masked_row_lanes(extent, threads, 1) is not None

    def reduction_emitter(self, strategy: ReductionStrategy) -> ReductionEmitter[Any]:
        from .reduction_emitter import reduction_emitter_for

        return reduction_emitter_for(strategy)

    def create_reduction_strategy(
        self, fn: DeviceFunction, block_id: int, reduction_loop: int | None
    ) -> TileStrategy:
        if reduction_loop is None:
            from .reduction_emitter import CutePersistentReductionStrategy

            return CutePersistentReductionStrategy(fn, block_id)
        return super().create_reduction_strategy(fn, block_id, reduction_loop)

    def max_reduction_loop(self) -> int | None:
        from .reduction_emitter import cute_looped_reduction_block_size

        max_threads = self.max_reduction_threads()
        if max_threads is None:
            return None
        return cute_looped_reduction_block_size(2**31 - 1, max_threads)

    def default_reduction_loop(self, size_hint: int, max_threads: int) -> int:
        from .reduction_emitter import cute_looped_reduction_block_size

        return cute_looped_reduction_block_size(size_hint, max_threads)

    def adjust_reduction_thread_count(
        self, requested: int, existing_strategies: list[TileStrategy]
    ) -> int:
        """``requested`` threads of a reduction, halved until they fit in the
        CTA beside those of ``existing_strategies``.  The default block sizes
        of inner tile loops model this count before any strategy exists
        (``launch_threads`` in ``autotune.search_surface._inner_loop_shares``),
        and so does the thread planner where it decides whether a reduction
        keeps threads and takes a launch axis
        (``per_thread_planning._reduction_surely_claims_thread_axis``):
        change them together.  The planner cannot see the emitter leave a
        reduction one thread (a matmul contraction longer than the CTA's
        threads, which the scalar fallback folds per output element), so
        there it may give a tile that lands on y a lane loop it does not
        need."""
        from ..reduction_strategy import ReductionStrategy

        if requested <= 1:
            return requested
        other_threads = 1
        for strategy in existing_strategies:
            if isinstance(strategy, ReductionStrategy):
                count = strategy._reduction_thread_count()
                # A block indexing a sibling's axis adds no threads
                # (``CutePersistentReductionEmitter.plan_axis_partner``).
                if count > 0 and strategy._claims_thread_axis():
                    other_threads *= count
            else:
                for size in strategy.thread_block_sizes():
                    if size > 1:
                        other_threads *= size
        return fit_reduction_threads(requested, other_threads)

    def create_synthetic_reduction_lanes(
        self,
        thread_count: int,
        size_hint: int,
    ) -> int | None:
        return synthetic_reduction_lanes(thread_count, size_hint)

    @property
    def walks_wide_persistent_reductions(self) -> bool:
        # The synthetic lanes above walk the extent past the threads; a lane
        # schedule the lowering cannot complete (two such rows in one loop,
        # an unrolled masked row whose barrier has no place) is refused with
        # BackendUnsupported, not lowered short, and that config renders
        # with the row rolled as before (``BoundKernel.render_rolled_fallback``).
        return True

    def reduction_axis_first(self) -> bool:
        return True

    def supports_lane_loop_reductions(self) -> bool:
        return True

    def rolls_user_reduction(self, device_ir: DeviceIR, node: torch.fx.Node) -> bool:
        from .reduce_ops import rolls_user_reduction

        return rolls_user_reduction(device_ir, node)

    def tells_equal_slices_apart(self) -> bool:
        # One lane for each block, and one block for the slices of a size
        # (``repeated_block_ids``).
        return False

    def thread_in_tile_mask_expr(
        self, block_size_var: str, *, axis: int = 0
    ) -> str | None:
        # A complete root owner can also discard the speculative grid mask.
        return f"cutlass.Int32(cute.arch.thread_idx()[{axis}]) < ({block_size_var})"

    def force_tile_mask(self) -> bool:
        # Masks are elided per-axis when the extent is a known multiple of
        # the block size (same rule as the Triton backend) AND the launch
        # cannot run the axis wider than the tile (see
        # ``launches_surplus_tile_threads``).  Every per-element mask costs
        # a compare + select in the SIMT lane loop, which is significant
        # for memory-bound reduction kernels.
        return False

    def launches_surplus_tile_threads(self) -> bool:
        # Mutually exclusive kernel sections (e.g. persistent stages around
        # an ``hl.barrier()``) share one launch whose block dims are the
        # elementwise max across sections, so a section can run with more
        # threads on an axis than its own tile is wide.
        return True

    def full_expr(
        self, shape_dims: list[str], value_expr: str, dtype: torch.dtype
    ) -> str:
        # One element per thread: tile-shaped temporaries are scalars.
        return self.cast_expr(value_expr, self.dtype_str(dtype))

    def reshape_expr(self, expr: str, shape: str) -> str:
        return expr

    def broadcast_to_expr(self, expr: str, shape: str) -> str:
        return expr

    def where_expr(self, mask: str, true_val: str, false_val: str) -> str:
        return f"({true_val}) if ({mask}) else ({false_val})"

    def tile_edge_minimum(self, left: str, right: str) -> str:
        # A dynamic conditional in the DSL requires matching branch types:
        # a shape argument is Int64, while a block size or PID can be Int32.
        return super().tile_edge_minimum(
            self.cast_expr(left, "cutlass.Int64"),
            self.cast_expr(right, "cutlass.Int64"),
        )

    def minimum_expr(self, a: str, b: str) -> str:
        from ..compile_environment import CompileEnvironment

        index_type = CompileEnvironment.current().index_type()
        lhs = self.cast_expr(a, index_type)
        rhs = self.cast_expr(b, index_type)
        return f"({lhs}) if ({lhs}) < ({rhs}) else ({rhs})"

    def reduction_index_expr(
        self, block_size_var: str, dtype: str, block_idx: int, *, axis: int
    ) -> str:
        self._check_thread_axis(axis)
        return f"cutlass.Int32(cute.arch.thread_idx()[{axis}])"

    def reduction_index_zero_expr(self, dtype: str) -> str:
        return "cutlass.Int32(0)"

    def next_power_of_2_host_expr(self, expr: str) -> str:
        return f"_next_power_of_2({expr})"

    def widen_reduction_acc_dtype(
        self, reduction_type: str, dtype: torch.dtype
    ) -> torch.dtype:
        if reduction_type == "any":
            # Cross-warp combines stage partials in shared memory, which
            # alloc_smem cannot type as Boolean: fold the mask as Int32 0/1.
            return torch.int32
        return dtype

    def reduction_combine_expr(
        self,
        reduction_type: str,
        acc: str,
        val: str,
        dtype: torch.dtype,
    ) -> str:
        # Cast the incoming value to the accumulator dtype first.  The
        # accumulator is promoted to the computation dtype (fp32 for
        # half-precision inputs), but the per-iteration reduction input keeps
        # the tensor's storage dtype (e.g. bf16 for a masked half load), and
        # the CUTLASS DSL type-checks the operands of a combine: mixed
        # fp32/bf16 operands fail to compile.  The cast is a no-op when
        # ``val`` already matches.
        val = self.cast_expr(val, self.dtype_str(dtype))
        if reduction_type == "sum":
            return f"({acc} + {val})"
        if reduction_type in ("max", "min"):
            # The accumulate is a chain of extrema: Int32 and Int16 compare
            # through unsigned keys, since ptxas loses a negation when it
            # fuses their signed chain (``nan_extremum_expr``).
            return nan_extremum_expr(
                reduction_type,
                acc,
                val,
                float32=dtype == torch.float32,
                chain_dtype=self.dtype_str(dtype),
            )
        if reduction_type == "prod":
            return f"({acc} * {val})"
        if reduction_type == "any":
            return f"({acc} | {val})"
        raise exc.BackendUnsupported(self.name, f"reduction combine {reduction_type!r}")

    def _threads_for_block_size_var(self, block_size_var: str | None) -> int:
        # threads_in_group must be a Python int literal for CuTe DSL.
        from ..reduction_strategy import ReductionStrategy
        from ..tile_strategy import BlockSizeTileStrategy

        threads = 32
        strategies = self._get_strategies()
        if block_size_var is not None:
            for strategy in strategies:
                if not isinstance(strategy, ReductionStrategy):
                    continue
                strategy_bs_var = strategy.block_size_var(strategy.block_index)
                if strategy_bs_var != block_size_var:
                    continue
                tc = strategy._reduction_thread_count()
                if tc > 0:
                    return tc

            # Block reductions are keyed by a tile block-size var rather than a
            # ReductionStrategy var. Recover the tile width from the owning strategy.
            for strategy in strategies:
                if not isinstance(strategy, BlockSizeTileStrategy):
                    continue
                for idx, block_id in enumerate(strategy.block_ids):
                    strategy_bs_var = strategy.block_size_var(block_id)
                    if strategy_bs_var != block_size_var:
                        continue
                    thread_extent = (
                        strategy.fn.tile_strategy.thread_extent_for_block_id(block_id)
                    )
                    if thread_extent is not None and thread_extent > 0:
                        return min(thread_extent, 32)
                    block_size = strategy.block_size
                    if isinstance(block_size, list) and idx < len(block_size):
                        block_size = block_size[idx]
                    if isinstance(block_size, int) and block_size > 0:
                        return min(block_size, 32)
            return threads

        for strategy in strategies:
            if isinstance(strategy, ReductionStrategy):
                tc = strategy._reduction_thread_count()
                if tc > 0:
                    return tc
        return threads

    def reduction_threads_hint(self, block_size_var: str | None = None) -> int | None:
        return self._threads_for_block_size_var(block_size_var)

    def numeric_pointwise_operand(
        self,
        value: ast.AST,
        operand: torch.dtype,
        op: object,
        device_function: DeviceFunction,
    ) -> ast.AST:
        if operand not in (torch.uint8, torch.uint32):
            return value
        from .handler_ops import unsigned_member_ordered_operand

        return unsigned_member_ordered_operand(value, operand, op, device_function)

    def numeric_reduction_operand(
        self, name: str, dtype: torch.dtype, device_function: DeviceFunction
    ) -> str:
        from .handler_ops import unsigned_word_numeric_type

        carrier = unsigned_word_numeric_type(dtype, device_function)
        if carrier is None:
            return name
        # Lane-loop splitting traces the reduction's producer by its assigned name.
        return device_function.codegen.lift(
            expr_from_string(f"{carrier}({name})"), dce=True, prefix="reduce_input"
        ).id

    def _record_reduce_input_dtype(self, input_name: str, dtype: torch.dtype) -> None:
        """Record that the direct warp reduction of ``input_name`` combines in
        ``dtype`` (``CuteLaneState.reduce_input_dtypes``): the call text
        carries no dtype for the passes that fold its input.  Every reduction
        ``reduction_expr`` writes for a caller that passes a dtype is recorded
        under the text it reduces, a name or an expression (an argmax's index
        candidate); the fold looks up the names of the calls it folds."""
        from ..device_function import DeviceFunction

        recorded = DeviceFunction.current().cute_state.lanes.reduce_input_dtypes
        dtype_str = self.dtype_str(dtype)
        if recorded.setdefault(input_name, dtype_str) != dtype_str:
            recorded[input_name] = None

    def reduction_expr(
        self,
        input_name: str,
        reduction_type: str,
        dim: int,
        *,
        block_size_var: str | None = None,
        threads_in_group: int | None = None,
        dtype: torch.dtype | None = None,
    ) -> str:
        if dtype is not None:
            self._record_reduce_input_dtype(input_name, dtype)
        threads = (
            threads_in_group
            if threads_in_group is not None
            else self._threads_for_block_size_var(block_size_var)
        )
        tg = f", threads_in_group={threads}"
        if reduction_type == "sum":
            return f"cute.arch.warp_reduction_sum({input_name}{tg})"
        if reduction_type == "max":
            # ``op`` swaps the partial's NaN-quiet fmax for the NaN-propagating
            # max torch.amax has; the call stays a ``warp_reduction_max`` for
            # the passes that recognize it.
            return f"cute.arch.warp_reduction_max({input_name}, op=_cute_nan_max{tg})"
        if reduction_type in DIRECT_COMBINES:
            combine = DIRECT_COMBINES[reduction_type]
            return f"cute.arch.warp_reduction({input_name}, {combine}{tg})"
        raise exc.BackendUnsupported(self.name, f"reduction {reduction_type!r}")

    def thread_linear_index_expr(self, axis_sizes: dict[int, int]) -> str | None:
        from ..compile_environment import CompileEnvironment

        for axis in axis_sizes:
            self._check_thread_axis(axis)
        index_dtype = CompileEnvironment.current().index_dtype
        index_type = self.index_type_str(index_dtype)
        return linear_thread_index(axis_sizes, lambda x: self.cast_expr(x, index_type))

    def is_indexed_reduction(self, reduction_type: str) -> bool:
        return reduction_type in {"argmin", "argmax"}

    def argreduce_result_expr(
        self,
        input_name: str,
        index_value: str,
        reduction_type: str,
        dim: int,
        output_dtype: torch.dtype,
        *,
        block_size_var: str | None = None,
        index_dtype: torch.dtype | None = None,
        threads_in_group: int | None = None,
        dtype: torch.dtype | None = None,
    ) -> str:
        if index_dtype is None:
            raise exc.BackendUnsupported(self.name, "missing index_dtype for argreduce")
        value_reduction = "min" if reduction_type == "argmin" else "max"
        reduced_value = self.reduction_expr(
            input_name,
            value_reduction,
            dim,
            block_size_var=block_size_var,
            threads_in_group=threads_in_group,
            dtype=dtype,
        )
        index_dtype_str = self.index_type_str(index_dtype)
        max_index = self.cast_expr(repr(torch.iinfo(index_dtype).max), index_dtype_str)
        candidate_index = argreduce_candidate_expr(
            index_value, input_name, reduced_value, max_index
        )
        reduced_index = self.reduction_expr(
            candidate_index,
            "min",
            dim,
            block_size_var=block_size_var,
            threads_in_group=threads_in_group,
            dtype=index_dtype,
        )
        return self.cast_expr(reduced_index, self.dtype_str(output_dtype))

    def argreduce_loop_update_statements(
        self,
        *,
        reduction_type: str,
        acc: str,
        acc_index: str,
        value: str,
        index: str,
        dtype: torch.dtype | None = None,
    ) -> list[str]:
        if dtype is not None:
            # Both arms of the select must have the accumulator's type (fp32
            # for an fp16 input).
            value = self.cast_expr(value, self.dtype_str(dtype))
        compare = "<" if reduction_type == "argmin" else ">"
        # torch returns the first NaN: a NaN beats every number, and only an
        # earlier NaN beats a NaN accumulator.
        better = (
            f"((({acc}) == ({acc})) & "
            f"((({value}) {compare} ({acc})) | (({value}) != ({value})))) | "
            f"(((({value}) == ({acc})) | "
            f"((({value}) != ({value})) & (({acc}) != ({acc})))) & "
            f"(({index}) < ({acc_index})))"
        )
        return [
            (
                f"{acc}, {acc_index} = "
                f"(({value}), ({index})) if ({better}) else (({acc}), ({acc_index}))"
            )
        ]

    def _get_strategies(self) -> list[TileStrategy]:
        """Get the current device function's strategies."""
        from ..device_function import DeviceFunction

        try:
            return DeviceFunction.current().tile_strategy.strategies
        except Exception:
            return []

    def launcher_keyword_args(self, config: Config, *, has_barrier: bool) -> list[str]:
        from ..compile_environment import CompileEnvironment
        from ..device_function import ConstExprArg
        from ..device_function import DeviceFunction
        from ..host_function import HostFunction
        from ..program_id import L2GroupingProgramIDs
        from ..reduction_strategy import ReductionStrategy
        from .autotune.config_keys import CUTE_CHUNK_RECURRENCE_REGISTER_CAP_KEY
        from .autotune.config_keys import _cute_chunk_recurrence_config_is_safe
        from .reduction_threads import refuse_parted_reductions
        from .reduction_threads import size_shared_reductions
        from .tcgen05.scheduler_pids import Tcgen05PersistentProgramIDs

        device_function = DeviceFunction.current()
        codegen = device_function.codegen
        tile_strategy = device_function.tile_strategy
        final_kernel_text = "\n".join(
            ast.unparse(stmt)
            for stmt in [*device_function.preamble, *device_function.body]
        )
        final_thread_axes = {
            int(axis_text)
            for axis_text in re.findall(
                r"cute\.arch\.thread_idx\(\)\[(\d+)\]",
                final_kernel_text,
            )
        }
        lanes = device_function.cute_state.lanes
        final_thread_axes.update(lanes.warp_reduction_axes)

        def launcher_args_with_compile_options(block_arg: str) -> list[str]:
            # A body whose shared cross-warp reductions were sized for a
            # launch shape (``finalize_shared_reduce_groups``) must launch
            # with exactly that shape: any other block would alias groups.
            sized_for = device_function.cute_state.lanes.shared_reduce_launch_block
            if sized_for is not None:
                literal = re.fullmatch(r"block=\((\d+), (\d+), (\d+)\)", block_arg)
                launched = (
                    tuple(int(dim) for dim in literal.groups())
                    if literal is not None
                    else None
                )
                if launched != sized_for:
                    raise self.unsupported(
                        f"shared reductions were sized for block={sized_for} "
                        f"but the kernel launches with {block_arg}",
                    )
            # Record the static launch shape for the kernel definition's
            # codegen (``_implicit_pdl_release`` sizes the resident CTAs per
            # SM from it); an argument-sized axis leaves it unknown.
            static_block = re.fullmatch(r"block=\((\d+), (\d+), (\d+)\)", block_arg)
            device_function.cute_state.lanes.launch_block = (
                (
                    int(static_block.group(1)),
                    int(static_block.group(2)),
                    int(static_block.group(3)),
                )
                if static_block is not None
                else None
            )
            launched = device_function.cute_state.lanes.launch_block
            if device_function.cute_state.lanes.register_gather_x_warp and (
                launched is None or launched[0] != 32
            ):
                raise self.unsupported(
                    f"computed register gather requires a full 32-lane x axis, got {block_arg}"
                )
            if device_function.cute_state.lanes.shared_fragment_uses_warps and (
                launched is None or math.prod(launched) % 32 != 0
            ):
                raise exc.InvalidConfig(
                    f"warp-cooperative fragments require a whole number of warps in {block_arg}"
                )
            lanes = device_function.cute_state.lanes
            if lanes.gathered_phase_threads is not None and (
                not gathered_launch_compatible(
                    config.config,
                    actual_threads=math.prod(lanes.launch_block)
                    if lanes.launch_block is not None
                    else None,
                    required_threads=lanes.gathered_phase_threads,
                )
                or plan_owned_launch(device_function.cute_state) is not None
            ):
                raise exc.InvalidConfig(
                    f"gathered MMA phase needs {lanes.gathered_phase_threads} physical threads "
                    f"and an ordinary persistent launch; got {block_arg}"
                )
            launcher_args = [block_arg]
            # One --ptxas-options flag carries them all (a second would
            # replace the first).
            ptxas_options: list[str] = []
            pid = device_function.pid
            if isinstance(pid, L2GroupingProgramIDs):
                pid = pid.parent_strategy  # Grouping only reorders its tiles.
            if isinstance(pid, Tcgen05PersistentProgramIDs):
                ptxas_options.append(TCGEN05_PERSISTENT_PTXAS_OPTIONS)
            recurrence_register_cap = config.get(CUTE_CHUNK_RECURRENCE_REGISTER_CAP_KEY)
            if recurrence_register_cap is not None:
                recurrence_plan = (
                    device_function.cute_state.root_plans.chunk_recurrence_plan
                )
                if recurrence_plan is None or type(recurrence_register_cap) is not int:
                    raise self.unsupported("invalid matched recurrence register cap")
                if not _cute_chunk_recurrence_config_is_safe(
                    recurrence_plan.dv_partitions, recurrence_register_cap
                ):
                    raise self.unsupported(
                        "register caps are unsafe for the TMEM DV2 recurrence "
                        "schedule's dynamic register allocation",
                    )
                ptxas_options.append(
                    "--override-directive-values "
                    f"--maxrregcount={recurrence_register_cap}"
                )
            prepare_plan = device_function.cute_state.root_plans.chunk_prepare_plan
            if prepare_plan is not None and prepare_plan.schedule.startswith(
                "split_alias_cpc"
            ):
                ptxas_options.append("--override-directive-values --maxrregcount=48")
            from .block_scaled_mma import BlockScaledMmaPlan

            scaled_plan = device_function.cute_state.root_plans.block_scaled_plan
            if (
                isinstance(scaled_plan, BlockScaledMmaPlan)
                and scaled_plan.register_cap is not None
            ):
                # Extra epilogue teams add threads to every CTA.
                ptxas_options.append(
                    "--override-directive-values "
                    f"--maxrregcount={scaled_plan.register_cap}"
                )
            # ``--enable-tvm-ffi`` is emitted in codegen only when the
            # autotune flag is True so the generated code reflects which
            # configs deliberately requested FFI. The runtime
            # (``_get_compiled_cute_launcher``) unconditionally merges
            # the flag in for the generic launcher, so configs with this
            # flag False still execute with FFI enabled — that drift is
            # intentional for now and noted here for future cleanups.
            if config.get(TCGEN05_TVM_FFI_LAUNCH_CONFIG_KEY) is True:
                if (
                    _kernel_specialized_mma_impl(
                        device_function,
                        config=device_function.config,
                    )
                    != "tcgen05"
                ):
                    raise self.unsupported(
                        f"{TCGEN05_TVM_FFI_LAUNCH_CONFIG_KEY}=True requires "
                        "tcgen05 CuTe lowering",
                    )
            # ``cute_pipeline_row_packets``' register cap joins these after the
            # device passes, if they issue a row packet ahead
            # (``launch_attributes.cap_pipelined_row_packets``).
            device_function.cute_state.lanes.launch_ptxas_options = tuple(ptxas_options)
            compile_options = config_compile_options(
                config, ptxas_options=ptxas_options
            )
            if compile_options:
                launcher_args.append(f"cute_compile_options={compile_options!r}")
            return launcher_args

        # A whole-root plan that owns the body owns its launch (the
        # structural ``LaunchShape``); the SIMT thread-axis recovery below
        # does not apply to it.
        owned_launch = plan_owned_launch(device_function.cute_state)
        if owned_launch is not None:
            x, y, z = owned_launch.dims
            return launcher_args_with_compile_options(f"block=({x}, {y}, {z})")

        block_size_values = {
            name: int(value)
            for name, value in re.findall(
                r"^(_BLOCK_SIZE_\d+) = (\d+)$",
                final_kernel_text,
                flags=re.MULTILINE,
            )
        }
        # Block IDs include untuned grid axes and are not positions in the
        # config's block_sizes list. Use the actual constexpr bindings, which
        # also preserve names allocated for flattened or renamed tile axes.
        block_size_values.update(
            {
                argument.name: int(argument.host_str())
                for argument in device_function.arguments
                if isinstance(argument, ConstExprArg) and argument.host_str().isdigit()
            }
        )
        # Accept both the historical ``offset_<n>`` prefix (non-CuTe backends)
        # and the post-rename ``tile_offset_<n>`` prefix (CuTe backend, see the
        # CuTe DSL preprocessor counter-collision note in
        # ``tile_strategy.py``). The launch-dim recovery walks the generated
        # source to pair Helion's per-axis offsets with their thread axes; if
        # the regex misses, we fall back to ``[1, 1, 1]`` and any kernel that
        # depends on the recovery launches with too-small dims.
        offset_block_sizes = dict(
            re.findall(
                r"^\s*(?:tile_)?offset_(\d+) = .* \* (_BLOCK_SIZE_\d+)$",
                final_kernel_text,
                flags=re.MULTILINE,
            )
        )
        grid_thread_extents = device_function.cute_state.lanes.grid_thread_extents
        live_extents = live_grid_thread_extents(
            [*device_function.preamble, *device_function.body], grid_thread_extents
        )
        exact_grid_thread_dims = [live_extents.get(axis, 1) for axis in range(3)]
        offset_thread_dims = list(exact_grid_thread_dims)
        # Grid producers record exact extents independently of index spelling.
        # Keep text recovery only for older/unregistered index producers.
        # When a lane loop is active for an axis the generated index expression
        # has the form
        #   ``indices_<n> = tile_offset_<n> + Int32(thread_idx()[<axis>]) * <epT> + Int32(lane_<n>)``
        # where ``<epT>`` is ``elements_per_thread`` for that axis and the
        # outer ``for lane_<n> in range(<epT>):`` covers the residual. In
        # that case the launch-time thread extent for the axis is
        # ``block_size / <epT>``, not ``block_size``. Without dividing by
        # ``<epT>`` here the launch dim ends up at ``block_size`` while the
        # generated tile arithmetic only spans ``block_size / <epT>`` threads,
        # which means ``thread_idx[axis] >= block_size / <epT>`` writes past
        # the tile and triggers ``cudaErrorIllegalAddress`` mid-search. The
        # ``cutlass.Int32(...)`` wrapper around ``thread_idx`` is closed
        # before the ``* <epT>`` multiplier, so the closing ``)`` between
        # ``[axis]`` and ``*`` is part of the line we have to skip over.
        #
        # The launch dim along ``axis`` has to serve **every** indices line
        # that uses that axis. If two lines on the same axis emit different
        # multipliers (e.g. one block_id with ``epT=1`` and another with
        # ``epT=2``), the line with the larger ``thread_idx[axis]`` range
        # is the binding one — so we compute ``block_size // epT`` *per
        # line* and take the ``max`` across lines, rather than combining
        # multipliers across lines and dividing once. ``re.findall`` over
        # the optional-multiplier alternation cannot be made to populate
        # the multiplier group reliably (the optional ``(?:...)?`` form
        # prefers the empty match), so we scan the lines once in Python
        # to keep the per-line ``(block_size, epT)`` pair intact.
        # ``indices_line_re`` anchors on the
        # ``cutlass.Int32(cute.arch.thread_idx()[<axis>])`` form the CuTe
        # backend emits via ``CuteBackend.lane_index_expr``.
        # The trailing ``\)`` after ``\]`` is the close of the
        # ``cutlass.Int32(...)`` wrapper around ``thread_idx``; if a
        # future codegen path drops the wrapper, the regex will
        # silently fail to match and the launch dim under-dimensions
        # without a signal. ``indices_line_assert_re`` below detects
        # the "wrapper-dropped" form so we can fail loudly instead.
        indices_line_re = re.compile(
            r"^\s*(?P<index>indices_\d+) = (?:tile_)?offset_(?P<offset>\d+) \+ "
            r"[^\n]*?cute\.arch\.thread_idx\(\)\[(?P<axis>\d+)\]\)"
            r"(?:\s*\*\s*(?:cutlass\.Int32\()?(?P<ept>\d+))?",
            flags=re.MULTILINE,
        )
        # Loose form: any ``indices_<n>`` line containing ``thread_idx``
        # under any wrapping. Used only for the wrapper-invariant
        # assertion below — never consulted for launch-dim values.
        indices_line_loose_re = re.compile(
            r"^\s*(?P<index>indices_\d+) = (?:tile_)?offset_\d+ \+ "
            r"[^\n]*?cute\.arch\.thread_idx\(\)",
            flags=re.MULTILINE,
        )
        matched_lines = 0
        for line_match in indices_line_re.finditer(final_kernel_text):
            if line_match.group("index") in grid_thread_extents:
                continue
            matched_lines += 1
            offset_id = line_match.group("offset")
            axis_text = line_match.group("axis")
            multiplier_text = line_match.group("ept")
            axis = int(axis_text)
            if not (0 <= axis < len(offset_thread_dims)):
                continue
            block_name = offset_block_sizes.get(offset_id)
            block_size = block_size_values.get(block_name or "")
            if block_size is None and block_name is not None:
                # The generated suffix is a logical block ID, not an index
                # into the tunable-only config list. Fixed leading axes and
                # aliased blocks can make those indices differ. Resolve via
                # BlockSizeInfo, as the grid producer does, so recovery cannot
                # inflate an unmasked root using another root's tile width.
                block_id = int(block_name.removeprefix("_BLOCK_SIZE_"))
                block_sizes = CompileEnvironment.current().block_sizes
                if 0 <= block_id < len(block_sizes):
                    config_block_size = block_sizes[block_id].from_config(config)
                    if isinstance(config_block_size, int):
                        block_size = config_block_size
            if block_size is None:
                continue
            elements_per_thread = int(multiplier_text) if multiplier_text else 1
            if elements_per_thread <= 0:
                # ``lane_index_expr`` only emits ``* <n>`` for ``n >= 1``;
                # a ``* 0`` multiplier would mean the index expression is
                # already invalid (every thread maps to offset 0), so
                # silently falling back to ``block_size`` here would
                # mask the very class of bug this recovery exists to
                # catch. Surface it loudly.
                raise AssertionError(
                    f"launch-dim recovery: non-positive "
                    f"elements_per_thread={elements_per_thread} for axis="
                    f"{axis}"
                )
            if block_size % elements_per_thread != 0:
                # The strategy invariant ``_thread_extent_for_axis``
                # rejects non-divisible ``block_size / nt`` at
                # construction, so the regex should never see a line
                # whose ``epT`` does not divide ``block_size`` evenly.
                # If a future codegen regression breaks that invariant,
                # surface it loudly here rather than silently
                # under-dimensioning the launch.
                raise AssertionError(
                    f"launch-dim recovery: block_size={block_size} not "
                    f"divisible by elements_per_thread={elements_per_thread} "
                    f"for axis={axis}"
                )
            line_extent = block_size // elements_per_thread
            offset_thread_dims[axis] = max(offset_thread_dims[axis], line_extent)
        # Wrapper-invariant assertion: when there is at least one
        # ``indices_<n> = ... thread_idx() ...`` line and we have
        # ``_BLOCK_SIZE_<n>`` constants to consume, the strict regex
        # above must have matched at least one of them. A loose match
        # without a strict match means the codegen emitted
        # ``thread_idx[axis]`` outside the ``cutlass.Int32(...)``
        # wrapper the strict regex anchors on; in that case the
        # launch dim would silently fall back to ``[1, 1, 1]`` and
        # under-dimension every kernel that uses a thread axis.
        if (
            offset_block_sizes
            and any(
                match.group("index") not in grid_thread_extents
                for match in indices_line_loose_re.finditer(final_kernel_text)
            )
            and matched_lines == 0
        ):
            raise AssertionError(
                "launch-dim recovery: indices_<n> lines reference "
                "cute.arch.thread_idx() but none matched the "
                "cutlass.Int32(...)-wrapped form. The strict regex in "
                "_launcher_block_arg is anchored on the wrapper emitted "
                "by lane_index_expr; if the codegen producer was changed "
                "to drop the wrapper, update the regex to match the new "
                "form."
            )
        dims = tuple(codegen.max_thread_block_dims)
        root_live_dims = tuple(codegen.root_thread_block_dims)
        referenced_dims = tuple(codegen.referenced_thread_block_dims)
        static_dims = tile_strategy.thread_block_dims()
        dim_exprs = tile_strategy.thread_block_dim_exprs()
        # The axes whose thread extent is a kernel argument (``hl.tile(n,
        # block_size=bsz)`` under ``static_shapes=False``): the static shapes
        # below hold a one for them, and the launch takes their extent from
        # the host constant at the end (``_symbolic_launch_block_arg``).
        symbolic_axes = tile_strategy.symbolic_thread_axes()
        if symbolic_axes and (
            dim_exprs is None
            or any(
                axis >= len(dim_exprs) or dim_exprs[axis] != expr
                for axis, expr in symbolic_axes.items()
            )
        ):
            raise exc.BackendUnsupported(
                self.name,
                f"launch axis {_symbolic_axes_text(symbolic_axes)} is sized by a "
                "kernel argument and the kernel's strategies share no single "
                "launch shape",
            )
        # The axes each root loop reads with their thread extents.  An axis the
        # final kernel no longer reads (an index dead-code elimination removed)
        # drops nothing.
        root_read_axes = [
            {axis: size for axis, size in root.items() if axis in final_thread_axes}
            for root in cute_codegen_state(codegen).root_read_axis_sizes
        ]
        static_threads = functools.reduce(operator.mul, static_dims, 1)
        dynamic_threads = functools.reduce(operator.mul, dims, 1)
        has_nested_device_loops = any(
            getattr(graph_info, "block_ids", None) is not None
            for graph_info in codegen.codegen_graphs
        )
        root_grid_dims = [1, 1, 1]
        device_ir = HostFunction.current().device_ir
        for block_ids in device_ir.grid_block_ids:
            for block_id in block_ids:
                # Strategy widths use local axes. Reduction/free axes can
                # precede the root in the actual CUDA layout, so use the same
                # physical mapping as TileStrategyDispatch.thread_block_dims.
                # Otherwise a dead root axis can inflate a different live
                # axis whose memory accesses correctly omitted surplus masks.
                axis = tile_strategy.thread_axis_for_block_id(block_id)
                size = tile_strategy.thread_extent_for_block_id(block_id)
                if axis is not None and size is not None and 0 <= axis < 3:
                    root_grid_dims[axis] = max(root_grid_dims[axis], size)
        root_static_dims = tuple(root_grid_dims)
        root_static_threads = functools.reduce(operator.mul, root_static_dims, 1)

        def _emits_cute_gemm(stmt: ast.AST) -> bool:
            for sub in ast.walk(stmt):
                if (
                    isinstance(sub, ast.Call)
                    and isinstance(sub.func, ast.Attribute)
                    and sub.func.attr == "gemm"
                    and isinstance(sub.func.value, ast.Name)
                    and sub.func.value.id == "cute"
                ):
                    return True
            return False

        kernel_has_mma = any(
            _emits_cute_gemm(stmt)
            for stmt in [*device_function.preamble, *device_function.body]
        )

        reduction_strategies = any(
            isinstance(strategy, ReductionStrategy)
            for strategy in tile_strategy.strategies
        )

        def launch_shape_flags(*, multi_phase: bool, tcgen05: bool) -> LaunchShapeFlags:
            return LaunchShapeFlags(
                multi_phase=multi_phase,
                nested_device_loops=has_nested_device_loops,
                mma=kernel_has_mma,
                tcgen05=tcgen05,
                reduction=reduction_strategies,
                synthetic_axes=bool(
                    cute_codegen_state(codegen).synthetic_arange_axis_sizes
                ),
                symbolic_axes=bool(symbolic_axes),
                pointwise_fact=bool(
                    CompileEnvironment.current().config_spec.pointwise_facts
                ),
            )

        recorded_tcgen05_block_shape = device_function.cute_state.tcgen05.block_shape
        specialized_root_tcgen05 = recorded_tcgen05_block_shape is not None or (
            bool(device_function.cute_state.tcgen05.matmul_fx_nodes)
            and _kernel_specialized_mma_impl(
                device_function, config=device_function.config
            )
            == "tcgen05"
            and root_static_dims != (1, 1, 1)
            and root_static_threads <= MAX_THREADS_PER_BLOCK
        )
        tcgen05_compact_dims = (
            recorded_tcgen05_block_shape if specialized_root_tcgen05 else None
        )
        if len(device_ir.phases) > 1 and tcgen05_compact_dims is None:
            phase_dims = _multi_phase_block_dims(
                device_function,
                exact_grid_thread_dims=tuple(exact_grid_thread_dims),
            )
            # An argument-sized axis never reaches here: the phases are
            # separate strategy branches, which share no single launch
            # shape expression, so ``symbolic_axes`` declined above.
            check_thread_block_dims(phase_dims, context=str(phase_dims))
            _reject_dropped_root_threads(phase_dims, root_read_axes)
            size_shared_reductions(device_function, phase_dims, block_size_values)
            refuse_parted_reductions(device_function, phase_dims, block_size_values)
            check_launch_shape(
                device_function,
                phase_dims,
                flags=launch_shape_flags(multi_phase=True, tcgen05=False),
            )
            return launcher_args_with_compile_options(
                f"block=({phase_dims[0]}, {phase_dims[1]}, {phase_dims[2]})"
            )
        if referenced_dims != (1, 1, 1):
            dims = referenced_dims
        elif has_nested_device_loops:
            dims = tuple(codegen.max_thread_block_dims)
        if functools.reduce(operator.mul, dims, 1) > MAX_THREADS_PER_BLOCK:
            if (
                root_static_dims != (1, 1, 1)
                and root_static_threads <= MAX_THREADS_PER_BLOCK
            ):
                dims = root_static_dims
            elif static_dims != (1, 1, 1) and static_threads <= MAX_THREADS_PER_BLOCK:
                dims = static_dims
        recorded_dims = tuple(
            max(
                codegen.max_thread_block_dims[axis],
                root_live_dims[axis],
                referenced_dims[axis],
            )
            for axis in range(3)
        )
        if tcgen05_compact_dims is not None:
            dims = tcgen05_compact_dims
        elif specialized_root_tcgen05:
            dims = root_static_dims
        elif final_thread_axes and (
            referenced_dims != (1, 1, 1) or has_nested_device_loops
        ):
            dims = tuple(
                max(size, root_static_dims[axis], recorded_dims[axis])
                if axis in final_thread_axes
                else size
                for axis, size in enumerate(dims)
            )
            dims = tuple(
                size if axis in final_thread_axes else 1
                for axis, size in enumerate(dims)
            )
        else:
            dims = tuple(
                min(size, recorded_dims[axis]) for axis, size in enumerate(dims)
            )
        current_threads = functools.reduce(operator.mul, dims, 1)
        if current_threads > MAX_THREADS_PER_BLOCK:
            if static_dims != (1, 1, 1) and static_threads <= MAX_THREADS_PER_BLOCK:
                dims = static_dims
            elif (
                root_live_dims != (1, 1, 1)
                and functools.reduce(operator.mul, root_live_dims, 1)
                <= MAX_THREADS_PER_BLOCK
            ):
                dims = root_live_dims
            elif (
                referenced_dims != (1, 1, 1)
                and functools.reduce(operator.mul, referenced_dims, 1)
                <= MAX_THREADS_PER_BLOCK
            ):
                dims = referenced_dims
        if (
            dims != (1, 1, 1)
            and static_dims != (1, 1, 1)
            and not has_nested_device_loops
            and static_threads < dynamic_threads
            # Synthetic free-``hl.arange`` thread axes are real launch lanes that
            # the strategy's ``static_dims`` does not know about, so do not fall
            # back to ``static_dims`` (which would drop them) when they are live.
            and not cute_codegen_state(codegen).synthetic_arange_axis_sizes
            # Nor when it is narrower than the root tile's live threads: the
            # final launch guard below would refuse it.
            and launch_drops_root_threads(static_dims, root_read_axes) is None
        ):
            dims = static_dims
        if (
            dim_exprs is not None
            and dim_exprs != ("1", "1", "1")
            # ``dim_exprs`` is the strategy's static per-axis launch shape; it
            # has no entry for synthetic free-``hl.arange`` axes, so adopting it
            # wholesale would shrink those axes back to 1. Skip it when they are
            # live (the synthetic extents are already folded into ``dims``), or
            # when a tcgen05 role launch explicitly set ``tcgen05_compact_dims``.
            and not cute_codegen_state(codegen).synthetic_arange_axis_sizes
            and tcgen05_compact_dims is None
        ):
            if all(expr.isdigit() for expr in dim_exprs):
                expr_dims = tuple(int(expr) for expr in dim_exprs)
                if functools.reduce(
                    operator.mul, expr_dims, 1
                ) <= MAX_THREADS_PER_BLOCK and all(
                    expr_dim <= current_dim
                    for expr_dim, current_dim in zip(expr_dims, dims, strict=True)
                ):
                    dims = expr_dims
            # Otherwise an axis is sized by a kernel argument (``symbolic_axes``):
            # the static ``dims`` keep a one for it through the checks below,
            # and the launch substitutes the host constant at the end.
        # The warps of a tcgen05 launch have roles, and wait for each other at barriers of
        # as many threads. A mask that only TMA applies leaves the index of its columns,
        #     indices_1 = tile_offset_1 + cutlass.Int32(cute.arch.thread_idx()[1]) * 1
        # and tiles of 8 columns would launch 8 warps for 6 roles, and hang.
        if offset_thread_dims != [1, 1, 1] and tcgen05_compact_dims is None:
            candidate_dims = tuple(
                starmap(max, zip(dims, offset_thread_dims, strict=True))
            )
            if (
                functools.reduce(operator.mul, candidate_dims, 1)
                <= MAX_THREADS_PER_BLOCK
            ):
                dims = candidate_dims
        if dims == (1, 1, 1):
            dynamic_dims = tuple(codegen.max_thread_block_dims)
            if (
                dynamic_dims != (1, 1, 1)
                and functools.reduce(operator.mul, dynamic_dims, 1)
                <= MAX_THREADS_PER_BLOCK
            ):
                dims = dynamic_dims
            else:
                dims = DeviceFunction.current().tile_strategy.thread_block_dims()
        pointwise_dims = _pointwise_grid_thread_dims(
            live_extents,
            final_thread_axes,
            referenced_dims,
            has_pointwise_fact=bool(
                CompileEnvironment.current().config_spec.pointwise_facts
            ),
            has_nested_device_loops=has_nested_device_loops,
            has_synthetic_free_axes=bool(
                cute_codegen_state(codegen).synthetic_arange_axis_sizes
            ),
        )
        if pointwise_dims is not None:
            # Register broadcasts can create reduction strategies without an
            # executable reduction. Their static axis reservation can differ
            # from the root producer's physical mapping (especially when some
            # reduction thread counts are one). For a proven pointwise body
            # whose live axes all have grid producers, those emitted producers
            # own the launch, with larger statement references rejected rather
            # than inflating an unproved surplus mask. Keep reductions/MMA and independent
            # nested/free-arange axes on their existing launch paths.
            dims = pointwise_dims
        if any(
            required > actual
            for required, actual in zip(exact_grid_thread_dims, dims, strict=True)
        ):
            raise self.unsupported(
                "grid thread extents cannot fit the launch thread budget",
            )
        # Detect the silent-truncation case: codegen has already emitted
        # thread_idx[axis] references that assume a certain per-axis
        # extent (recorded in ``referenced_thread_block_dims``), but the
        # chosen launch ``dims`` for that axis is smaller. This happens
        # when the joint requested thread count exceeds 1024 and the
        # earlier fallback paths in this function dropped axes to (1, 1, 1)
        # to fit the budget. Under-dimensioning here would leave
        # cross-thread reductions (group_span, warp_reduce) operating
        # against nonexistent lanes, silently producing wrong results
        # (e.g. softmax with M*N>1024 returning max_err on the order of
        # tens). Surface this as ``BackendUnsupported`` so the autotuner
        # skips the config and falls back to a viable one.
        #
        # Skip this check when the joint referenced thread count fits
        # within ``MAX_THREADS_PER_BLOCK``: in that case any per-axis
        # mismatch comes from a strategy that intentionally launches
        # fewer threads than the codegen "references" (e.g. an outer-
        # tile axis with a single logical lane that still appears in a
        # warp-reduction call), and the CuTe runtime degenerates the
        # reduction to the live lanes without losing data.
        #
        # Skip this check for tcgen05-specialized matmul kernels: those
        # use a custom role-warp launch shape that intentionally differs
        # from the SIMT thread-axis counts (the latter being how many
        # threads the user-visible per-element loops would expect). The
        # tcgen05 code paths know which lanes are alive on their own.
        # Also skip when the kernel has any matmul / MMA call (checks for
        # cute.gemm calls): those paths cooperate within a warp through
        # CUTLASS MMA intrinsics that don't depend on the SIMT axis layout,
        # so the strategy can intentionally launch fewer threads on a
        # reduction axis (e.g. K) than the codegen "references" through the
        # strategy's per-block thread count.

        if (
            tcgen05_compact_dims is None
            and not specialized_root_tcgen05
            and not kernel_has_mma
        ):
            # Root indices can live in the grid's outer prefix, outside the
            # statement-reference recorder. Include those live axes when
            # validating an inner loop's thread requirements: checking only
            # the inner axes can hide a launch that dropped part of the tile.
            required_dims = tuple(
                max(ref_size, root_live_dims[axis])
                if axis in final_thread_axes
                else ref_size
                for axis, ref_size in enumerate(codegen.referenced_thread_block_dims)
            )
            referenced_threads = functools.reduce(operator.mul, required_dims, 1)
            if referenced_threads > MAX_THREADS_PER_BLOCK:
                for axis, ref_size in enumerate(required_dims):
                    if ref_size > 1 and axis < len(dims) and dims[axis] < ref_size:
                        raise exc.BackendUnsupported(
                            self.name,
                            (
                                f"launch dims {tuple(dims)} under-dimension"
                                f" required_thread_block_dims={required_dims}"
                                f" (axis {axis}: launched={dims[axis]} <"
                                f" referenced={ref_size}). Codegen would access"
                                f" nonexistent threads — joint requested"
                                f" thread count {referenced_threads} >"
                                f" {MAX_THREADS_PER_BLOCK}."
                            ),
                        )

        if (
            tcgen05_compact_dims is None
            and not specialized_root_tcgen05
            and not symbolic_axes
        ):
            # Unlike the check above, this one holds with an MMA as well: a
            # shared fold's lanes are SIMT threads whatever else the kernel
            # runs.  An argument-sized axis keeps a one in ``dims`` until the
            # launch substitutes its extent, so its thread count is unknown.
            _reject_launch_unfit_for_shared_reductions(
                [*device_function.preamble, *device_function.body], dims
            )
        if (
            len(device_ir.grid_block_ids) > 1
            and tcgen05_compact_dims is None
            and not specialized_root_tcgen05
            and not kernel_has_mma
        ):
            _reject_multi_root_reduction_surplus(device_function, dims)
        if tcgen05_compact_dims is None and not specialized_root_tcgen05:
            # This holds beside a cute.gemm, too. The loops of a kernel share
            # one launch. With num_threads=[2, 64, 1, 4, 32, 1] a product on
            # the MMA launched block=(2, 64, 1). The next loop reads 32 threads
            # on axis 0,
            #     indices_4 = tile_offset_4 + thread_idx()[0]
            # and left 30 of every 32 columns of its output unwritten.
            _reject_dropped_root_threads(dims, root_read_axes)
            _reject_launch_unfit_for_matmul_sums(lanes.matmul_sum_threads, dims)
            # An axis that an argument sizes has one thread in ``dims``.  The launch has
            # them too if nothing reads that axis.  If the body reads it,
            # ``_symbolic_launch_block_arg`` declines one that combines threads.
            size_shared_reductions(device_function, dims, block_size_values)
            refuse_parted_reductions(device_function, dims, block_size_values)
        if tcgen05_compact_dims is not None and tuple(dims) != tcgen05_compact_dims:
            # The role launch addresses every warp of the plan's block shape
            # (MMA, TMA, scheduler and C-input warps by linear warp id, the
            # pipeline-init barrier by their thread count). A launch narrower
            # than the plan would never start some of them, and the warps that
            # a wider one adds arrive at barriers that do not count them. Both
            # deadlock.  The MMA detection declines the thread layouts that
            # get here, so this is a last line.
            raise exc.BackendUnsupported(
                self.name,
                f"tcgen05 role launch needs block={tuple(tcgen05_compact_dims)} "
                f"but the thread layout launches block={tuple(dims)}: its warps "
                "would wait for each other forever",
            )
        check_thread_block_dims(dims, context=str(tuple(dims)))
        if symbolic_axes:
            return launcher_args_with_compile_options(
                self._symbolic_launch_block_arg(
                    dims,
                    symbolic_axes,
                    [*device_function.preamble, *device_function.body],
                )
            )
        check_launch_shape(
            device_function,
            (dims[0], dims[1], dims[2]),
            flags=launch_shape_flags(
                multi_phase=False,
                tcgen05=tcgen05_compact_dims is not None or specialized_root_tcgen05,
            ),
        )
        return launcher_args_with_compile_options(
            f"block=({dims[0]}, {dims[1]}, {dims[2]})"
        )

    def _symbolic_launch_block_arg(
        self,
        dims: tuple[int, ...],
        symbolic_axes: dict[int, str],
        statements: Sequence[ast.AST],
    ) -> str:
        """The ``block=`` argument of a launch with an argument-sized axis.

        ``dims`` is the static launch shape, checked at codegen, with a one on
        every axis of ``symbolic_axes``; the axis is launched with its host
        constant instead (``_BLOCK_SIZE_n``, one thread per element) when the
        body reads its thread index, and the tuple goes through
        ``checked_thread_block_dims`` at launch, where the value is known.
        An axis whose index the body never reads keeps the one: more threads
        would only repeat the same work.  A leader guard
        (``cute.arch.thread_idx()[axis] == 0`` around a tile-uniform atomic)
        is not such a read: it holds for the one thread, and it is what keeps
        the atomic to one thread when the axis is launched wide.

        The body must not combine threads.  Every cross-thread construct was
        emitted for the static shape (a warp reduction over 32 column threads
        beside the symbolic row axis spans one warp only while the axis has
        one thread), so a body with any is declined rather than launched
        wrong; the reduction over the symbolic dim itself is declined by
        ``BlockReductionStrategy.codegen_reduction``.
        """
        from .lane_loops.nest_check import waits_for_threads

        read_axes = _thread_axes_read_outside_leader_guards(statements)
        live_axes = {
            axis: expr for axis, expr in symbolic_axes.items() if axis in read_axes
        }
        if not live_axes:
            return f"block=({dims[0]}, {dims[1]}, {dims[2]})"
        for axis in live_axes:
            if dims[axis] != 1:
                raise exc.BackendUnsupported(
                    self.name,
                    f"launch axis {axis} is sized by the kernel argument "
                    f"{live_axes[axis]} but static tracking claims {dims[axis]} "
                    "threads on it",
                )
        cross_thread = _cross_thread_constructs(statements, waits=waits_for_threads())
        if cross_thread:
            raise exc.BackendUnsupported(
                self.name,
                f"launch axis {_symbolic_axes_text(live_axes)} is sized by a "
                f"kernel argument and the body combines threads "
                f"({', '.join(cross_thread)}), which was emitted for the static "
                "launch shape",
            )
        launch = tuple(live_axes.get(axis, str(size)) for axis, size in enumerate(dims))
        return (
            f"block=_cute_checked_block_dims(({launch[0]}, {launch[1]}, {launch[2]}))"
        )

    def build_launcher_args(
        self,
        args: list[str],
        *,
        tensor_host_args: list[str],
        has_rng_ops: bool,
        config: Config,
        has_barrier: bool,
        sorted_args: list[Argument] | None = None,
    ) -> list[str]:
        out = [*args]
        if has_rng_ops:
            out.append("_rng_seed_buffer")
        out.extend(self.launcher_keyword_args(config, has_barrier=has_barrier))
        return out

    def create_program_ids(
        self, fn: DeviceFunction, pid_type: str, block_ids: list[int]
    ) -> ProgramIDs | None:
        """The tcgen05 persistent scheduler for persistent pid types on a
        tcgen05 GEMM body; ``None`` (the generic strategies) otherwise."""
        from .autotune.config_keys import STAGED_GRID_KEY

        if fn.config.get(STAGED_GRID_KEY, 1) != 1:
            from .staged_projection_grid import StagedProjectionProgramIDs

            if (
                pid_type != "persistent_interleaved"
                or _kernel_specialized_mma_impl(fn, config=fn.config) == "tcgen05"
            ):
                raise exc.InvalidConfig(
                    "staged projection grids require ordinary interleaved phases"
                )
            return StagedProjectionProgramIDs(fn)
        if not pid_type.startswith("persistent"):
            return None
        from .cute_warp_mma_gemm import MATMUL_FAMILY_SIMT_GEMV
        from .cute_warp_mma_gemm import MATMUL_FAMILY_WARP_MMA
        from .cute_warp_mma_gemm import WARP_MMA_FAMILY_KEY

        # The register-MMA and SIMT-GEMV families own the whole body (one CTA
        # per tile); the tcgen05 persistent scheduler would need a tcgen05 plan
        # it never gets.
        if fn.config.get(WARP_MMA_FAMILY_KEY) in (
            MATMUL_FAMILY_WARP_MMA,
            MATMUL_FAMILY_SIMT_GEMV,
        ):
            return None
        if _kernel_specialized_mma_impl(fn, config=fn.config) != "tcgen05":
            return None
        from .tcgen05.scheduler_pids import Tcgen05PersistentProgramIDs

        return Tcgen05PersistentProgramIDs(is_blocked=pid_type == "persistent_blocked")

    def lower_owned_lane_loop(self, codegen: GenerateAST) -> None:
        from . import pdl_defer_wait
        from .host_partial_sums import reserve_device_partial_sums
        from .lane_loops.root_passes import run_root_lane_passes

        run_root_lane_passes(codegen)
        controls = cute_codegen_state(codegen).barrier_control
        if controls is not None and controls.reads:
            from .order_gathers import guard_barrier_inputs

            guard_barrier_inputs(codegen, controls.reads)
        # The body is complete and the launch call is rendered next: the
        # kernel gets the arguments of the sums it computes for the host.
        reserve_device_partial_sums(codegen)
        # ... and the wait mode of a deferred dependency wait
        # (``cute_pdl_defer_wait``).
        pdl_defer_wait.reserve(codegen)

    def tracks_statement_owners(self) -> bool:
        return True

    def tile_begin_expr(self, codegen: GenerateAST, block_idx: int) -> str | None:
        from .tile_ops import cute_tile_begin_expr

        result = cute_tile_begin_expr(codegen, block_idx)
        plan = codegen.device_function.cute_state.root_plans.mma_dag_plan
        if plan is not None:
            from ..compile_environment import CompileEnvironment
            from .cute_mma_dag import grid_root_axis
            from .cute_mma_dag import mma_dag_axis_base

            root = grid_root_axis(plan)
            if root is not None and (
                CompileEnvironment.current().canonical_block_id(block_idx)
                == root.block_id
            ):
                # The fixup and pair grids: the launch index holds the row
                # tile's N tile (and a pair's half) as well, so the tile's
                # first row is the base the grid's emitter decodes, not
                # that index times the block size.
                return mma_dag_axis_base(root)
        item_group = codegen.device_function.cute_state.lanes.attention_item_group
        if (
            plan is not None
            and plan.attention is not None
            and item_group != 1
            and block_idx == plan.program.lead_axes[0].block_id
        ):
            # All origins (tile.id/begin and uniform FX/SymInt expressions)
            # see the first original item owned by this paired grid index.
            return f"({result} * {item_group})"
        return result

    def end_root_loop(
        self, codegen: GenerateAST, root: GraphInfo, owner: RootEmitter | None
    ) -> None:
        from .emitters import MMA_DAG_ROOT
        from .idle_blocks import plan_idle_test

        if refused := cute_codegen_state(codegen).unordered_row_copies:
            # No scan of the root has turned the lanes such that the copy is not needed.
            raise refused[0]
        if owner is None or owner is MMA_DAG_ROOT:
            plan_idle_test(codegen, root)

    def rewrite_lowered_root(
        self, codegen: GenerateAST, grid_state: DeviceGridState, body: list[ast.AST]
    ) -> bool:
        from .coalesced_transpose_copy import lower_coalesced_transpose_copy
        from .direct_affine_lowering import try_lower_direct_affine_root
        from .ordered_column_sum import lower_ordered_columns
        from .pointwise_row_packets import lower_pointwise_row_packets
        from .single_row_publication import partition_row_publication
        from .thread_budget import record_root_read_axes
        from .warp_row_partition import partition_row_sums

        record_root_read_axes(codegen, grid_state, body)
        if lower_coalesced_transpose_copy(codegen, grid_state, body):
            return True
        if lower_ordered_columns(codegen, grid_state, body):
            return True
        if lower_pointwise_row_packets(codegen, grid_state, body):
            return True
        partition_row_sums(codegen, grid_state, body)
        partition_row_publication(codegen, grid_state, body)
        return try_lower_direct_affine_root(codegen, grid_state, body)

    def explain_root_failure(
        self, codegen: GenerateAST, error: exc.BackendUnsupported
    ) -> exc.BackendUnsupported | exc.InvalidConfig:
        """Explain why neither the fragment nor the generic lowering can own a root.

        A whole-CTA fragment cannot run for packed independent grid tiles.
        If the generic lowering also refuses the root, report the conflicting
        packing before considering a shared-memory capacity decline.

        The computed-fragment owner declines a root whose shared memory exceeds
        the CTA capacity so the ordinary lowering can own it; when that lowering
        refuses instead (lane restores, repeated block ids), the config, not the
        kernel, failed: the overflow is the actionable message. Callers wrap the
        statement visit and the device function finalization.

        A computed row can still retry the scalar lowering with fixed
        lanes. FragmentLayoutDeclined keeps the config error available
        when that retry is disabled or fails too.

        A regeneration signal (``CuteRegeneration.explicit_signals``: the register
        tile's ``RegisterTileUnsupported``, the planned layout's
        ``VloopSinkLayoutRefused``, ...) is not a refusal: ``generate_ast``
        generates the kernel again without what raised it, so it passes
        through unchanged, decline or not.  A refusal of a kernel with a row that is
        scanned in packets becomes one (``PacketScanRefused``), and one of a root loop
        that got barriers for a later loop's axis is raised as one here
        (``refuse_later_barriers``).
        """
        from .idle_threads import note_refused_root
        from .idle_threads import refuse_later_barriers
        from .kernel_generators import CuteRegeneration
        from .kernel_generators import FragmentLayoutDeclined
        from .packet_scans import PacketScanRefused

        if isinstance(error, CuteRegeneration.explicit_signals):
            return error
        refuse_later_barriers(codegen, error)
        note_refused_root(codegen)
        plans = codegen.device_function.cute_state.root_plans
        if plans.packet_scan:
            return PacketScanRefused("cute", str(error))
        if plans.fragment_packed_decline:
            return FragmentLayoutDeclined(
                "packed grid tiles cannot share a complete fragment CTA, "
                f"and no other lowering owns this root: {error}"
            )
        declined = plans.fragment_capacity_decline
        if declined is None:
            return error
        needed, capacity = declined
        return FragmentLayoutDeclined(
            f"computed fragments need {needed} shared bytes, exceeding {capacity}, "
            f"and no other lowering owns this root: {error}"
        )

    def validate_codegen_config(
        self, env: CompileEnvironment, device_ir: DeviceIR, config: Config
    ) -> None:
        from .scalar_fragment_assertion import conflicting_fragment_schedule
        from .scalar_fragment_assertion import requires_assertion_owner

        if requires_assertion_owner(env.config_spec):
            if (
                conflict := conflicting_fragment_schedule(env.config_spec, config)
            ) is not None:
                raise exc.InvalidConfig(f"torch._assert_async cannot use {conflict}")
        if config.get("cute_fragment_warp_scan", False):
            from .autotune.heuristics.cute_fragment_warp_scan import (
                validate_warp_scan_request,
            )

            validate_warp_scan_request(env, device_ir, config)
        if config.get("cute_fragment_scan_exports", False):
            from .autotune.heuristics.cute_fragment_scan_exports import (
                validate_scan_exports,
            )

            validate_scan_exports(env, device_ir, config)
        if config.get("cute_fragment_warp_producer_regions", False):
            from .autotune.heuristics.cute_fragment_warp_producer_regions import (
                validate_warp_producer_regions,
            )

            validate_warp_producer_regions(env, device_ir, config)

    def after_device_codegen(
        self, codegen: GenerateAST, host: HostFunction, config: Config
    ) -> None:
        from .atomic_privatization import privatize_atomic_targets
        from .cute_reshape import run_deferred_rebound_checks
        from .host_partial_sums import append_device_partial_sums
        from .host_remainder_fills import append_device_remainder_fills
        from .lane_loops.root_passes import reject_lane_reads_without_lane_loops

        codegen.device_function.cute_state.finalize_tcgen05_paired_fanout_stores()
        # Re-binding checks deferred from tcgen05 epilogue chains that no
        # store drained (chains ending in an atomic or a specialized
        # store path).
        run_deferred_rebound_checks(codegen)
        if codegen.suppressed_lane_names:
            reject_lane_reads_without_lane_loops(
                codegen.device_function.body,
                codegen.suppressed_lane_names,
                codegen.device_function.dce_vars,
                backend=self,
            )
        cute_codegen_state(codegen).remainder_fills = append_device_remainder_fills(
            codegen, host, config
        )
        privatize_atomic_targets(codegen, host)
        # Last: the CTA that sums the partial rows reads what every statement
        # above stored.
        append_device_partial_sums(codegen)

    def finalize_host_statements(
        self, codegen: GenerateAST, host: HostFunction, statements: list[ast.AST]
    ) -> tuple[list[ast.AST], list[ast.AST]]:
        from ...runtime.cute.launch_descriptor import wrapper_plan_bakes_tensor_shapes
        from ..compile_environment import CompileEnvironment
        from . import pdl_defer_wait
        from .host_metadata import can_bake_tensor_shapes
        from .host_metadata import post_kernel_metadata_statements
        from .host_partial_sums import EPILOGUE
        from .host_partial_sums import lower_host_partial_sums
        from .host_remainder_fills import lower_host_remainder_fills
        from .host_sums import PAIRED_SUM_KEY
        from .host_sums import lower_host_sums
        from .host_zero_fill_launches import lower_host_zero_fill_launches
        from .host_zero_fill_launches import zero_fill_launches_apply
        from .host_zero_fills import lower_host_zero_fills
        from .lane_memory_order import unversioned_aot_holds_the_code
        from .stage_aligned_operands import lower_host_staged_copies
        from .stage_aligned_operands import lower_host_staging_copies

        env = CompileEnvironment.current()
        fn = codegen.device_function
        # The wrapper plans index the launcher's argument order, so they are
        # resolved before the host passes below rewrite the wrapper, and so
        # is the contract of a deferred dependency wait: both behind
        # ``drop_unused_scratch_arguments``, which moves later arguments up.
        metadata = [
            *post_kernel_metadata_statements(codegen, host),
            *pdl_defer_wait.contract_statements(fn),
        ]
        bakes_tensor_shapes = can_bake_tensor_shapes(codegen)
        if not bakes_tensor_shapes:
            statements = [
                statement_from_string(
                    f"{fn.name}._helion_cute_disable_bake_tensor_shapes = True"
                ),
                *statements,
            ]
        state = cute_codegen_state(codegen)
        if not (
            bakes_tensor_shapes
            and all(
                wrapper_plan_bakes_tensor_shapes(plan) for plan in state.wrapper_plans
            )
        ):
            # Runtime tensor layouts (either veto: this one, or the
            # launcher's per plan) make the TMA coordinates 64-bit values,
            # which the DSL hands to the bulk tensor prefetch (32-bit
            # coordinates) unconverted, as it does not to TMA copies: NVVM
            # then rejects the module ("Call parameter type does not match
            # function signature! ...
            # @llvm.nvvm.cp.async.bulk.tensor.prefetch.tile.2d(ptr %12, i64
            # %201, i32 %232, ...)").
            for prefetch in state.tma_l2_prefetches:
                prefetch.body = [ast.Pass()]
        statements = lower_host_remainder_fills(
            statements, cute_codegen_state(codegen).remainder_fills
        )
        layout = cast("str", fn.config.get(PAIRED_SUM_KEY, "off"))
        if layout == EPILOGUE:
            # The kernel computed these sums; no helper layout applies.
            statements = lower_host_partial_sums(
                statements, cute_codegen_state(codegen).partial_sums
            )
            layout = "off"
        statements = lower_host_sums(host, statements, layout)
        statements = lower_host_zero_fills(
            host,
            statements,
            env,
            fn.config,
            kernel_written=cute_codegen_state(codegen).kernel_zero_fills,
        )
        fill_kernels: list[ast.AST] = []
        # False in a stage of a bundle of separately launched roots, whose
        # fills are its wrapper's.  A copy kernel in such a stage (none is
        # built with a staged operand today) then launches as an ordinary
        # kernel, which the stage's kernel waits for: the order of the
        # dependent launch without its overlap.
        dependent = zero_fill_launches_apply(host, fn, env, fn.config)
        if dependent:
            # The zero fills that survive the elision launch as
            # dependent fill kernels ahead of this (``cute_pdl``)
            # kernel instead of memset nodes.
            statements, fill_kernels = lower_host_zero_fill_launches(
                host,
                statements,
                env=env,
                kernel_name=fn.name,
                compile_options=config_compile_options(fn.config),
            )
        # The unaligned operands' staging copies run in one pass through a
        # copy kernel of their own instead of ``constant_pad_nd``.
        statements, copy_kernels = lower_host_staged_copies(
            host,
            statements,
            new_var=fn.new_var,
            kernel_name=fn.name,
            num_sm=env.config_spec.num_sm,
            use_pdl=dependent,
            compile_options=config_compile_options(fn.config),
        )
        # The staged operands that the copy kernel does not take (a wider
        # inner stride, fp32 off tcgen05, FP8, int8) go to the runtime's
        # copy (``lower_host_staging_copies``). Behind the
        # passes above, which read the host statements as the program and
        # ``stage_aligned_operands`` wrote them. Not in a binding whose code
        # an unversioned AOT bundle may hold, nor in a stage of one
        # (``unversioned_aot_holds_the_code``: a companion join runs its
        # roots' host functions): the copy is an import that a standalone
        # export of such a bundle does not take, where it takes the host
        # function with the constant pad.
        if not unversioned_aot_holds_the_code(env):
            statements = lower_host_staging_copies(host, statements)
        from .host_values import specialized_grouped_call_guard

        if (guard := specialized_grouped_call_guard(env, fn.config)) is not None:
            statements = [guard, *statements]
        return statements, [*metadata, *fill_kernels, *copy_kernels]

    def host_attribute_statements(
        self, host: HostFunction, host_def: ast.stmt
    ) -> list[ast.stmt]:
        from .stage_aligned_operands import launches_with_helpers

        launches = launches_with_helpers(host_def, host.name)
        if launches == 1:
            return []
        return [
            statement_from_string(f"{host.name}._helion_cute_launches = {launches}")
        ]

    def canonicalizes_reduction_loop_blocks(self) -> bool:
        return True

    def nd_device_loop_args(self, state: CodegenState) -> list[object]:
        # The native range converts floating operands toward zero. Its bounds
        # must describe the same interval to tile masks and to tile.end.
        args = list(state.ast_args)
        for pos in (1, 2, 4):  # start, stop, optional step
            if pos >= len(args):
                continue
            values, exprs = state.proxy_arg(pos), args[pos]
            if not isinstance(values, (list, tuple)) or not isinstance(exprs, list):
                continue
            args[pos] = [
                self.cast_ast(expr, torch.int32)
                if isinstance(value, torch.Tensor)
                and value.is_floating_point()
                and isinstance(expr, ast.AST)
                else expr
                for value, expr in zip(values, exprs, strict=True)
            ]
        return args

    def divergent_loops(self, codegen: GenerateAST) -> Collection[torch.fx.Node]:
        from .loop_lengths import divergent_loops

        return divergent_loops(codegen)

    def prepare_device_loop(
        self,
        graph_info: ForLoopGraphInfo,
        state: CodegenState,
        device_loop: DeviceLoopState,
    ) -> None:
        from .loop_carries import prepare_device_loop

        prepare_device_loop(graph_info, state, device_loop)

    def finish_device_loop_body(
        self,
        state: CodegenState,
        device_loop: DeviceLoopState,
        outputs: list[object],
        initials: dict[int, str],
    ) -> None:
        from .loop_carries import finish_device_loop_body

        finish_device_loop_body(state, device_loop, outputs, initials)

    def finish_while_loop_body(
        self, state: CodegenState, outputs: list[object], initials: dict[int, str]
    ) -> None:
        from .loop_carries import finish_while_loop_body

        finish_while_loop_body(state, outputs, initials)

    def while_loop_condition(
        self, state: CodegenState, condition: ast.expr
    ) -> ast.expr:
        from .loop_carries import while_loop_condition

        return while_loop_condition(state, condition)

    def synthetic_thread_axis_sizes(self, codegen: GenerateAST) -> Mapping[int, int]:
        return cute_codegen_state(codegen).synthetic_arange_axis_sizes

    def consume_root_lane_loop_suppression(self, fn: DeviceFunction) -> bool:
        return fn.cute_state.consume_root_lane_loop_suppression()

    def roots_fissioned(self, env: CompileEnvironment) -> bool:
        return cute_env_state(env).fission_plan is not None

    def lower_dependency_phases_as_ordered_launches(
        self, host: HostFunction, ir: DeviceIR
    ) -> bool:
        from .dependent_phases import confirm_dependency_phases

        return confirm_dependency_phases(host, ir)

    def split_persistent_post_loop(
        self, fn: DeviceFunction, body: list[ast.AST]
    ) -> tuple[list[ast.AST], list[ast.stmt]]:
        cute_state = fn.cute_state
        if not cute_state.has_tcgen05_post_loop_marks:
            return body, []
        statements = cast("list[ast.stmt]", body)
        post_loop = [s for s in statements if cute_state.is_tcgen05_post_loop(s)]
        return [
            s for s in statements if not cute_state.is_tcgen05_post_loop(s)
        ], post_loop

    def collective_sibling_blocks(
        self, env: CompileEnvironment, config: Config
    ) -> tuple[set[int], set[tuple[int, ...]]] | None:
        from .matmul_utils import collective_sibling_blocks

        return collective_sibling_blocks(env, config)

    def create_loop_strategy(
        self, fn: DeviceFunction, block_ids: list[int], config: Config
    ) -> TileStrategy:
        from ..per_thread_planning import plan_per_thread_loop_strategy
        from .scalar_fragment_assertion import check_root_widths
        from .scalar_fragment_assertion import requires_assertion_owner

        if (
            requires_assertion_owner()
            and block_ids in fn.codegen.host_function.device_ir.grid_block_ids
        ):
            check_root_widths(block_ids, config)
        return plan_per_thread_loop_strategy(self, fn, block_ids, config)

    # -- thread layout and lane loops of the tile strategies -------------------

    def loop_var_prefixes(self) -> tuple[str, str]:
        # The CuTe DSL preprocessor reserves ``offset_<n>`` / ``step_<n>``
        # (see ``TileStrategy.__init__``).
        return ("tile_offset", "tile_step")

    def plans_launch_thread_axes(self) -> bool:
        return True

    def single_thread_tile_claims_axis(self) -> bool:
        return False

    def flat_strided_tile_walks_elements(self) -> bool:
        return True

    def tracks_flat_grid_origins(self) -> bool:
        return True

    def reflattens_pointwise_tiles(self) -> bool:
        # A flattened tile decodes each element's per-dim indices from its
        # flat offset, so a partial access and a tile.index read stay per
        # element.  The zero pad of [512, 23212] bf16 rows to 23923 columns,
        # read at -355 + tile_x.index + 23212*tile_y.index, flattened with
        # 8-wide packets:
        #     for vec_lane_0_1 in cutlass.range_constexpr(8):
        #         offsets_0_1 = lane_base_0_1 + cutlass.Int32(vec_lane_0_1)
        #         indices_1 = offsets_0_1 % 23923   # tile_x.index
        #         indices_0 = offsets_0_1 // 23923  # tile_y.index
        #         ...  # the element's read, if 355 <= indices_1 < 23567
        #     _cute_store_u16_vec(out0.iterator + cutlass.Int32(lane_base_0_1), ...)
        # stores a packet at a time, where its [4, 256] tiles store element
        # by element: rows of 23923 bf16 are not 16-byte aligned.
        return True

    def reduces_every_dim_one_at_a_time(self) -> bool:
        # ``_reduce_along`` runs each dim's reduction strategy in turn.
        return True

    def tunes_lane_vector_widths(self) -> bool:
        return True

    def thread_axis_limit(self) -> int | None:
        return 3

    def record_launch_thread_extent(
        self, fn: DeviceFunction, name: str, axis: int, extent: int
    ) -> None:
        fn.cute_state.lanes.launch_thread_extents[name] = (axis, extent)

    def record_grid_thread_extent(
        self, fn: DeviceFunction, name: str, axis: int, extent: int
    ) -> None:
        fn.cute_state.lanes.grid_thread_extents[name] = (axis, extent)

    def referenced_thread_axes(self, statements: Sequence[ast.AST]) -> list[int]:
        return referenced_thread_axes(statements)

    def record_vloop_wrapper(
        self,
        fn: DeviceFunction,
        wrapper: VecLaneWrapper,
        *,
        block_id: int,
        lane_var: str,
        index_var: str,
        mask_var: str | None,
        begin: object,
        extent: object,
        step: object,
    ) -> None:
        from ..compile_environment import CompileEnvironment
        from .device_state import CuteVloopWrapperFact

        vec_width = fn.lane_contexts[block_id].vec_width
        # ``base = begin + pid * block + ... * V`` is V-aligned only from a
        # zero origin walked in unit steps, and a V-wide chunk cannot straddle
        # an extent that is a multiple of V.  The V-loop sink
        # (``cute/sink_vector_loops.py``) finds the constexpr V-loop by this
        # fact wherever it nests.
        from ..tile_strategy import _unit_grid_step

        aligned = isinstance(begin, int) and begin == 0 and _unit_grid_step(step)
        fn.cute_state.lanes.vloop_sink_wrappers[wrapper.vec_lane_var] = (
            CuteVloopWrapperFact(
                block_id=block_id,
                vec_width=vec_width,
                lane_var=lane_var,
                vec_lane_var=wrapper.vec_lane_var,
                base_index_var=wrapper.base_index_var,
                index_var=index_var,
                mask_var=mask_var,
                uniform_vector_mask=aligned
                and CompileEnvironment.current().specialized_multiple(
                    extent, vec_width
                ),
                chunk_base_aligned=aligned,
            )
        )

    def record_flattened_vloop_wrapper(
        self,
        fn: DeviceFunction,
        wrapper: VecLaneWrapper,
        *,
        block_id: int,
        lane_var: str,
        index_var: str,
        mask_var: str | None,
        begin: object,
        extent: object,
    ) -> bool:
        # Only ``cute_vloop_sink`` sinks a flattened tile's V-loop.  The
        # respelled index and mask it asks for change the code, so like a
        # thread layout the knob shapes they are regenerated with the knob
        # off when nothing sinks (``VloopSinkNotApplied``).
        if fn.config.config.get("cute_vloop_sink") is not True:
            return False
        self.record_vloop_wrapper(
            fn,
            wrapper,
            block_id=block_id,
            lane_var=lane_var,
            index_var=index_var,
            mask_var=mask_var,
            begin=begin,
            extent=extent,
            step=None,
        )
        fn.cute_state.lanes.vloop_sink_shaped_code = True
        return True

    def apply_lane_cluster_split(
        self, strategy: PerThreadNDTileStrategy, state: CodegenState
    ) -> None:
        from ..compile_environment import CompileEnvironment
        from .lane_cluster_split import apply_cluster_split

        apply_cluster_split(strategy, CompileEnvironment.current(), state)

    def lane_loop_semantic_reads(self, body: list[ast.AST]) -> set[str]:
        from .lane_loops.markers import required_lane_reduce_owners

        return required_lane_reduce_owners(body)

    def uniform_comparison_placeholder(
        self, device_function: DeviceFunction
    ) -> str | None:
        return device_function.cute_state.uniform_comparison_marker

    def check_lane_loop_nest(self, state: DeviceLoopState) -> None:
        from .lane_loops.nest_check import check_lane_loop_nest

        check_lane_loop_nest(state)

    def unroll_grid_lane_loops(
        self, state: DeviceGridState, body: list[ast.AST]
    ) -> list[ast.AST]:
        from ..compile_environment import CompileEnvironment

        runs = CompileEnvironment.current().config_spec.cute_register_run_blocks
        if not runs or not state.lane_loops:
            return body
        from .lane_loops.run_lanes import unroll_register_runs

        return unroll_register_runs(state, body, runs)

    def rewrites_lane_nest(
        self, body: list[ast.AST], uniform_comparison: str | None
    ) -> bool:
        # These passes replace the reductions over the lanes around it.
        from .lane_loops.statements import read_placeholders

        return read_placeholders(body, uniform_comparison) is None

    def add_lane_nest_barriers(
        self,
        state: DeviceGridState,
        placement: list[ast.AST | LanePlacement],
        scopes: Sequence[LaneScope],
        rename_groups: Mapping[str, str],
    ) -> None:
        from .lane_loops.nest_check import add_lane_nest_barriers

        add_lane_nest_barriers(state, placement, scopes, rename_groups)

    def demote_grid_tile_vec_stores(
        self,
        state: DeviceGridState,
        body: list[ast.AST],
        placement: list[ast.AST | LanePlacement] | None,
    ) -> bool:
        """Restore the collected stores a later statement of their loop observes.

        ``placement`` distributes ``body`` around the lane loops, or is None
        when the full nest is kept.  Only the statements that stay inside a
        store's lane loop run before its flush: a lane-invariant statement
        placed after the loop follows the flush and one placed before it
        precedes the store's site, both ordered by ``distribute_lane_loops``.
        True when a site was demoted; its flush left the loop and its scalar
        store joined the body, so the caller places the body again.  Only the
        per-thread lane strategies collect vector stores.
        """
        from ..tile_strategy import PerThreadFlattenedTileStrategy
        from ..tile_strategy import PerThreadNDTileStrategy
        from .lane_loops.placement import statements_inside_loop
        from .memory_ops import demote_reordered_tile_vec_stores

        strategy = state.strategy
        if not isinstance(
            strategy, (PerThreadNDTileStrategy, PerThreadFlattenedTileStrategy)
        ):
            # Only the per-thread lane strategies collect vector stores; the
            # other strategies have none.
            return False
        demoted = False
        for context in strategy.lane_contexts_with_vec_stores():
            inside = None
            component_scope: tuple[list[ast.AST], list[ast.AST]] = ([], [])
            if placement is not None or state.component_lane_vars:
                assert context.vloop is not None
                lane_var = state.vec_wrapper_lane_var(context.vloop)
                if placement is not None:
                    inside = statements_inside_loop(placement, lane_var)
                component_scope = self._component_loop_statements(
                    state, body, placement, lane_var
                )
            if demote_reordered_tile_vec_stores(
                context,
                strategy.fn,
                body,
                inside=inside,
                component_scope=component_scope,
            ):
                demoted = True
        return demoted

    @staticmethod
    def _component_loop_statements(
        state: DeviceGridState,
        body: list[ast.AST],
        placement: list[ast.AST | LanePlacement] | None,
        lane_var: str,
    ) -> tuple[list[ast.AST], list[ast.AST]]:
        """The statements of ``body`` that run inside every trace-time
        component loop of the grid (``DeviceGridState.component_lane_vars``)
        and those inside any, for the stores collected in ``lane_var``'s lane.

        A store that names every component of a lane element appends once
        per component, in component order, only inside each of those loops,
        with the loops innermost in the nest and right inside ``lane_var``'s
        V-loop, as they were when the store was lowered, and walking their
        components upwards: a reverse scan over a component tile runs its
        loop from the last component down
        (``DeviceGridState.reversed_lane_vars``), which would fill the list
        against the order its flush stores.  A loop the body no longer reads
        is not materialized and holds nothing.
        """
        from .lane_loops.placement import statements_inside_loop

        lanes = state.component_lane_vars
        if not lanes:
            return [], []
        nest = [name for name, _extent in state.lane_loops]
        depth = len(nest) - len(lanes)
        ordered = (
            depth >= 1
            and set(nest[depth:]) == lanes
            and nest[depth - 1] == lane_var
            and not lanes & state.reversed_lane_vars
        )
        if placement is None:
            needed, _setup, spliced = state._live_lane_setup(body)
            live = [
                lane
                for lane in lanes
                if state._lane_loop_is_live(lane, needed, spliced)
            ]
            every = list(body) if ordered and len(live) == len(lanes) else []
            return every, list(body) if live else []
        inside = [statements_inside_loop(placement, lane) for lane in sorted(lanes)]
        some: list[ast.AST] = []
        for statements in inside:
            some.extend(
                statement
                for statement in statements
                if not any(statement is other for other in some)
            )
        every = [
            statement
            for statement in inside[0]
            if ordered
            and all(
                any(statement is other for other in statements)
                for statements in inside[1:]
            )
        ]
        return every, some

    def demote_loop_tile_vec_stores(
        self, strategy: TileStrategy, block_ids: list[int]
    ) -> None:
        from .memory_ops import CuteLaneRelocation
        from .memory_ops import demote_reordered_tile_vec_stores

        for block_id in block_ids:
            context = strategy.fn.lane_contexts[block_id]
            assert context.vloop is not None and context.lane_body is not None
            CuteLaneRelocation(
                context.lane_body, context.vloop, context.relocated
            ).restore(context.vloop.body, strategy.fn)
            demote_reordered_tile_vec_stores(context, strategy.fn, context.vloop.body)
