"""TritonBackend / TileIRBackend classes, moved out of the backend-neutral
helion/_compiler/backend.py."""

from __future__ import annotations

import ast
import base64
import contextlib
import dataclasses
import functools
import inspect
import math
import os
from pathlib import Path
import sys
from typing import TYPE_CHECKING
from typing import Any
from typing import Sequence

import torch

from ... import _compat
from ... import exc
from ..._process_state import temporary_cache_directory
from ..._process_state import variable_here
from ..ast_extension import expr_from_string
from ..ast_extension import statement_from_string
from ..backend import Backend
from ..backend import BackendState
from ..backend import DeviceIRStage
from ..backend import FloorDivision
from ..backend import HandlerOpOverrides
from ..backend import LauncherInfo
from ..backend import ldexp_product
from ..backend import log
from ..dtype_utils import WIDE_INTEGERS
from ..output_code_utils import compiled_scopes
from ..output_code_utils import global_name_accesses
from ..output_code_utils import inlined_module_statements
from ..output_code_utils import private_module_statements
from .loop_starts import name_loop_starts_apart
from .loop_starts import surroundings
from .online_softmax import fold_online_softmax
from .spin_loops import pin_spin_loops_of

if TYPE_CHECKING:
    from collections.abc import Callable
    from collections.abc import Generator
    from collections.abc import Mapping

    from torch._inductor.ops_handler import OpsHandler

    from ...autotuner.config_fragment import ConfigSpecFragment
    from ...autotuner.config_spec import ConfigSpec
    from ...autotuner.llm.profile import LlmPromptProfile
    from ...runtime.config import Config
    from ...runtime.kernel import BoundKernel
    from ...runtime.kernel import OutputCodeOptions
    from ..aten_lowering import Lowering
    from ..autotuner_heuristics.registry import AutotunerHeuristicType
    from ..compile_environment import CompileEnvironment
    from ..device_function import Argument
    from ..device_function import DeviceBodyContext
    from ..device_function import DeviceFunction
    from ..device_ir import DeviceIR
    from ..device_ir import GraphInfo
    from ..device_ir_analysis import DeviceIRAnalysis
    from ..emitter_protocols import KernelGenerator
    from ..emitter_protocols import RetryPolicy
    from ..generate_ast import GenerateAST
    from ..helper_function import CodegenInterface
    from ..host_function import HostFunction
    from ..inductor_lowering import GenerateASTFromInductor
    from ..inductor_lowering import GraphInterpreter
    from ..tile_dispatch import TileStrategyDispatch
    from ..tile_strategy import TileStrategy
    from .reduction_split import ReductionSplitPlan

    InductorOpOverrides = OpsHandler[Any]


@dataclasses.dataclass(frozen=True)
class TritonSearchFacts:
    """What ``TritonBackend.register_search_surface`` found in a kernel
    (``ConfigSpec.backend_facts``)."""

    reduction_split_plan: ReductionSplitPlan
    """The row reduction ``reduction_splits`` can split
    (``reduction_split.analyze_reduction_split``)."""


@functools.cache
def _triton_jit_supports_do_not_specialize() -> bool:
    try:
        import inspect

        import triton
    except ImportError:
        return False

    params = inspect.signature(triton.jit).parameters
    return "do_not_specialize" in params and "do_not_specialize_on_alignment" in params


# Triton options a config asked for that this build lacks, warned once each.
_warned_unavailable_options: set[str] = set()


# Under fast_math Triton also lowers torch.sigmoid with libdevice's fast exp
# and divide (``inductor_lowering``), and the max/min reductions and
# torch.maximum / torch.minimum to ``tl.max`` / ``tl.maximum`` without the NaN
# propagation torch has (``TritonBackend.reduction_expr``, ``overrides.py``);
# the CuTe backend keeps its sigmoid and the NaN-propagating forms either way.
# With the config's reduction_fusion, Triton also folds a rolled max and its
# exp-sum into one online-softmax loop only under fast_math
# (``finalize_kernel_def``): codegen writes such a pair for torch.amax and
# torch.exp, which these tables already count.
_TRITON_FAST_MATH: dict[object, str] = {
    torch.ops.aten.sigmoid.default: "sigmoid",
    torch.ops.aten.amax.default: "max/min reductions",
    torch.ops.aten.amin.default: "max/min reductions",
    torch.ops.aten.maximum.default: "maximum/minimum",
    torch.ops.aten.minimum.default: "maximum/minimum",
}

# Of the shared table's operations (``FAST_MATH_SENSITIVE_TARGETS``), those
# whose Triton lowering fast_math leaves as it is: rsqrt is ``tl.rsqrt`` on
# ROCm and ``libdevice.rsqrt`` elsewhere, erf ``libdevice.erf``, a reciprocal
# Triton's ``1 / x`` (only a plain true division takes ``fast_dividef``), and
# gelu reaches the backend as ``_gelu_erf`` / ``_gelu_tanh_approx``
# (``install_gelu_decomp``), which call libdevice's erf and tanh.
_TRITON_EXACT_UNDER_FAST_MATH = frozenset({"reciprocal", "rsqrt", "erf", "gelu"})


def _power_that_is_not_eagers(node: torch.fx.Node) -> str | None:
    """What ``node`` is, when it is one of two kinds of float power that the
    backend's ``pow`` (``TritonHandlerOpOverrides.pow``) would let compile
    and that the backend refuses, with what to write instead; else None.
    Before that hook nothing that reached ``ops.pow`` compiled on Triton, so
    these did not either: Inductor's ``TritonOverrides.pow`` refuses the
    handler's names.  It took them before PyTorch 2.12, and what compiled
    with it keeps compiling.

    A power whose base or exponent is a scalar value of the kernel, an
    argument or a value computed from one (``x ** p``, ``p ** x``).  An fp64
    one would read a float argument rounded to fp32, as the launch passes
    it, and a scalar computed in the device loop has none of eager's checks
    of an exponent.  The backend does not tell those apart from the rest:
    every such power stays refused.

    ``torch.ldexp`` with a float ``n`` or an integer ``x``, which Inductor
    lowers as ``x * 2.0 ** n`` (a float ``x`` with an integer ``n`` is
    ``ops.ldexp``).  The power of a float ``n`` is not eager's: eager
    computes ``pow(2.0, n)`` in the dtype of ``n`` (for a 0-dim ``n`` under
    an fp64 or 16-bit ``x``, in the dtype the two promote to) and rounds a
    16-bit one, where Inductor asks for it in the dtype of ``x``, unrounded
    (an fp32 ``x`` with an fp16 ``n`` of 16: 32768, where eager's fp16 power
    is inf).  The refusal names the product that is eager's, where there is
    one (``ldexp_product``)."""
    result = node.meta.get("val")
    if not (isinstance(result, torch.Tensor) and result.dtype.is_floating_point):
        return None
    if not _compat.requires_torch_version("2.12"):
        return None
    if node.target is torch.ops.aten.pow.Tensor_Scalar:
        scalar = node.args[1]
    elif node.target is torch.ops.aten.pow.Scalar:
        scalar = node.args[0]
    else:
        scalar = None
    if isinstance(scalar, torch.fx.Node):
        return (
            "a float power whose base or exponent is a scalar value of the "
            "kernel, such as an argument (`x ** p`, `p ** x`). Write the "
            "scalar as a literal (`x ** 1.5`), or pass it in a tensor and "
            "take the power of its elements (`x[tile] ** p[tile]`), which "
            "PyTorch computes with `pow` for every element"
        )
    if node.target is torch.ops.aten.ldexp.Tensor:
        x, n = (arg.meta["val"] for arg in node.args[:2])  # pyrefly: ignore [missing-attribute]
        integer_n = not n.dtype.is_floating_point and n.dtype != torch.bool
        if not (x.dtype.is_floating_point and integer_n):
            product = ldexp_product(x, n)
            return (
                "torch.ldexp(x, n) unless `x` is a float tensor and `n` an "
                "integer one" + (f". {product}" if product else "")
            )
    return None


class TritonBackend(Backend):
    """Triton code generation backend."""

    _pre_inductor_squeeze = True
    lowers_symbolic_scales = True

    def decomp_table_overrides(
        self, table: dict[torch._ops.OpOverload, Callable[..., object]]
    ) -> None:
        from ..device_ir import keep_integer_masked_fill

        keep_integer_masked_fill(table)

    def gives_rolled_stores_loops(self) -> bool:
        return True

    def scalar_literal_expr(self, value: float | bool) -> str:
        if isinstance(value, float) and value == 0 and math.copysign(1.0, value) < 0:
            # Older Triton scalar_constant() replaces either zero sign with
            # get_null_value. Use the same bitcast as tensor constants.
            return self.inductor_op_overrides().constant(value, torch.float32)
        return super().scalar_literal_expr(value)

    @property
    def double_tunable_math(self) -> bool:
        from torch._inductor.utils import device_supports_fp64

        from ..compile_environment import CompileEnvironment

        return device_supports_fp64(CompileEnvironment.current().device)

    @property
    def host_tunable_math(self) -> bool:
        return self.uses_triton_compiler and not self.double_tunable_math

    def scalar_float_operand_ast(
        self, x: ast.AST, value: torch.SymFloat | float, *, computes_in_float64: bool
    ) -> ast.AST:
        from ..scalar_expressions import mixed_tunable_float

        if (
            not computes_in_float64
            and isinstance(value, torch.SymFloat)
            and mixed_tunable_float(value.node.expr)
        ):
            # Narrow the completed scalar sum before tensor arithmetic.
            return self.cast_ast(x, torch.float32)
        # A residual scalar operation on a quotient can have a double
        # result. Do not widen fp32 tensor arithmetic or a loop carry.
        if not computes_in_float64 and isinstance(value, torch.SymFloat):
            from ..device_function import DeviceFunction

            fn = DeviceFunction.current()
            if fn.quotient_arguments:
                expr = value._sympy_()
                if not expr.is_Symbol and not expr.free_symbols.isdisjoint(
                    fn.quotient_arguments
                ):
                    return self.cast_ast(x, torch.float32)
        return x

    def exchanged_node_operands(
        self,
        cg: CodegenInterface,
        node: torch.fx.Node,
        operand_env: Mapping[torch.fx.Node, object],
    ) -> dict[torch.fx.Node, ast.AST]:
        from ..compile_environment import CompileEnvironment

        if (
            not CompileEnvironment.current().tunable_values
            and not cg.device_function.quotient_arguments
        ):
            return {}
        from .overrides import config_float_operands

        return config_float_operands(node, cg.device_function)

    @property
    def trace_scalar_combines(self) -> bool:
        return True

    def rewrite_device_ir(
        self,
        stage: DeviceIRStage,
        func: HostFunction | None,
        device_ir: DeviceIR,
        analysis: DeviceIRAnalysis | None = None,
    ) -> None:
        if stage is DeviceIRStage.BEFORE_GRAPH_LOWERINGS:
            from .scan_ops import simplify_combine_views
            from .wide_accumulators import widen_accumulators

            simplify_combine_views(device_ir)
            widen_accumulators(device_ir)

    def supports_block_ptr_indexing(self) -> bool:
        from ..._compat import supports_block_ptr

        # Triton >= 3.9 removed block pointers (triton-lang/triton#10833).
        return supports_block_ptr()

    def prefetch_box_possible(
        self, tensor: torch.Tensor, index: Sequence[object], has_extra_mask: bool
    ) -> bool:
        from .memory_ops import tensor_prefetch_possible

        return tensor_prefetch_possible(tensor, index, has_extra_mask)

    @property
    def name(self) -> str:
        return "triton"

    def joins_factory_extents(self, host_function: HostFunction) -> bool:
        # A full slice and a factory of the same width must share both
        # the mask and the logical extent. In particular, means and
        # variances divide by the live width, even in a rolled reduction.
        # Language operations used by the call checks import this backend.
        from ..factory_extents import factory_extent_calls
        from ..factory_extents import single_grid

        # TileIR shares the padded Triton front end. Leave other
        # derived backends on their existing reduction layouts.
        if type(self) not in (TritonBackend, TileIRBackend):
            return False
        root = single_grid(host_function)
        return root is not None and factory_extent_calls(root, statistics=True)

    def supports_parallel_render(self) -> bool:
        # The built-in Triton code generation reads only the device facts the
        # render pool captures. A subclass says so for its own: Gluon and
        # TileIR were not measured, and a backend registered through
        # ``helion.backend_api`` may keep state in its code generation hooks,
        # which a forked worker would not hand back to the parent.
        return type(self) is TritonBackend

    def render_registers_specializations(self) -> bool:
        # The built-in backend has no code generation hooks that register
        # anything on the kernel. The state a render leaves that later
        # renders are known to read (``render_pool.shape_env_state``: shape
        # state, a new reduction block, a new import of the host function)
        # keeps the render pool from handing its source over. A subclass
        # says so for its own hooks.
        return type(self) is not TritonBackend

    @property
    def uses_triton_compiler(self) -> bool:
        return True

    @property
    def refuses_paired_index_lanes_per_config(self) -> bool:
        return True

    @property
    def supports_masked_atomics(self) -> bool:
        # Triton's atomics take the ``mask`` the pointer strategy builds.
        return True

    @property
    def native_nested_tile_bounds(self) -> bool:
        # All three front ends use the same native nested range induction.
        return True

    @property
    def float_floor_division(self) -> FloorDivision:
        return FloorDivision.EAGER_CUDA

    @property
    def lowers_ldexp_product(self) -> bool:
        # Keep the existing support boundary in _power_that_is_not_eagers.
        return not _compat.requires_torch_version("2.12")

    @property
    def refuses_bool_power_by_loop_bool(self) -> bool:
        # Inductor's lowering of the power raised for the bool's expression
        # ("expected non-str arg"): the form never compiled here.
        return True

    @property
    def compiler_pipelines_ranges(self) -> bool:
        return True

    def elides_tile_masks_by_loop_bounds(self) -> bool:
        return True

    def pipeline_loops(
        self, body: list[ast.stmt], device_function: DeviceFunction
    ) -> list[ast.stmt]:
        body = name_loop_starts_apart(body, lambda: surroundings(device_function))
        # Here both the kernel and any outlined bodies have their final locals.
        if (
            self.name in ("triton", "tileir")
            and "helion_triton_helpers" in device_function._raw_inline_names
        ):
            from .inline_triton_ops import protect_device_helpers

            protect_device_helpers(body, device_function)
        # Keep Triton's pipeliner off loops holding a wait it would move
        # loads across.
        if not self.compiler_pipelines_ranges:
            return body
        return pin_spin_loops_of(body, device_function)

    def handler_op_overrides(self) -> HandlerOpOverrides:
        return TritonHandlerOpOverrides()

    def llm_prompt_profile(self) -> LlmPromptProfile:
        from ...autotuner.llm.profile import LlmPromptProfile

        return LlmPromptProfile("Triton")

    @property
    def lowers_integer_powers(self) -> bool:
        return True

    def tracks_statement_owners(self) -> bool:
        return True

    @property
    def lowers_philox_words(self) -> bool:
        # ``tl.randint4x`` (``random_ops.py``): Triton's own Philox4x32-10,
        # the generator ``tl.rand`` draws from. Its codegen is registered for
        # ``"triton"`` only, so a subclass with a codegen name of its own
        # keeps the portable words. MTIA's Triton draws other bits
        # (test_random.py skips its ``tl.rand`` parity tests there), so MTIA
        # keeps the portable words and the results it gives today.
        from ..compile_environment import CompileEnvironment

        return (
            self.codegen_name == "triton"
            and CompileEnvironment.current().device.type != "mtia"
        )

    @property
    def supports_inter_loop_barriers(self) -> bool:
        return True

    @property
    def orders_overlapping_inputs(self) -> bool:
        return True

    @property
    def intra_loop_barriers_order_reads(self) -> bool:
        return True

    @property
    def intra_loop_barriers_order_flat_loads(self) -> bool:
        # The packed-load codegen places the barrier (``quantized_ops.py``).
        return True

    def supports_intra_loop_barriers(self, *, in_divergent_control_flow: bool) -> bool:
        # Triton branches are uniform per program, so the barrier is always
        # placeable.
        return True

    @property
    def lowers_chunk_unbind(self) -> bool:
        return True

    @property
    def lowers_histogram(self) -> bool:
        # ``tl.histogram`` (``gl.histogram`` on Gluon, ``gluon_layout``).
        return True

    @property
    def lowers_mask_select(self) -> bool:
        return True

    @property
    def merges_reduction_dims(self) -> bool:
        return True

    @property
    def warns_fast_math_unused(self) -> bool:
        return True

    def fast_math_name(self, node: torch.fx.Node) -> str | None:
        from ..compile_environment import CompileEnvironment
        from ..inductor_lowering import _FP32_DIVIDED_DTYPES
        from ..inductor_lowering import division_dtype
        from ..inductor_lowering import functional_target

        name = _TRITON_FAST_MATH.get(functional_target(node)) or super().fast_math_name(
            node
        )
        if name in _TRITON_EXACT_UNDER_FAST_MATH:
            return None
        val = node.meta.get("val")
        if (
            name in ("exp", "exp2")
            and isinstance(val, torch.Tensor)
            and val.dtype == torch.float64
        ):
            # Triton has no float64 approximate exponential: ``tl.exp`` and
            # ``tl.exp2`` call libdevice for float64 as the exact lowerings do.
            return None
        if name == "fp32 division" and division_dtype(node) not in _FP32_DIVIDED_DTYPES:
            # ``fast_dividef`` divides in fp32: a float64 division keeps
            # its ``/`` (``GenerateASTFromInductor.truediv``).
            return None
        if (
            name == "fp32 division"
            and isinstance(node.args[1], (int, float))
            and CompileEnvironment.current().device.type != "cpu"
        ):
            # Inductor lowers a division by a Python number to a multiply by
            # its reciprocal on every device but the CPU (``div_prim``), with
            # or without fast_math.
            return None
        return name

    @property
    def supports_autotune_multi(self) -> bool:
        return True

    @property
    def state(self) -> BackendState:
        return BackendState.STABLE

    @property
    def pads_small_matmul_dims(self) -> bool:
        # ``tl.dot`` over a masked tile: rows / columns past a small M / N
        # are loaded as zero and never stored.
        return True

    @property
    def squeezes_unit_tile_loads(self) -> bool:
        # On gfx950 a 3-D ``[1, N, D]`` load reshaped into a ``tl.dot``
        # operand is copied to LDS 2 elements at a time (8 for the 2-D tile)
        # and adds cross-lane shuffles: about 10% of flash attention at seq
        # 2048-8192.  The 2-D tiles' 16-byte copies are what Triton's
        # pingpong schedule races on (``loop_pipeline_stages``), which keeps
        # attention loops out of it.  Other targets were not measured: on
        # gfx942 Triton gives the 2-D form of an attention loop the
        # chained-dot pingpong schedule, which it does not give the 3-D one.
        # Gluon and TileIR keep their loads.
        # Not at module level: that import is circular.
        from ..compile_environment import CompileEnvironment

        return self.name == "triton" and _compat.is_amd_gfx950(
            CompileEnvironment.current().device
        )

    @property
    def supports_debug_dtype_asserts(self) -> bool:
        return True

    @property
    def controls_fp_contraction(self) -> bool:
        # Triton's ``enable_fp_fusion`` compile option (launcher_keyword_args());
        # TileIR's front end feeds another compiler, which does not read it.
        return self.uses_triton_compiler

    @property
    def supports_eager_prepared_call(self) -> bool:
        return True

    def _chained_dot_pingpong(self, config: Config) -> bool:
        """Whether ``config`` gives a chained-dot loop pipelined 4 deep
        Triton's block-pingpong schedule: a kernel ``num_stages`` of 4 on a
        GPU where Triton runs the schedule (Triton 3.9: gfx942 and gfx950):
        the device the kernel compiles for."""
        # Not at module level: that import is circular.
        from ..compile_environment import CompileEnvironment

        return (
            config.num_stages == 4
            and self.name == "triton"
            and _compat.uses_amd_block_pingpong(CompileEnvironment.current().device)
        )

    def loop_pipeline_stages(
        self, config: Config, block_id: int, stages: int, *, program_ids: bool = False
    ) -> int:
        # With a kernel num_stages of 4, Triton 3.9 gives a gfx950 loop of
        # two chained dots pipelined 4 deep its block-pingpong schedule
        # (``amdg.cond_barrier``), which returns wrong, run-to-run different
        # attention outputs when the operands are 2-D tiles (16-byte LDS
        # copies) and the exp2 is the bare instruction (``tl.exp2``, not
        # libdevice's ``exp2``).  The same loop pipelined 3 deep under the same
        # kernel option computes the right result as fast.  gfx942 gives
        # such a loop the same schedule over ordinary loads; it could not be
        # checked there, so it gets 3 stages too.
        # A persistent kernel's ``tl.range`` over the root (``program_ids``)
        # takes the option of the root's first grid block, and holds chained
        # dots when the root does (``persistent_root_range_chains_matmuls``):
        # lowered where the config gives that block 4. Without an option of
        # its own the range runs at the kernel's stages, which
        # ``kernel_num_stages`` lowers; a range that several roots share gets
        # no option it did not have, also where a device loop of another
        # root shares that block (``hl.register_block_size``) and chains dots.
        # Not at module level: these imports are circular.
        from ..compile_environment import CompileEnvironment
        from ..device_ir_analysis import loop_holds_chained_matmuls
        from ..device_ir_analysis import persistent_root_range_chains_matmuls

        if stages == 4 and self._chained_dot_pingpong(config):
            if not program_ids:
                if loop_holds_chained_matmuls(block_id):
                    return 3
                return stages
            explicit = CompileEnvironment.current().config_spec.range_num_stages
            if explicit.config_get(
                config.range_num_stages, block_id, 0
            ) == 4 and persistent_root_range_chains_matmuls(block_id):
                return 3
        return stages

    def kernel_num_stages(self, config: Config) -> int:
        # 3 for 4 when the ``tl.range`` of a chained-dot loop (each axis of a
        # multi-axis loop has one) cannot take a per-loop option
        # (``TileStrategy.takes_loop_num_stages``: no slot, or one pinned for
        # triton#8259), so ``loop_pipeline_stages`` cannot lower it: that
        # range then runs 3 deep under the kernel option, out of the
        # schedule, as do the loops without an option of their own.  A loop
        # emitted as a ``tl.static_range`` is unrolled into its parent, which
        # counts its matmuls.  Also 3, conservatively, for a persistent kernel
        # whose root chains dots, its device loops included
        # (``persistent_root_chains_matmuls``): on an MI350 the kernel option
        # of 4 gives the persistent ``tl.range`` around the root the schedule
        # (``amdg.cond_barrier``) with the dots in the root's body, or in a
        # device loop of one trip, which Triton folds into it; that range runs
        # at the kernel's stages unless the config gives the root's grid
        # block an option of its own, which ``loop_pipeline_stages`` lowers
        # from 4.  And 3 for any kernel that calls ``hl.inline_triton`` or
        # ``hl.triton_kernel`` (``calls_opaque_triton``): a loop in that code,
        # such as a ``@triton.jit`` helper's ``tl.range`` of two chained dots,
        # runs at the kernel's stages, which no per-loop option reaches.
        # Not at module level: these imports are circular.
        from ..compile_environment import CompileEnvironment
        from ..device_ir_analysis import calls_opaque_triton
        from ..device_ir_analysis import chained_matmul_ranges
        from ..device_ir_analysis import persistent_root_chains_matmuls
        from ..tile_strategy import TileStrategy

        if self._chained_dot_pingpong(config):
            if persistent_root_chains_matmuls() or calls_opaque_triton():
                return 3
            static_ranges = CompileEnvironment.current().config_spec.static_ranges
            for block_ids in chained_matmul_ranges():
                if all(
                    static_ranges.config_get(config.static_ranges, block_id, None)
                    is True
                    for block_id in block_ids
                ):
                    continue
                if not all(map(TileStrategy.takes_loop_num_stages, block_ids)):
                    return 3
        return config.num_stages

    def range_warp_specializes(self, config: Config) -> list[bool | None]:
        specialized = config.range_warp_specializes
        if any(specialized):
            from .packed_mxfp8 import render_drops_whole_dot

            # An Inductor render under which the packed MXFP8 dot keeps the
            # generic loads the binding's own launches replace cannot
            # warp-specialize their loops.
            if render_drops_whole_dot(config):
                return [False if enabled else enabled for enabled in specialized]
        return specialized

    def reads_inductor_call_facts(
        self, env: CompileEnvironment, device_ir: DeviceIR
    ) -> bool:
        # The native packed MXFP8 lowering's descriptor and pointer forms read
        # the traced layouts of its operands and scale words, and the
        # dispatch guards that key them (``triton/packed_mxfp8.py``).
        from ..mxfp8 import native_packed_mxfp8_kernel

        return super().reads_inductor_call_facts(
            env, device_ir
        ) or native_packed_mxfp8_kernel(env, device_ir.graphs)

    @property
    def supports_inductor_fusion(self) -> bool:
        return True

    @property
    def dynamo_inline_capture_loses_view_writes(self) -> bool:
        return True

    @property
    def lowers_device_assertions(self) -> bool:
        # Triton's own assertion: other backends that derive from this one have
        # compilers of their own.
        return self.name == "triton"

    def pre_inductor_lowering(self, node: torch.fx.Node) -> Lowering | None:
        if node.meta.get("singleton_combine_view"):
            from ..aten_lowering import alias_lowering

            return alias_lowering
        if (refused := _power_that_is_not_eagers(node)) is not None:
            raise self.unsupported(refused)
        if node.target is torch.ops.aten.cat.default:
            from .aten_lowering import cat_lowering

            return cat_lowering
        if (
            node.target is torch.ops.aten._assert_async.msg
            and self.lowers_device_assertions
        ):
            from .aten_lowering import DeviceAssertionLowering

            return DeviceAssertionLowering(node)
        if node.target is torch.ops.aten.sort.stable:
            from ..aten_lowering import sort_lowering
            from ..indexing_strategy import may_hold_padding_lanes

            # ``torch.sort(..., stable=True)``: this backend's sort keeps
            # equal elements in their input order by its keys or ranks, which
            # ``_codegen_selection`` holds on to when the flag asks, and
            # Inductor's lowering of the stable overload is no pointwise or
            # reduction buffer that the shared path could take.
            value = node.args[0]
            assert isinstance(value, torch.fx.Node)
            if value.meta["val"].ndim == 0:
                # Inductor's stable sort returns a 0-dim value itself, at
                # index 0, and has no dim to sort along.
                return super().pre_inductor_lowering(node)
            dim = node.args[1] if len(node.args) > 1 else node.kwargs.get("dim", -1)
            assert isinstance(dim, int)
            if may_hold_padding_lanes(value, dim):
                # ``hl.arange(3)`` and ``hl.zeros([3])`` are four lanes.  The
                # sort would order the fourth among the three elements, and
                # what reads its result does not know which lane that is.
                raise exc.BackendUnsupported(
                    self.name,
                    "a sort given the `stable` argument, of a value that may "
                    "hold padding lanes: a dim that is no tile's and no "
                    "slice's (a literal hl.arange or tensor size, a length "
                    "computed from a block size) may be held in more lanes "
                    "than it has elements, and neither the sort nor what "
                    "reads its result can tell those lanes from elements. "
                    "The sort is refused along such a dim, for a value with "
                    "another such dim of more than one element, and for a "
                    "value computed from one with such a dim (a reduction "
                    "over it included) or, in a kernel that holds one, from "
                    "a value that is not followed (the result of a loop or "
                    "an if, a parameter of a function given to hl.reduce). "
                    "Sort a value whose dims, and those of the values it is "
                    "computed from, are tiles and slices, along one of them "
                    "(torch.sort(x[tile, :], dim=-1, stable=True)), and "
                    "index through the range afterwards",
                )
            return sort_lowering
        return super().pre_inductor_lowering(node)

    def pre_codegen(
        self,
        graphs: list[GraphInfo],
        config: Config,
        tile_strategy: TileStrategyDispatch,
    ) -> None:
        from ..packed_values import refuse_packed_operations

        # The storage of a packed fp4 tensor is bound as uint8
        # (``transform_host_arg``), so an operation on its elements would
        # compute with the bytes.
        refuse_packed_operations(graphs, self.name)

    def transform_host_arg(
        self,
        arg: Argument,
        host_str: str,
        tensor_host_args: list[str],
    ) -> str:
        from ..device_function import TensorArg
        from ..device_function import TensorDescriptorArg

        # Bind fp4x2 storage as uint8; Triton has no pointer type for the shell dtype.
        if (
            isinstance(arg, TensorArg)
            and not isinstance(arg, TensorDescriptorArg)
            and arg.fake_value.dtype is torch.float4_e2m1fn_x2
        ):
            return f"{host_str}.view(torch.uint8)"
        return host_str

    def tensor_descriptor_host_base(
        self, fake_value: torch.Tensor, host_str: str
    ) -> str:
        # Triton's host descriptor does not recognize PyTorch's packed FP4
        # shell dtype, but its byte view has the same storage geometry.
        if fake_value.dtype is torch.float4_e2m1fn_x2:
            return f"{host_str}.view(torch.uint8)"
        return host_str

    def supports_config_key(self, key: str) -> bool:
        if key == "host_tensor_descriptors":
            return self.name == "triton" and _compat.supports_host_tensor_descriptor()
        if key == "cross_loop_pipeline":
            # Barrier mode is portable Triton (inductor x_grid_barrier plus a
            # cooperative launch, which ROCm exposes via
            # hipDeviceAttributeCooperativeLaunch); the static/dynamic
            # pipelines emit PTX waits and stay NVIDIA-only, see
            # cross_loop_pipelines().
            return self.uses_triton_compiler
        if key == "cross_loop_transport":
            # distributed_ops lowers the in-band transport.
            return self.uses_triton_compiler and not _compat.is_hip()
        if key in ("load_cache_modifiers", "store_cache_modifiers"):
            return True
        if key == "prefetch_indexing":
            # Its prefetches are PTX; HIP drops them (ConfigSpec also needs a
            # CUDA target: CompileEnvironment.ptx_capability).
            return self.uses_triton_compiler and not _compat.is_hip()
        if key == "waves_per_eu":
            return _compat.is_hip()
        if key == "transposed_dot_loads":
            # The transposing shared-memory reads it relies on are ROCm's
            # (``memory_ops._dot_operand_load_order``).
            return self.name == "triton" and _compat.is_hip()
        if key == "matrix_instr_nonkdim":
            return _compat.supports_amd_cdna_tunables()
        if key == "xcd_remap":
            # Accepted on all AMD CDNA.  On single-XCD devices it normalizes to a
            # no-op (ConfigSpec.normalize) and is excluded from the search space
            # (ConfigSpec.flat_config) rather than rejected.
            return _compat.supports_amd_cdna_tunables()
        if key == "flatten_dot_stores":
            # ``dot_stores``.  ConfigSpec accepts it only for an AMD CDNA
            # compile device; a kernel without a store of a dot result drops
            # it (ConfigSpec.normalize).
            return self.name == "triton" and _compat.is_hip()
        if key == "reduction_splits":
            # ``reduction_split``; a kernel without the row reduction it
            # splits drops it (ConfigSpec.normalize).
            return self.name == "triton" and _compat.is_hip()

        if key in _compat.get_mtia_tunable_fragments():
            return _compat.supports_mtia_tunables()
        return super().supports_config_key(key)

    def register_search_surface(
        self, device_ir: DeviceIR, config_spec: ConfigSpec
    ) -> None:
        """Search ``transposed_dot_loads`` when a load inside a device loop
        (in its body or a branch nested in it) can take the transposed order
        (``memory_ops.transposed_dot_load_permute``).  Codegen checks the loop
        again (``memory_ops._in_device_loop``), with what only the config
        decides: a reduction loop exists only when the config rolls it.
        Search ``flatten_dot_stores`` when a store writes a dot result
        (``dot_stores.has_dot_store``), and ``reduction_splits`` for a row
        reduction it can split (``reduction_split.analyze_reduction_split``)."""
        from ...autotuner.config_spec import ReductionSplitSpec
        from ..compile_environment import CompileEnvironment
        from ..device_ir import ForLoopGraphInfo
        from ..device_ir import control_flow_parent_ids
        from .memory_ops import transposed_dot_load_permute
        from .reduction_split import analyze_reduction_split

        super().register_search_surface(device_ir, config_spec)
        if config_spec.supports_config_key("flatten_dot_stores"):
            from .dot_stores import has_dot_store

            config_spec.has_dot_stores = has_dot_store(device_ir.graphs)
        if config_spec.supports_config_key("reduction_splits"):
            env = CompileEnvironment.current()
            plan = analyze_reduction_split(device_ir)
            if plan is not None:
                config_spec.backend_facts = TritonSearchFacts(plan)
                config_spec.reduction_splits.append(
                    ReductionSplitSpec(
                        [plan.rdim],
                        env.block_sizes[plan.root_block].size_hint(),
                        plan.length,
                        plan.row_bytes,
                        plan.splittable,
                    )
                )
        if not config_spec.supports_config_key("transposed_dot_loads"):
            return
        parents = control_flow_parent_ids(device_ir.graphs)
        graphs = {graph_info.graph_id: graph_info for graph_info in device_ir.graphs}

        def in_device_loop(graph_id: int | None) -> bool:
            while graph_id is not None:
                if isinstance(graphs[graph_id], ForLoopGraphInfo):
                    return True
                graph_id = parents.get(graph_id)
            return False

        config_spec.transposed_dot_loads_available = any(
            transposed_dot_load_permute(node) is not None
            for graph_info in device_ir.graphs
            if in_device_loop(graph_info.graph_id)
            for node in graph_info.graph.nodes
        )

    def create_reduction_strategy(
        self,
        fn: DeviceFunction,
        block_id: int,
        reduction_loop: int | None,
    ) -> TileStrategy:
        from .reduction_split import SplitLoopedReductionStrategy
        from .reduction_split import SplitPersistentReductionStrategy
        from .reduction_split import configured_reduction_split
        from .reduction_split import reduction_split_plan

        plan = reduction_split_plan()
        if plan is not None and plan.rdim == block_id:
            split = configured_reduction_split(fn, plan)
            if split > 1:
                if reduction_loop is None:
                    return SplitPersistentReductionStrategy(fn, block_id, split, plan)
                return SplitLoopedReductionStrategy(
                    fn, block_id, reduction_loop, split, plan
                )
        return super().create_reduction_strategy(fn, block_id, reduction_loop)

    def kernel_generators(self) -> tuple[KernelGenerator, ...]:
        from .reduction_split import unsplit_under_transforms

        return (unsplit_under_transforms(),)

    def transform_launch_grid(self, fn: DeviceFunction, grid_expr: ast.AST) -> ast.AST:
        from .reduction_split import split_launch_grid

        return split_launch_grid(fn, grid_expr)

    def finalize_host_statements(
        self, codegen: GenerateAST, host: HostFunction, statements: list[ast.AST]
    ) -> tuple[list[ast.AST], list[ast.AST]]:
        from .reduction_split import finish_split_reduction

        return finish_split_reduction(codegen, statements), []

    def autotuner_heuristics(self) -> tuple[AutotunerHeuristicType, ...]:
        from ..autotuner_heuristics.triton import TRITON_HEURISTICS

        return TRITON_HEURISTICS

    def cross_loop_pipelines(self) -> tuple[str, ...]:
        if _compat.is_hip():
            # static arrival-counter waits lower to portable Triton on HIP
            # (cross_loop_codegen's _wait_for_counter: acquire atomic_add
            # polls plus tl.debug_barrier, no PTX).  dynamic keeps PTX spins
            # for its warp-specialized token waits and stays NVIDIA-only.
            # Inherited by Gluon and TileIR, which do not run on HIP today;
            # the narrowing is correct for them too when they do.
            return ("barrier", "static")
        return super().cross_loop_pipelines()

    @property
    def defers_compiler_seeds(self) -> bool:
        # The Triton family's heuristics and its (default) postprocessing set
        # only the seed fields.
        return True

    # A device tensor that holds more elements per thread than this spills
    # its registers, and its unrolled code can take LLVM and ptxas minutes
    # (``exc.OversizedThreadTensor``); None warns of none.
    thread_tensor_elements_limit: int | None = 512

    def after_codegen(self, bound: BoundKernel[Any], config: Config) -> None:
        if self.thread_tensor_elements_limit is not None:
            from ..compile_environment import warn_oversized_thread_tensor

            # Block sizes resolve through the host function's origins.
            host_function = bound.host_function
            assert host_function is not None
            with host_function:
                warn_oversized_thread_tensor(
                    config, 32 * config.num_warps, self.thread_tensor_elements_limit
                )

    def tunable_fragments(self) -> dict[str, ConfigSpecFragment]:
        from ..._compat import get_mtia_tunable_fragments
        from ..._compat import is_hip
        from ..._compat import supports_amd_cdna_tunables
        from ..._compat import supports_mtia_tunables
        from ...autotuner.config_fragment import EnumFragment

        if not is_hip() and not supports_mtia_tunables():
            return {}
        fragments: dict[str, ConfigSpecFragment] = {}
        if is_hip():
            # A value of 0 leaves occupancy unconstrained, matching Triton's default.
            fragments["waves_per_eu"] = EnumFragment(choices=(0, 1, 2, 3, 4))
            if supports_amd_cdna_tunables():
                fragments["matrix_instr_nonkdim"] = EnumFragment(choices=(0, 16, 32))

        if supports_mtia_tunables():
            fragments.update(get_mtia_tunable_fragments())

        return fragments

    def probe_long_autotune_kernels(self, config_spec: ConfigSpec) -> bool:
        return True

    def autotune_short_kernel_below_us(self, config_spec: ConfigSpec) -> float | None:
        # On ROCm the search's CUDA event pair around one flushed launch
        # reads a floor of about 6.5 us in 40 ns steps (MI350, ROCm 7.0.2):
        # every vector_add config of 16384-131072 elements, which the
        # benchmark harness's graph timer reads at 2.0-3.7 us, read
        # 6.48-6.68 us, 30-130 of them tied at the best reading, and the
        # search returned configs up to 1.5 us behind the best tied one. A
        # search whose best initial config reads below 64 us therefore
        # reads every later candidate from batched graph replays in its
        # benchmark worker, which rank those configs as the harness does
        # (``PopulationBasedSearch._settle_on_graph_replays``). NVIDIA
        # builds keep the event timer.
        if torch.version.hip is None:
            return None
        return 64.0

    def setup_compile_cache_dir(self, device_index: int) -> None:
        in_search = variable_here("TRITON_CACHE_DIR") is not None
        if "TRITON_CACHE_DIR" not in os.environ and not in_search:
            from ...autotuner.local_cache import helion_triton_cache_dir

            triton_dir = helion_triton_cache_dir(device_index)
            os.environ["TRITON_CACHE_DIR"] = triton_dir
            log.debug("Set TRITON_CACHE_DIR=%s", triton_dir)

    def make_ephemeral_cache(
        self,
    ) -> contextlib.AbstractContextManager[None] | None:
        # HELION_KEEP_TRITON_CACHE is a deprecated alias kept for backward
        # compatibility; HELION_KEEP_CACHE is the canonical control.
        if (
            self.keep_compile_cache_requested()
            or os.environ.get("HELION_KEEP_TRITON_CACHE", "") == "1"
        ):
            return None
        return self._ephemeral_triton_cache()

    @contextlib.contextmanager
    def _ephemeral_triton_cache(self) -> Generator[None, None, None]:
        """Redirect Triton cache to a temporary dir during autotuning.

        All candidate compilations write to an ephemeral directory that is
        deleted on exit.  The winning config is recompiled afterward into the
        real cache by the caller.
        """
        from triton.runtime._async_compile import active_mode

        # ``triton.AsyncCompileMode`` compiles in other threads: to the cache of the user.
        mode = active_mode.set(None)
        try:
            with temporary_cache_directory(
                "TRITON_CACHE_DIR", "helion_autotune_"
            ) as ephemeral:
                log.debug("Ephemeral Triton cache: %s", ephemeral)
                yield
        finally:
            active_mode.reset(mode)

    def finalize_ephemeral_cache(
        self, bound_kernel: BoundKernel[Any], config: Config
    ) -> None:
        """Clear Triton's in-memory JIT cache for the compiled kernel.

        After autotuning in an ephemeral cache dir, device_caches on the
        JITFunction still holds the compiled binary.  Clearing it forces
        Triton to recompile (and write to TRITON_CACHE_DIR) on the next call.

        Clear every equivalent wrapper, including when the autotuner minimized
        the winning config and rendered a new wrapper without launching it.
        """
        for stored_config, compiled_fn in bound_kernel._matching_compiled_configs(
            config
        ):
            triton_jit_fn = compiled_fn.__globals__.get(
                f"_helion_{bound_kernel.kernel.name}"
            )
            if triton_jit_fn is not None and hasattr(triton_jit_fn, "device_caches"):
                triton_jit_fn.device_caches.clear()
            bound_kernel._compile_cache.pop(stored_config, None)
            bound_kernel._cache_path_map.pop(stored_config, None)

    def compiled_cache_key(
        self, bound_kernel: BoundKernel[Any], compiled_fn: object
    ) -> str | None:
        # The jit_fn that - for helion - starts with _helion_
        triton_jit_fn = compiled_fn.__globals__.get(  # type: ignore[attr-defined]
            f"_helion_{bound_kernel.kernel.name}"
        )
        if triton_jit_fn is None:
            return None
        try:
            for cache_tuple in triton_jit_fn.device_caches.values():
                compiled_kernels = cache_tuple[0]
                for compiled_kernel in compiled_kernels.values():
                    h = getattr(compiled_kernel, "hash", None)
                    if h is not None:
                        return base64.b32encode(bytes.fromhex(h)).decode().rstrip("=")
        except (AttributeError, IndexError, TypeError, ValueError):
            # device_caches, cache-tuple layout, and CompiledKernel.hash are
            # Triton-internal details that may change across Triton versions
            # return None gracefully if this fails
            return None
        return None

    def dtype_str(self, dtype: torch.dtype) -> str:
        from torch._inductor.utils import triton_type

        return triton_type(dtype)

    def acc_type(self, dtype: torch.dtype) -> str:
        from torch._inductor.codegen.triton import triton_acc_type

        return triton_acc_type(dtype)

    def bounded_uint64_grid_expr(self, value: str) -> str:
        # A loaded UInt64 origin otherwise makes a provably small index unsigned.
        return self.cast_expr(value, self.dtype_str(torch.int64))

    def unbounded_uint64_grid_expr(self, name: str, value: str) -> str:
        if self.name != "triton":
            return super().unbounded_uint64_grid_expr(name, value)
        from ..device_function import DeviceFunction

        DeviceFunction.current().triton_unbounded_uint64_axes.add(name)
        return self.uint64_expr(value)

    def finalize_kernel_def(
        self,
        fn_def: ast.FunctionDef,
        prefix: list[ast.stmt],
        ctx: DeviceBodyContext,
    ) -> list[ast.stmt]:
        if axes := ctx.device_function.triton_unbounded_uint64_axes:
            from ..uint64_grid import narrow_uint64_grid_uses

            narrow_uint64_grid_uses(
                fn_def,
                axes,
                lambda v: expr_from_string("tl.cast({v}, tl.int64)", v=v),
                {
                    "triton_helpers.div_floor_integer": 2,
                    "triton_helpers.remainder_integer": 1,
                },
                self.name,
            )
        from ..compile_environment import CompileEnvironment

        if (
            self.name == "triton"
            and ctx.device_function.config.reduction_fusion
            and CompileEnvironment.current().settings.fast_math
        ):
            # The config asks to fold reductions that read the same row: a
            # rolled max and the exp-sum that subtracts it, too, under the
            # kernel's fast_math, as the online softmax can round the sum of a
            # smooth ascending row worse than the two loops (and eager) do.
            fold_online_softmax(fn_def)
        return super().finalize_kernel_def(fn_def, prefix, ctx)

    _device_helpers: str = "helion_triton_helpers"

    def device_error_stmt(self, message: str) -> str:
        return f"{self._device_helpers}.device_error({message!r})"

    def double_from_bits(self, bits: str) -> str:
        # Triton's launcher can specialize a small int to int32.
        return f"tl.cast(tl.cast({bits}, tl.int64), tl.float64, bitcast=True)"

    def cast_expr(self, expr_str: str, dtype_str: str) -> str:
        return f"tl.cast({expr_str}, {dtype_str})"

    @property
    def _lift_host_division(self) -> bool:
        return self.codegen_name == "triton"

    @property
    def _checks_scalar_errors(self) -> bool:
        # TileIR shares the Triton frontend and its device_error_stmt,
        # including for the existing scale preconditions.
        return True

    @property
    def _scalar_integer_range(self) -> tuple[int, int]:
        return -(2**63), 2**64

    @property
    def integer_quotient_truncates(self) -> bool:
        return True

    @property
    def rounds_floats_as_floats(self) -> bool:
        # TileIR's compiler fails on libdevice's calls.
        return self.uses_triton_compiler

    def float_rounding_expr(self, rounding: str, operand: str) -> str:
        from .printer import scalar_float_type

        # Widened first, as the integer rounding is: libdevice's float32
        # floor and ceiling flush a subnormal to zero.  ``nearbyint`` takes
        # a half to the even neighbour, as ``round`` does.  ``+ 0.0`` makes
        # a negative zero (the ceiling of -0.25) the +0.0 of the integer.
        function = "nearbyint" if rounding == "round" else rounding
        widened = f"tl.cast({operand}, {scalar_float_type()})"
        return f"(libdevice.{function}({widened}) + 0.0)"

    def join_cast_template(self) -> str | None:
        # A 16-bit true division stays fp32 (the consumer casts), so a value
        # can hold fp32 although its FX dtype is fp16/bf16.
        return "{x}.to({like}.dtype)"

    def arange_expr(
        self,
        offsets_var: str,
        lid: str,
        block_size_var: str,
        dtype: str,
        *,
        axis: int = 0,
    ) -> str:
        return f"{offsets_var} = {lid} * {block_size_var} + tl.arange(0, {block_size_var}).to({dtype})"

    def loop_index_expr(
        self, offset_var: str, block_size_var: str, dtype: str, *, axis: int
    ) -> str:
        return f"{offset_var} + tl.arange(0, ({block_size_var})).to({dtype})"

    def scalar_load_expr(self, tensor_name: str, index_expr: str | None = None) -> str:
        if index_expr is None:
            return f"tl.load({tensor_name})"
        return f"tl.load({tensor_name} + {index_expr})"

    def cast_where_arm(
        self, value: ast.AST, original: torch.dtype, dtype: torch.dtype
    ) -> ast.AST:
        if (
            {original, dtype} == _HALVES
            and lowers_to_ptx()
            and (self.name != "triton" or dtype is torch.bfloat16)
        ):
            # (For the reason in ``TritonHandlerOpOverrides.to_dtype``.  The other direction
            # goes through fp32 below.)
            value = self.cast_ast(value, torch.float32)
        if self.name != "triton" or torch.bfloat16 not in (original, dtype):
            return super().cast_where_arm(value, original, dtype)

        from ..device_function import DeviceFunction
        from ..inductor_lowering import CodegenState
        from .scan_ops import _bfloat16_unary
        from .scan_ops import _bfloat16_widen

        state = CodegenState(DeviceFunction.current().codegen, None)

        def helper(name: str, arg: ast.AST) -> ast.AST:
            # Preserve the reserved identifier marker through AST formatting.
            return expr_from_string(
                "{fn}({arg})", fn=ast.Name(name, ast.Load()), arg=arg
            )

        if dtype is torch.bfloat16:
            if original is torch.bfloat16:
                return value
            return helper(_bfloat16_unary(state, negate=False), value)
        widened = helper(_bfloat16_widen(state), value)
        return widened if dtype is torch.float32 else self.cast_ast(widened, dtype)

    def where_expr(self, mask: str, true_val: str, false_val: str) -> str:
        return f"tl.where({mask}, {true_val}, {false_val})"

    def mask_padded_range_lanes(
        self, value: str, length: int, dim: int, ndim: int, identity: str
    ) -> str | None:
        from ..indexing_strategy import padded_lanes_mask

        return self.where_expr(padded_lanes_mask(length, dim, ndim), value, identity)

    def minimum_expr(self, a: str, b: str) -> str:
        return f"tl.minimum({a}, {b})"

    def arange_index_expr(self, block_size_var: str, dtype: str) -> str:
        return f"tl.arange(0, {block_size_var}).to({dtype})"

    def zeros_expr(self, shape: str, dtype: str) -> str:
        return f"tl.zeros({shape}, {dtype})"

    def reshape_expr(self, expr: str, shape: str) -> str:
        return f"tl.reshape({expr}, {shape})"

    def broadcast_to_expr(self, expr: str, shape: str) -> str:
        return f"tl.broadcast_to({expr}, {shape})"

    def one_element_block_expr(self, expr: str, shape: str) -> str | None:
        # A value typed with one element is a block or a scalar in Triton's
        # code: a load or an atomic through scalars and slices of one element
        # is a scalar (KNOWN_GAPS.md, load-through-scalars-is-rank-0), and
        # hl.full builds a block.  A subscript by the typed dims fails on
        # the scalar ("too many indices for tensor of rank 0"); the reshape
        # to no dims takes either form, and the broadcast gives the block.
        return self.broadcast_to_expr(self.reshape_expr(expr, "[]"), shape)

    def maybe_reshape_reduction(
        self,
        expr: str,
        source_shape: Sequence[int],
        target_shape: Sequence[int],
        target_shape_expr: str,
    ) -> str:
        # Triton reductions over a 1D tile produce a scalar even when
        # keepdim=True makes the logical result shape [1]. tl.reshape() only
        # accepts block tensors here, so leave the scalar and let later ops
        # broadcast it.
        if not source_shape and math.prod(target_shape) == 1:
            return expr
        return self.reshape_expr(expr, target_shape_expr)

    def reduction_index_expr(
        self, block_size_var: str, dtype: str, block_idx: int, *, axis: int
    ) -> str:
        return f"tl.arange(0, {block_size_var}).to({dtype})"

    def reduction_loop_index_dtype(
        self, index_dtype: torch.dtype, stop: int | None, step: int
    ) -> torch.dtype:
        # ``roffset + tl.arange(...).to(T)``: Triton types a ``tl.range``'s
        # offset by promoting its start 0, its stop and its step, and
        # promotes the offset with the positions of
        # ``reduction_position_type``.  For a literal or constexpr stop T is
        # that promotion, with the stop as ``reduction_loop_stop_expr``
        # writes it (``_reduction_loop_counter_dtype``), so that Triton's CPU
        # interpreter, whose offset is a Python int, computes the positions
        # in it as the compiled code does.  A loop-carried accumulator keeps
        # the type of its first value, and Triton refuses one that the loop
        # reassigns another.  A symbolic stop is typed by its value at the
        # launch (int64 from 2**31): T is the positions' dtype, and the
        # positions and the accumulator's first value are promoted with the
        # stop's type (``reduction_loop_symbolic_stop_expr``).
        positions = _reduction_position_dtype(index_dtype)
        if stop is None:
            return positions
        return _triton_integer_promotion(
            _reduction_loop_counter_dtype(stop, step), positions
        )

    def reduction_loop_stop_expr(self, expr: str, stop: int | None, step: int) -> str:
        # Triton types a literal or constexpr stop int32 below 2**31 and
        # uint32 below 2**32 (``to_tensor_type``), and the loop's counter
        # with it, and builds the loop as an ``scf.for`` without its
        # signedness (``CodeGenerator.visit_For``), which compares the
        # counter with the stop signed.  With a uint32 stop a loop from 0
        # ran no iteration, and an int32 counter has to hold the value it
        # takes after the last chunk, the stop rounded up to a multiple of
        # the step.  Where it does not, the stop takes int64, and the
        # counter with it.
        if (
            stop is not None
            and stop < 2**32
            and _reduction_loop_counter_dtype(stop, step) == torch.int64
        ):
            return self.cast_expr(expr, self.dtype_str(torch.int64))
        return expr

    def reduction_loop_symbolic_stop_expr(self, expr: str, stop: str) -> str:
        # Triton types a number argument by its value at the launch, int64
        # from 2**31, and the loop's offset with it.  ``0 * stop`` promotes
        # ``expr`` alike, also in Triton's CPU interpreter, whose offset is
        # a Python int and whose number argument is a tensor of that type; a
        # launch whose stop is an int32 compiles to the code it had (the
        # zero folds).
        return f"({expr} + 0 * ({stop}))"

    def reduction_loop_bounds_from_host(self, index_dtype: torch.dtype) -> bool:
        # Device code computes an expression of size arguments in the type
        # that Triton gives them by their values at the launch, int32 below
        # 2**31, where it can wrap (``8 * x_size_1``; KNOWN_GAPS.md,
        # int-argument-typed-by-its-value-on-triton).  And Triton types the
        # loop's counter by its stop: an int32 stop past 2**31 minus the
        # chunk gives a last increment that wraps below it (``scf.for``
        # compares signed), and the loop does not end.  The host computes
        # both as Python ints, the stop rounded up to a multiple of the
        # chunk, and each argument takes the type of its value.
        #
        # Only under an 8- or 16-bit index dtype, whose positions this
        # backend moves to int32 (``_reduction_position_dtype``) and whose
        # code changes in any case, and in a kernel that takes
        # ``torch.max`` or ``torch.min`` over a dim of more than one element,
        # which did not compile before their decomposition
        # (``has_extremum_with_index``).  Under a
        # 32- or 64-bit one the loops of other kernels are those that
        # pretuned and searched configs were measured with, and a loop that
        # runs to a stop other than its mask's extent compiles to other
        # machine code: ptxas no longer keeps the loop's loads in flight
        # together (KNOWN_GAPS.md,
        # looped-reduction-over-a-symbolic-stop-near-int32-on-triton).
        from ..compile_environment import CompileEnvironment

        return (
            torch.iinfo(index_dtype).bits < 32
            or CompileEnvironment.current().has_extremum_with_index
        )

    def reduction_position_type(self, index_dtype: torch.dtype) -> str:
        return self.index_type_str(_reduction_position_dtype(index_dtype))

    def reduction_index_zero_expr(self, dtype: str) -> str:
        # Triton requires block shapes to be powers of 2. As of triton 3.8.0
        # (triton-lang/triton#10687, 2026-06), is_power_of_two(0) returns False,
        # so validate_block_shape rejects a length-0 tensor. Emit a length-1
        # index instead -- the accompanying ``index < 0`` mask is all-False, so
        # nothing is ever loaded/stored for the empty reduction dimension.
        return f"tl.zeros([1], {dtype})"

    def static_rdim_size(self, numel: int) -> int:
        # Pair with reduction_index_zero_expr: an empty (length-0) axis uses a
        # length-1 index, so its block extent must also be 1, not 0. Triton
        # rejects length-0 block shapes (is_power_of_two(0) is False), and a
        # 0-extent value would also mismatch the length-1 index shape in the
        # generated tl.store/tl.load. The all-False mask keeps it a no-op.
        return max(super().static_rdim_size(numel), 1)

    def next_power_of_2_host_expr(self, expr: str) -> str:
        return f"triton.next_power_of_2({expr})"

    def dynamic_rdim_size_expr(self, expr: str) -> str:
        # As in static_rdim_size: an empty axis still needs a length-1 block,
        # and triton.next_power_of_2(0) is 0.
        return f"max({self.next_power_of_2_host_expr(expr)}, 1)"

    @property
    def function_decorator(self) -> str:
        return "triton.jit"

    def function_decorator_for_args(self, args: Sequence[Argument]) -> str:
        from ..compile_environment import CompileEnvironment
        from ..device_function import SymbolArgument
        from ..device_function import TensorSizeArg
        from ..device_function import TensorStrideArg

        # Default to Triton's own behavior: let Triton specialize on values and
        # alignment.  This enables vectorized loads (constexpr 1 for inner
        # strides, divisibility-by-16 hint for sizes) at the cost of an
        # occasional Triton recompile when a value crosses a specialization
        # boundary (e.g. size 1 -> 2, alignment changes).
        if not CompileEnvironment.current().settings.triton_do_not_specialize:
            return self.function_decorator

        do_not_specialize = [
            arg.name
            for arg in args
            if isinstance(arg, (TensorSizeArg, TensorStrideArg, SymbolArgument))
        ]
        if not do_not_specialize or not _triton_jit_supports_do_not_specialize():
            return self.function_decorator
        return (
            f"{self.function_decorator}("
            f"do_not_specialize={do_not_specialize!r}, "
            f"do_not_specialize_on_alignment={do_not_specialize!r})"
        )

    @property
    def constexpr_type(self) -> str:
        return "tl.constexpr"

    @property
    def default_launcher_name(self) -> str:
        return "_default_launcher"

    def embedded_helper_source(self, body: str) -> str:
        """Inline the Helion device helpers referenced by generated Triton."""
        statements: list[ast.stmt] = []
        if "helion_tensor_maps." in body:
            from ...runtime.triton import tensor_maps

            # Host code, which the kernel defined after it may hide a builtin
            # from (a kernel named ``tuple``).
            statements += private_module_statements(
                inspect.getsource(tensor_maps),
                "_make_helion_tensor_maps",
                ["prefetch_map"],
                bind_builtins=True,
            )
            statements += ast.parse(
                "helion_tensor_maps = _make_helion_tensor_maps()"
            ).body
        if "helion_triton_helpers" in body:
            accesses = {
                attr
                for scope in compiled_scopes(
                    "from __future__ import annotations\n" + body
                )
                for name, attr in global_name_accesses(scope)
                if name == "helion_triton_helpers"
            }
            if accesses:
                statements += self._device_helper_statements(accesses)
        return ast.unparse(ast.Module(body=statements, type_ignores=[]))

    @staticmethod
    def _device_helper_statements(accesses: set[str | None]) -> list[ast.stmt]:
        # CPU code generation also works on builds without Triton installed.
        path = Path(__file__).parents[2] / "runtime" / "triton" / "helpers.py"
        source = path.read_text(encoding="utf-8")
        helpers = ast.parse(source)
        if accesses == {"device_error"}:
            # A precondition alone needs only the builtin, not the JIT helpers.
            builtin = next(
                node
                for node in helpers.body
                if isinstance(node, ast.FunctionDef) and node.name == "device_error"
            )
            return (
                private_module_statements(
                    "import triton.language as tl\nfrom triton.language.semantic import TritonSemantic\n"
                    + ast.unparse(builtin),
                    "_make_helion_triton_helpers",
                    ["device_error"],
                )
                + ast.parse(
                    'helion_triton_helpers = types.ModuleType("helion_triton_helpers")\n'
                    "helion_triton_helpers.device_error = _make_helion_triton_helpers().device_error"
                ).body
            )

        exports = next(
            node.value
            for node in helpers.body
            if isinstance(node, ast.Assign)
            and any(
                isinstance(target, ast.Name) and target.id == "__all__"
                for target in node.targets
            )
        )
        names = {name for name in accesses if name is not None}
        if unsupported := names - {"device_error", *ast.literal_eval(exports)}:
            raise ValueError(
                f"unsupported standalone Triton helpers: {sorted(unsupported)}"
            )
        # A bare module read (None) can pass any helper through an alias.
        # Give the helpers their own globals, as Triton's interpreter requires.
        return inlined_module_statements(source, "helion_triton_helpers")

    def check_export(self, bound: BoundKernel[Any], options: OutputCodeOptions) -> None:
        super().check_export(bound, options)
        # ``hl.prefetch_code()``'s call compiles under a compiler hook that
        # the import of its module installs, and the dependency-free module
        # drops the import: nothing that can be inlined stands in for it.
        # Every config emits the call of a site that binding recorded.
        if not options.allow_helion_deps and bound.env.prefetch_code_sites:
            raise NotImplementedError(
                f"cannot export {bound.kernel.name!r} without helion deps: it "
                "calls hl.prefetch_code(), which compiles under a compiler "
                "hook of helion.runtime.triton.prefetch_code"
            )

    @property
    def dependency_free_launcher_info(self) -> LauncherInfo:
        # get_num_sm / get_num_xcd / set_triton_allocator are launcher functions
        # the generated host wrapper calls as ``helion.runtime.<fn>(``; the shim
        # re-exports them (with the launcher) so those verbatim calls resolve.
        return LauncherInfo(
            launcher_module="helion.runtime.triton.launcher",
            launcher_symbol="default_launcher",
            launcher_alias="_default_launcher",
            deps="torch + triton",
            runtime_helper_names=("get_num_sm", "get_num_xcd", "set_triton_allocator"),
        )

    @property
    def library_imports(self) -> dict[str, str]:
        return {
            "math": "import math",
            "operator": "import operator",
            "torch": "import torch",
            "helion": "import helion",
            "hl": "import helion.language as hl",
            "triton": "import triton",
            "tl": "import triton.language as tl",
            "triton_helpers": "from torch._inductor.runtime import triton_helpers",
            "tl_math": "from torch._inductor.runtime.triton_helpers import math as tl_math",
            "libdevice": "from torch._inductor.runtime.triton_compat import libdevice",
            "_helion_tensor_descriptor": "from triton.tools.tensor_descriptor import TensorDescriptor as _helion_tensor_descriptor",
            "helion_dist_utils": "from helion.runtime.triton import dist_utils as helion_dist_utils",
            "helion_prefetch_code": "from helion.runtime.triton import prefetch_code as helion_prefetch_code",
            "helion_tma_cache_policy": "from helion.runtime.triton import tma_cache_policy as helion_tma_cache_policy",
            "helion_tensor_maps": "from helion.runtime.triton import tensor_maps as helion_tensor_maps",
            "helion_triton_helpers": "from helion.runtime.triton import helpers as helion_triton_helpers",
            "nvshmem": "import torch.distributed._symmetric_memory._nvshmem_triton as nvshmem",
            "requires_nvshmem": "from torch.distributed._symmetric_memory._nvshmem_triton import requires_nvshmem",
            "_default_launcher": "from helion.runtime import default_launcher as _default_launcher",
            "fast_dividef": "from triton.language.extra.libdevice import fast_dividef",
            "fast_expf": "from triton.language.extra.libdevice import fast_expf",
        }

    def program_id_expr(self, dim: int, *, index_dtype: str) -> str:
        if index_dtype != "tl.int32":
            return f"tl.program_id({dim}).to({index_dtype})"
        return f"tl.program_id({dim})"

    def cdiv_expr(self, numel: str, block_size: str, *, is_device: bool) -> str:
        if is_device:
            return f"tl.cdiv({numel}, {block_size})"
        return f"triton.cdiv({numel}, {block_size})"

    def inductor_op_overrides(self) -> InductorOpOverrides:
        from .overrides import HelionTritonOverrides

        return HelionTritonOverrides()

    def grid_index_expr(
        self, offset_var: str, block_size_var: str, dtype: str, *, axis: int
    ) -> str:
        if block_size_var == "1":
            return f"{offset_var} + tl.zeros([1], {dtype})"
        return f"({offset_var} + tl.arange(0, ({block_size_var}))).to({dtype})"

    def float_sum_with_identity(self, value: str) -> str:
        return f"({value} + 0.0)"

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
        if dtype is not None and reduction_type in {"sum", "prod"}:
            # Accumulate in the computation dtype (fp32 for fp16/bf16) as torch
            # does; tl.sum of an fp16 tensor adds in fp16.
            input_name = f"{input_name}.to({self.dtype_str(dtype)})"
        if reduction_type == "sum":
            value = f"tl.sum({input_name}, {dim})"
            # tl.sum starts with a lane. Eager starts with positive zero,
            # so even a whole block of negative zeros sums to +0.0.
            if dtype is not None and dtype.is_floating_point:
                return self.float_sum_with_identity(value)
            return value
        if reduction_type in {"max", "min"}:
            from ..compile_environment import CompileEnvironment

            if CompileEnvironment.current().settings.fast_math:
                return f"tl.{reduction_type}({input_name}, {dim})"

            # tl.max/tl.min drop NaN; torch.amax/amin propagate it.
            return (
                f"{self._device_helpers}.{reduction_type}_propagate_nan"
                f"({input_name}, {dim})"
            )
        if reduction_type == "prod":
            return f"triton_helpers.prod({input_name}, {dim})"
        if reduction_type == "any":
            return f"triton_helpers.any({input_name}, {dim})"
        raise exc.BackendUnsupported(self.name, f"reduction {reduction_type!r}")

    def reduction_combine_expr(
        self,
        reduction_type: str,
        acc: str,
        val: str,
        dtype: torch.dtype,
    ) -> str:
        if reduction_type == "prod":
            # Inductor's ops.mul casts the product to the reduction's output
            # dtype; for an fp16 prod that would turn the fp32 loop-carried
            # accumulator into fp16, which Triton rejects.
            return f"{acc} * {val}.to({self.dtype_str(dtype)})"
        return super().reduction_combine_expr(reduction_type, acc, val, dtype)

    def is_indexed_reduction(self, reduction_type: str) -> bool:
        return reduction_type in {"argmin", "argmax"}

    def _argreduce_helper(self, helper: str) -> str:
        """The function that the device code calls for Inductor's argreduce
        helper ``helper`` (``max_with_index`` and the others).

        Triton's CPU interpreter runs this backend's kernels: they call
        Helion's wrappers of Inductor's helpers, which run as compiled
        Triton does there and are Inductor's when compiled.  Gluon and
        TileIR kernels, which it does not run, call Inductor's, as before
        the wrappers. A kernel that reserves ``helion_triton_helpers`` calls
        copies of the wrappers in its own module
        (``_copied_argreduce_helpers``): the kernel's host or device
        function takes the name, its host code binds or reads it (a
        parameter, a local, a global), an ``hl.triton_kernel`` source names
        it, or an ``hl.inline_triton`` snippet can bind it
        (``raw_inline_can_bind``).
        """
        from ..device_function import DeviceFunction
        from .inline_triton_ops import inline_module_names
        from .inline_triton_ops import raw_inline_can_bind

        name = "helion_triton_helpers"
        if self.name != "triton":
            return f"triton_helpers.{helper}"
        fn = DeviceFunction.current()
        if (
            name in inline_module_names(fn)
            or raw_inline_can_bind(fn, name)
            or fn.module_helper_name(name, f"_{name}") != name
        ):
            return _copied_argreduce_helpers(fn)[helper]
        return f"{name}.{helper}"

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
        helper = "max" if reduction_type == "argmax" else "min"
        return (
            f"{self._argreduce_helper(f'{helper}_with_index')}("
            f"{input_name}, {index_value}, {dim})[1].to({self.dtype_str(output_dtype)})"
        )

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
        helper = "maximum" if reduction_type == "argmax" else "minimum"
        return [
            (
                f"{acc}, {acc_index} = {self._argreduce_helper(f'{helper}_with_index')}"
                f"({acc}, {acc_index}, {value}, {index})"
            )
        ]

    def _integer_full(self, shape_dims: list[str]) -> str:
        return "helion_triton_helpers.integer_full"

    def full_expr(
        self, shape_dims: list[str], value_expr: str, dtype: torch.dtype
    ) -> str:
        full = (
            "tl.full"
            if dtype.is_floating_point or dtype.is_complex
            else self._integer_full(shape_dims)
        )
        return (
            f"{full}([{', '.join(shape_dims)}], {value_expr}, {self.dtype_str(dtype)})"
        )

    def filled_number_expr(self, value: bool | float, dtype: torch.dtype) -> str | None:
        # Triton compiles a constant of an fp8 dtype only for a value that
        # the dtype holds.  Eager fills with the value of the dtype that the
        # number converts to, and refuses a number past the dtype (on the
        # device also as the operand of ``torch.where``).  A number that
        # the dtype holds stays as it is written.
        from .overrides import stored_fp8_number

        if (
            type(value) is int
            and dtype in (torch.float16, torch.bfloat16, torch.float32)
            and abs(value) > 2**24
            and -(2**63) <= value < 2**64
        ):
            return f"tl.cast({value}, tl.float32)"
        if dtype.is_floating_point and value == 0 and math.copysign(1.0, value) < 0:
            return self.scalar_literal_expr(value)
        if dtype not in _FP8:
            return None
        if isinstance(value, float) and math.isnan(value):
            # Eager fills with the NaN of the number's sign, the byte 0x7F
            # or 0xFF in either dtype.  No NaN constant of fp8e4nv compiles,
            # and Triton's NaN constant of fp8e5 is another byte.
            bits = 0xFF if math.copysign(1.0, value) < 0 else 0x7F
            fp8 = self.dtype_str(dtype)
            return f"tl.full([], {bits}, tl.uint8).to({fp8}, bitcast=True)"
        if _is_infinity_of(value, dtype):
            return None
        largest = torch.finfo(dtype).max
        if abs(value) > largest:
            # The number is compared as it is written: Triton would round
            # one that lies less than half an fp32 step past the largest
            # value onto it and fill with that, and fails in its compiler
            # (``PassManager::run failed``) on every other one.
            raise exc.BackendUnsupported(
                self.name,
                f"a fill of a {dtype} tensor with {value!r}, which is past "
                f"the largest finite value of the dtype, {largest!r}: eager "
                "refuses to fill with a number that the dtype cannot hold",
            )
        number = stored_fp8_number(value, dtype)
        assert number is not None
        if number == 0 and math.copysign(1.0, number) < 0:
            return self.scalar_literal_expr(number)
        return None if number == value else repr(number)

    def filled_scalar_expr(
        self,
        cg: CodegenInterface,
        value: ast.AST,
        traced: object,
        dtype: torch.dtype,
        *,
        rounded: bool = False,
    ) -> ast.AST:
        # Triton's fill converts its value with the cast of its compiler,
        # which is not eager's conversion into an fp8 dtype for every kind
        # of value, and is no conversion at all for some
        # (``TritonHandlerOpOverrides.to_dtype``).
        from .printer import scalar_float_type

        if not rounded and dtype in (torch.bfloat16, torch.float32, torch.float64):
            converted = integer_float_operand(value, traced, dtype)
            if converted is not value:
                return converted

        # tl.full builds a floating constant from a Python int's double.
        # tl.cast starts from the integer itself, as eager does, including
        # the fp32 step of a conversion to a 16-bit float.
        if (
            isinstance(traced, torch.SymInt)
            and not rounded
            and dtype in (torch.float16, torch.bfloat16, torch.float32)
        ):
            from ..compile_environment import CompileEnvironment

            number = (
                CompileEnvironment.current().config_value(
                    traced, cg.device_function.config
                )
                if CompileEnvironment.has_current()
                and CompileEnvironment.current().tunable_values
                else None
            )
            if (
                number is not None
                and abs(number) > 2**24
                and -(2**63) <= number < 2**64
            ):
                return self.cast_ast(value, torch.float32)

        if (
            isinstance(traced, torch.Tensor)
            and traced.dtype in _HALVES
            and traced.dtype != dtype
        ):
            # A 16-bit value that the kernel computed may be held in fp32
            # until what reads it casts it (the quotient of two 16-bit
            # tensors).  Eager fills with the value of the 16-bit dtype:
            # from the fp32 value a float32 tile would hold a number that
            # is no value of that dtype, and an int32 tile the integer
            # below a quotient that the dtype rounds up to one.  Into a
            # tile of the value's own dtype the fill's conversion is that
            # rounding.
            value = cg.lift(self.cast_ast(value, traced.dtype))
            if dtype in _HALVES and lowers_to_ptx():
                # (For the reason in ``TritonHandlerOpOverrides.to_dtype``.)
                value = cg.lift(self.cast_ast(value, torch.float32))
        if dtype not in _FP8:
            return value
        if rounded:
            # The float rounding of a float scalar is a value of the type
            # that scalar math computes in (``float_rounding_expr``): fp64
            # where the device has it, which Triton converts to no fp8
            # dtype.  The float of a rounding that a host statement
            # computed is the host's integer instead; the conversion of an
            # fp64 value takes an integer as well.
            wide = scalar_float_type() == "tl.float64"
            source = torch.float64 if wide else torch.float32
            value = cg.lift(value)
        elif isinstance(traced, torch.SymFloat):
            # A float scalar of the kernel is an fp32.  Into float8_e5m2
            # an infinity is the largest finite value, where eager fills
            # with the infinity.
            if dtype == torch.float8_e5m2:
                return float8_e5m2_of_number(value, lambda part: cg.lift(part))
            return value
        elif isinstance(traced, torch.Tensor):
            source = traced.dtype
            if source == dtype:
                return value
            if source not in _FP8_PARTNERS:
                # Triton converts no float64, bool or integer value and no
                # value of the other fp8 dtype to this one.  Converted as a
                # tensor's elements are, an element past the dtype would
                # fill with a value, where eager's fill refuses the number;
                # a kernel learns the element when it runs and cannot.
                raise exc.BackendUnsupported(
                    self.name,
                    f"a fill of a {dtype} tensor with an element of a "
                    f"{source} tensor: eager refuses an element past the "
                    "dtype, which a kernel cannot do; fill a tensor of the "
                    "element's dtype and convert it, or make the tensor on "
                    "the host",
                )
        elif isinstance(traced, torch.SymBool):
            source = torch.bool
        else:
            # An int scalar: Triton has no cast of an integer to an fp8
            # dtype and the kernel does not compile, as with the store of
            # one (KNOWN_GAPS.md, integer-number-stored-into-an-fp8-tensor).
            return value
        # A float16, bfloat16 or float32 element, a bool or a rounding: the
        # conversion of a tensor's elements.
        from ..inductor_lowering import GenerateASTFromInductor

        converted = self.handler_op_overrides().to_dtype(
            GenerateASTFromInductor(cg, {}), value, dtype, source
        )
        return value if converted is None else expr_from_string(converted)

    def effective_num_warps(self, config: Config) -> int:
        # Workaround for triton bug: warp_specialize requires at least 4 warps
        # See: https://github.com/triton-lang/triton/issues/7354
        num_warps = config.num_warps
        if any(self.range_warp_specializes(config)):
            num_warps = max(4, num_warps)
        return num_warps

    def launcher_keyword_args(self, config: Config, *, has_barrier: bool) -> list[str]:
        from ..._compat import supported_launch_options
        from ..._compat import supports_maxnreg
        from ...autotuner.config_spec import _get_backend_tunable_keys
        from ..compile_environment import CompileEnvironment
        from ..compile_environment import warn_dropped
        from ..compile_environment import warning

        env = CompileEnvironment.current()
        supported = supported_launch_options()
        first: dict[str, object] = {
            "num_warps": self.effective_num_warps(config),
            "num_stages": self.kernel_num_stages(config),
        }
        if has_barrier:
            first["launch_cooperative_grid"] = True

        last: dict[str, object] = {}
        # Generate zebin during Intel XPU compilation so parallel candidate
        # precompilation includes native code generation, thereby reducing kernel first-launch latency.
        if (
            sys.platform == "linux"
            and env.device.type == "xpu"
            and "_triton_config_generate_native_code" not in config
        ):
            last["generate_native_code"] = True
        # Sorted: the key set is a frozenset, whose iteration order follows the
        # process hash seed, and the rendered text keys the autotune cache.
        for key in sorted(_get_backend_tunable_keys()):
            if key in config:
                last[key] = config[key]
        if "maxnreg" in config and config["maxnreg"] is not None and supports_maxnreg():
            last["maxnreg"] = config["maxnreg"]
        if config.advanced_controls_file:
            last["ptx_options"] = f"--apply-controls {config.advanced_controls_file}"
        # Settings.fp_contraction=False: Triton compiles the kernel without
        # contracting a multiply and an add into an FMA (no LLVM contract
        # flags, ptxas --fmad=false), so for out = x * y + z the PTX keeps
        #     mul.rn.f32  %r15, %r1, %r3;
        #     add.rn.f32  %r7, %r15, %r5;
        # where by default it has fma.rn.f32 %r7, %r1, %r3, %r5. tl.fma stays
        # an FMA. The launch passes it to triton.compile with num_warps.
        if not env.settings.fp_contraction:
            if supported is not None and "enable_fp_fusion" not in supported:
                raise exc.BackendUnsupported(
                    self.name,
                    "fp_contraction=False: this Triton build has no "
                    "enable_fp_fusion compile option",
                )
            last["enable_fp_fusion"] = False

        # Kernels register ``_triton_config_<option>`` tunables for options of
        # a particular Triton build (fbtriton's ``maxRegAutoWS``); a build
        # without the option rejects the launch, so such keys are dropped.
        # So is one for an option that Helion passes itself. With both,
        #     _launcher(_helion_f, ..., num_warps=4, num_stages=1, num_warps=8)
        # is a SyntaxError of the module. Helion's stays: the code or the check of
        # the config depends on it (a grid barrier hangs without a cooperative launch).
        own = first | last
        if env.pdl_entry or env.pdl_exit:
            own["launch_pdl"] = True  # (``build_launcher_args``)
        tuned: dict[str, object] = {}
        for x in config:
            if not x.startswith("_triton_config_"):
                continue
            option = x.removeprefix("_triton_config_")
            if supported is not None and option not in supported:
                if option not in _warned_unavailable_options:
                    _warned_unavailable_options.add(option)
                    warning(exc.TritonOptionUnavailable(option))
            elif option not in own:
                tuned[option] = config[x]
            elif config[x] != own[option]:
                warn_dropped(x, config[x], f"the launch has {option}={own[option]!r}")
        return [
            *(f"{option}={value}" for option, value in (first | tuned).items()),
            *(f"{option}={value!r}" for option, value in last.items()),
        ]

    def grid_barrier_stmt(self, sem_arg: str) -> str:
        return f"triton_helpers.x_grid_barrier({sem_arg})"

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
        from ..compile_environment import CompileEnvironment
        from ..cross_loop_codegen import tagged_codegen_graph
        from ..cross_loop_dsmem import cluster_size
        from ..cross_loop_dsmem import dsmem_transports
        from ..device_function import DeviceFunction
        from ..matmul_utils import kernel_holds_tensor_memory

        device_fn = DeviceFunction.current()
        if device_fn.triton_remote_copy_signal_slots:
            signal_dst = device_fn.triton_remote_copy_signal_dst
            assert signal_dst is not None
            process_group_name = CompileEnvironment.current().process_group_name
            if process_group_name is None:
                raise exc.BackendUnsupported(
                    "triton", "remote copies require an active process group"
                )
            out.extend(
                [
                    f"_remote_copy_signal_dst={signal_dst}",
                    f"_remote_copy_signal_slots_per_program={device_fn.triton_remote_copy_signal_slots}",
                    f"_remote_copy_process_group_name={process_group_name!r}",
                ]
            )
        if device_fn.triton_remote_barrier_signal_slots:
            process_group_name = CompileEnvironment.current().process_group_name
            if process_group_name is None:
                raise exc.BackendUnsupported(
                    "triton", "remote barriers require an active process group"
                )
            out.extend(
                [
                    f"_remote_barrier_signal_slots_per_program={device_fn.triton_remote_barrier_signal_slots}",
                    f"_remote_barrier_process_group_name={process_group_name!r}",
                ]
            )
        if device_fn.triton_remote_copy_scratch_specs:
            specs = ", ".join(
                f"({tensor}, {numel})"
                for tensor, numel in device_fn.triton_remote_copy_scratch_specs
            )
            out.append(f"_remote_copy_scratch_specs=({specs},)")
        if device_fn.triton_persistent_state_specs:
            specs = ", ".join(
                f"({tensor}, {numel}, {dtype}, {symmetric})"
                for tensor, numel, dtype, symmetric in (
                    device_fn.triton_persistent_state_specs
                )
            )
            out.append(f"_persistent_state_specs=({specs},)")
            if device_fn.timeline is not None:
                timeline = (device_fn.timeline.slot, device_fn.timeline.meta)
                out.append(f"_timeline={timeline!r}")
            if any(spec[3] for spec in device_fn.triton_persistent_state_specs):
                process_group_name = CompileEnvironment.current().process_group_name
                if process_group_name is None:
                    raise exc.BackendUnsupported(
                        "triton", "symmetric launch state requires a process group"
                    )
                out.append(
                    f"_persistent_state_process_group_name={process_group_name!r}"
                )
                # Ranks compare the digest when they first allocate the state;
                # it covers the transports this config picked (tagged or Lamport).
                graph = tagged_codegen_graph(device_fn)
                assert graph is not None
                peer = device_fn.peer_state
                lamport = tuple(
                    (allocation_id, box.lanes, box.lane_bits)
                    for allocation_id, box in sorted(
                        peer.mailboxes.items() if peer is not None else ()
                    )
                    if box.lane_bits is not None
                )
                digest = graph.rank_digest(lamport, device_fn.peer_counter_facts)
                out.append(f"_persistent_state_rank_digest={digest!r}")
                # And that their tagged pushes cover each tensor once (T7).
                if peer is not None and peer.mirrors:
                    shares = tuple(peer.mirrors[i].share for i in sorted(peer.mirrors))
                    out.append(f"_persistent_state_rank_shares={shares!r}")
                # Bounded waits: the launcher stores the wait record's address.
                if peer is not None and peer.wait_record:
                    out.append(f"_wait_record=({peer.slot}, {peer.wait_record})")
        env = CompileEnvironment.current()
        if env.pdl_entry or env.pdl_exit:
            out.append("launch_pdl=True")
        if device_fn.triton_minimum_resident_programs is not None:
            out.append(
                "_minimum_resident_programs="
                f"{device_fn.triton_minimum_resident_programs}"
            )
        elif has_barrier and not kernel_holds_tensor_memory():
            # A cooperative grid's launch patches only tensor memory; without
            # any it skips the patched launch's compile lookup and lock.
            out.append("_tensor_memory=False")
        if transports := dsmem_transports(device_fn):
            out.append(f"_cluster_size={cluster_size(transports)}")
        # Triton normally links libdevice with flush-to-zero. That makes
        # fmod(x, tiny) NaN, rsqrt(tiny) infinite and exp2(-127) zero for
        # fp32 (including widened bf16). Match CUDA eager without rescaling
        # each operation. Helpers, raw snippets and fusion placeholders
        # can call libdevice outside the body that DCE saw.
        if (
            self.uses_triton_compiler
            and CompileEnvironment.current().settings.fast_math
            and device_fn.helper_manager.helper_functions
        ):
            # The launch options apply to the whole module. Lower the
            # combines before deciding if it calls fast exp or division.
            device_fn.combine_helpers()
        if (
            self.uses_triton_compiler
            and not device_fn.reads_fast_libdevice
            and (
                device_fn.reads_libdevice
                or device_fn._raw_inline_names
                or device_fn.inline_triton_sources
                or device_fn.placeholder_args
                or device_fn.sourceless_prologue_params
                or device_fn.triton_outlined_helpers
                or device_fn.helper_manager.helper_functions
            )
            and "enable_reflect_ftz" in (_compat.supported_launch_options() or ())
            and "_triton_config_enable_reflect_ftz" not in config
        ):
            out.append("enable_reflect_ftz=False")
        out.extend(self.launcher_keyword_args(config, has_barrier=has_barrier))
        return out

    def pdl_capability(self, env: CompileEnvironment) -> tuple[int, int] | None:
        return env.ptx_capability

    def pdl_instruction(self, operation: str) -> str:
        return {
            "wait": "tl.extra.cuda.gdc_wait()",
            "launch_dependents": "tl.extra.cuda.gdc_launch_dependents()",
        }[operation]

    @staticmethod
    def reserved_launch_param_names() -> frozenset[str]:
        return frozenset(
            {"grid", "warmup", "num_warps", "num_stages", "enable_reflect_ftz"}
        )


class GluonBackend(TritonBackend):
    """Triton's lowering, compiled as one native Gluon kernel: the body traces
    with Gluon semantics (``gluon_ops.tl_namespace`` as ``tl``), layouts assigned by
    ``gluon_layout`` as Triton's compiler would; a ring (``num_stages`` >= 2
    on a persistent program per SM) adds producer and MMA partitions
    (``gluon_ring``)."""

    # Inline snippets can bind the usual helper module. The Gluon
    # language namespace provides the NaN reductions and device
    # checks alongside the integer fills.
    _device_helpers = "tl"

    def _integer_full(self, shape_dims: list[str]) -> str:
        # Only blocks need their users' layouts. Keep the JIT call for a
        # scalar so it has its own SSA value even when the dtype matches.
        # Otherwise Triton's _find_carries can miss a loop update, including
        # in kernels where name_loop_starts_apart cannot run.
        # Resolve the helper through Gluon's existing language namespace
        # even if inline code binds the usual Triton helper module.
        return "tl.integer_full" if shape_dims else "tl.scalar_integer_full"

    @property
    def name(self) -> str:
        return "gluon"

    @property
    def compiler_pipelines_ranges(self) -> bool:
        # Gluon pipelines its loops in Helion (``pipeline_loops``).
        return False

    @property
    def dependency_free_launcher_info(self) -> LauncherInfo:
        # Triton's dependency-free module drops the imports of Helion, and
        # a Gluon source traces through one of them (``gluon_ops``, as its
        # ``tl`` and its kernel decorator): the module would not load.
        # Refused as by a backend without such an export.
        return super(TritonBackend, self).dependency_free_launcher_info

    @property
    def places_pdl_markers(self) -> bool:
        # The ring slices the body into partitions, each keeping the grid wait
        # where its statements need it (and the code prefetch in an idle one).
        return True

    # Keys no Gluon compile pass reads (no loop flatten or accumulator
    # multi-buffering; the ring sets its .maxnreg): a config carrying one is
    # rejected. (``host_tensor_descriptors`` is Triton's alone: Gluon's descriptors
    # are always the host's.) Loop unroll happens as Gluon traces the loop
    # (``gluon_layout._unrolled``), pipelining in ``gluon_ring``.
    _IGNORED_KEYS = frozenset(["maxnreg", "range_flattens", "range_multi_buffers"])

    def supports_config_key(self, key: str) -> bool:
        # Keys only the Gluon backend implements: the ring lowering
        # (``gluon_ring``), and dsmem with or without a ring.
        if key in (
            "cross_loop_tmem_prefetch",
            "cross_loop_dsmem",
            "worker_registers",
            "cross_loop_claim_groups",
        ):
            return True
        return key not in self._IGNORED_KEYS and super().supports_config_key(key)

    def tmem_prefetch_candidates(self, device_ir: DeviceIR) -> list[list[int]]:
        from .gluon_ring import tmem_prefetch_candidates

        return tmem_prefetch_candidates(device_ir)

    def supports_block_ptr_indexing(self) -> bool:
        return False

    @property
    def lowers_philox_words(self) -> bool:
        # Gluon traces ``tl.randint4x`` with its own semantics and layouts,
        # untested there: keep the portable words.
        return False

    @property
    def tiles_exceed_extents(self) -> bool:
        # The ring's MMAs and TMA boxes take hardware-sized tiles.
        return True

    @property
    def tma_row_gathers(self) -> bool:
        # Blackwell's ``tma.async_gather`` (``gluon_ops._descriptor_gather``).
        return True

    def validate_environment(self) -> None:
        if not _compat.supports_gluon():
            raise exc.BackendUnsupported(
                self.name,
                f"this device or Triton: it needs {_compat.GLUON_REQUIREMENT}",
            )

    def descriptor_call(self, method: str, desc: str, args: str) -> str:
        return f"tl.{method}_tensor_descriptor({desc}, {args})"

    def host_tensor_descriptors(self, config: Config) -> bool:
        # Gluon's descriptors carry a shared layout: always host ones.
        return True

    def range_warp_specializes(self, config: Config) -> list[bool | None]:
        # The ring's own partitions take the requests (``gluon_ring``).
        return []

    def retry_policy(self) -> RetryPolicy:
        from .gluon_ring import REGENERATION

        return REGENERATION

    def finalize_kernel_def(
        self,
        fn_def: ast.FunctionDef,
        prefix: list[ast.stmt],
        ctx: DeviceBodyContext,
    ) -> list[ast.stmt]:
        from ..cross_loop_dsmem import cluster_entry
        from ..cross_loop_dsmem import cluster_exit
        from ..cross_loop_dsmem import dsmem_transports
        from .gluon_ring import finalize_ring

        trailing = super().finalize_kernel_def(fn_def, prefix, ctx)
        statements = finalize_ring(fn_def, ctx)
        transports = dsmem_transports(ctx.device_function)
        if transports and ctx.device_function.ring is None:
            # The barrier orders thread 0's init before every thread's waits
            # (a ring's ``warp_specialize`` start does).
            fn_def.body[:0] = [
                cluster_entry(transports),
                statement_from_string("tl.debug_barrier()"),
            ]
            fn_def.body.append(cluster_exit(transports))
        return [*statements, *trailing]

    def pipeline_loops(
        self, body: list[ast.stmt], device_function: DeviceFunction
    ) -> list[ast.stmt]:
        from .gluon_pipeline import software_pipeline

        body = name_loop_starts_apart(body, lambda: surroundings(device_function))
        return software_pipeline(body, device_function)

    def codegen_node(self, interp: GraphInterpreter, node: torch.fx.Node) -> object:
        from .gluon_ops import codegen_node

        return codegen_node(interp, node)

    @property
    def function_decorator(self) -> str:
        return "_helion_gluon.native_kernel"

    @property
    def helper_decorator(self) -> str:
        return "gluon.jit"

    @property
    def library_imports(self) -> dict[str, str]:
        return {
            **super().library_imports,
            "tl": "from helion._compiler.triton.gluon_ops import tl_namespace as tl",
            "gluon": "from triton.experimental import gluon",
            "gl": "from triton.experimental.gluon import language as gl",
            "_helion_gluon": "from helion._compiler.triton import gluon_ops as _helion_gluon",
            "_helion_ring": "from helion._compiler.triton import gluon_ring as _helion_ring",
            # Host descriptors carry Gluon's shared layout.
            "_helion_tensor_descriptor": "from helion._compiler.triton.gluon_ring import ring_descriptor as _helion_tensor_descriptor",
        }

    @property
    def state(self) -> BackendState:
        return BackendState.EXPERIMENTAL

    @property
    def codegen_name(self) -> str:
        return "triton"


_PACKED_FP4 = torch.float4_e2m1fn_x2
#: Helion's wrappers of Inductor's argreduce helpers
#: (``helion/runtime/triton/helpers.py``), and the functions of that module
#: that they call.
_ARGREDUCE_WRAPPERS = (
    "max_with_index",
    "min_with_index",
    "maximum_with_index",
    "minimum_with_index",
)
_ARGREDUCE_WRAPPER_CALLEES = ("_float32_of", "_keyed", "_interpreted_update")


def _copied_argreduce_helpers(fn: DeviceFunction) -> dict[str, str]:
    """The names of copies of Helion's argreduce wrappers in the kernel's
    module, by the wrapper's name, for a kernel in which
    ``helion_triton_helpers`` can be another binding
    (``TritonBackend._argreduce_helper``).

    They are module-level ``triton.jit`` functions under names that the
    kernel's host and device functions and its inline Triton code cannot
    take (``reserve_module_helper_name``: markers where the kernel has raw
    ``hl.inline_triton`` code), as the fast_math exp's wrapper is
    (``_fast_expf_function``): each wrapper's source, and of the functions
    it calls, with those renamed to their copies, Inductor's helpers to
    imports of them under reserved names, the test for a tensor of the
    interpreter to the one that the exp's wrapper makes
    (``interpreter_hasattr``), and without the annotations but
    ``tl.constexpr``: they read no builtin that the kernel's host function
    can replace in its module.  They import nothing from Helion, so a
    Helion-free export keeps them as they are.  The cross-loop dry pass
    classifies the persistent argreduce's copies as it classifies the
    wrappers (``compiler_pure_helper``).
    """
    from .inline_triton_ops import inline_module_names
    from .reduce_ops import interpreter_hasattr

    names = inline_module_names(fn)

    def reserve(name: str) -> str:
        preferred = f"_helion_argreduce_{name.lstrip('_')}"
        return fn.reserve_module_helper_name(
            preferred,
            f"{preferred}_",
            _copied_argreduce_helpers,
            source_names=names,
            pure=name in ("max_with_index", "min_with_index"),
        )

    copies = {
        name: reserve(name)
        for name in (*_ARGREDUCE_WRAPPERS, *_ARGREDUCE_WRAPPER_CALLEES)
    }
    inductor = {name: reserve(f"inductor_{name}") for name in _ARGREDUCE_WRAPPERS}
    check = interpreter_hasattr(fn)

    class Copy(ast.NodeTransformer):
        def visit_FunctionDef(self, node: ast.FunctionDef) -> ast.FunctionDef:
            self.generic_visit(node)
            node.name = copies[node.name]
            first = node.body[0]
            if isinstance(first, ast.Expr) and isinstance(first.value, ast.Constant):
                node.body = node.body[1:]
            # The annotations that Triton reads alone (``tl.constexpr``): the
            # others name builtins (``tuple``) that a kernel can take.
            node.returns = None
            for arg in node.args.args:
                if (
                    arg.annotation is None
                    or ast.unparse(arg.annotation) != "tl.constexpr"
                ):
                    arg.annotation = None
            return node

        def visit_Name(self, node: ast.Name) -> ast.Name:
            if node.id in copies:
                node.id = copies[node.id]
            return node

        def visit_Attribute(self, node: ast.Attribute) -> ast.AST:
            self.generic_visit(node)
            if isinstance(node.value, ast.Name) and node.value.id == "triton_helpers":
                return ast.copy_location(
                    ast.Name(inductor[node.attr], ast.Load()), node
                )
            return node

        def visit_Call(self, node: ast.Call) -> ast.AST:
            self.generic_visit(node)
            if isinstance(node.func, ast.Name) and node.func.id == "_interpreted":
                (value,) = (ast.unparse(arg) for arg in node.args)
                return ast.copy_location(
                    expr_from_string(
                        f"tl.constexpr({check}({value}, 'handle') "
                        f"and {check}({value}.handle, 'data'))"
                    ),
                    node,
                )
            return node

    # CPU code generation also works on builds without Triton installed.
    path = Path(__file__).parents[2] / "runtime" / "triton" / "helpers.py"
    functions = [
        Copy().visit(node)
        for node in ast.parse(path.read_text(encoding="utf-8")).body
        if isinstance(node, ast.FunctionDef) and node.name in copies
    ]
    assert len(functions) == len(copies), sorted(copies)
    fn.codegen.ensure_module_statements(
        "\n".join(
            [
                *(
                    "from torch._inductor.runtime.triton_helpers import "
                    f"{name} as {alias}"
                    for name, alias in inductor.items()
                ),
                *map(ast.unparse, functions),
            ]
        ),
        generated_helpers=True,
    )
    return copies


_HALVES = frozenset({torch.float16, torch.bfloat16})
# The fp8 dtypes that Triton holds as floats.
_FP8 = frozenset({torch.float8_e4m3fn, torch.float8_e5m2})
# Per float test of ``libdevice``, the float dtypes that it has no form for
# and that are tested in fp32, which holds each of their values exactly.
# Eager has no ``signbit`` for an fp8 dtype.
_TESTED_IN_FP32 = {
    "isnan": _HALVES | _FP8,
    "isinf": _HALVES | _FP8,
    "signbit": _HALVES,
}


def lowers_to_ptx() -> bool:
    """Whether the kernel that is compiled becomes PTX: not for ROCm, XPU and TileIR."""
    from ..compile_environment import CompileEnvironment

    return (
        CompileEnvironment.has_current()
        and CompileEnvironment.current().ptx_capability is not None
    )


# The float dtypes that Triton converts an fp8 value to and from.
_FP8_PARTNERS = frozenset({torch.float16, torch.bfloat16, torch.float32})
# The floats whose conversion to uint8 goes through int64, as eager's does.
_FLOATS_OF_STANDARD_WIDTH = _FP8_PARTNERS | {torch.float64}
# The tie of float8_e5m2's largest finite value, 57344, and 2**16: eager
# rounds a value from here on to an infinity.
_E5M2_FIRST_INFINITE = 61440.0
# The byte of float8_e5m2's infinity; 0x80 is the sign.
_E5M2_INFINITY = 0x7C


def _is_bool_or_integer(dtype: torch.dtype) -> bool:
    return not (dtype.is_floating_point or dtype.is_complex)


def _reduction_position_dtype(index_dtype: torch.dtype) -> torch.dtype:
    """The dtype of the positions along a reduced dim: int32 under an 8- or
    16-bit index dtype, as a tile's coordinates are
    (``TileStrategy._root_coordinate_dtype``).  In the index dtype a block's
    lanes past its range wrap (lanes 128 to 255 of a block of 256 address the
    128 elements before it under int8), and so does arithmetic on positions
    that fit it (``2 * position`` of a strided slice)."""
    if torch.iinfo(index_dtype).bits < 32:
        return torch.int32
    return index_dtype


def _reduction_loop_counter_dtype(stop: int, step: int) -> torch.dtype:
    """The dtype of the counter of a rolled reduction's loop from 0 to the
    integer ``stop`` in steps of the int32 ``step``: int32 where it holds
    the value that the counter takes after the last chunk, the stop rounded
    up to a multiple of the step, int64 otherwise.  Triton types a literal
    int64 from 2**32 and uint64 from 2**63 (``to_tensor_type``), and
    ``TritonBackend.reduction_loop_stop_expr`` casts a smaller stop to
    int64 where int32 does not hold that value."""
    if stop >= 2**63:
        return torch.uint64
    if -(-stop // step) * step < 2**31:
        return torch.int32
    return torch.int64


def _triton_integer_promotion(a: torch.dtype, b: torch.dtype) -> torch.dtype:
    """Triton's promotion of two integer dtypes (``integer_promote_impl``):
    the wider of one signedness, the unsigned one at a width at least the
    signed one's."""
    a_bits, b_bits = torch.iinfo(a).bits, torch.iinfo(b).bits
    if a.is_signed == b.is_signed:
        return a if a_bits > b_bits else b
    if not a.is_signed:
        return a if a_bits >= b_bits else b
    return b if b_bits >= a_bits else a


def _is_infinity_of(value: bool | float, dtype: torch.dtype) -> bool:
    """Whether ``value`` is an infinity and the fp8 ``dtype`` has one:
    float8_e5m2 does, float8_e4m3fn has none."""
    return dtype == torch.float8_e5m2 and isinstance(value, float) and math.isinf(value)


def _e5m2_byte(f: ast.AST, converted: ast.AST) -> ast.AST:
    """The byte of the ``float8_e5m2`` value of the fp32 ``f``, whose
    conversion by Triton is ``converted``.

    Triton's fp32 -> fp8e5 gives the largest finite value, 57344, for every
    value past it, an infinity included.  Eager rounds: from the tie of
    57344 and 2**16 on the result is the infinity of the value's sign."""
    return expr_from_string(
        f"tl.where(tl.abs({{f}}) >= {_E5M2_FIRST_INFINITE!r}, "
        f"tl.where({{f}} < 0, {_E5M2_INFINITY | 0x80}, {_E5M2_INFINITY}), "
        "tl.cast({converted}, tl.uint8, bitcast=True))",
        f=f,
        converted=converted,
    )


def _e5m2_of_byte(bits: ast.AST) -> ast.AST:
    return expr_from_string(
        "tl.cast(tl.cast({bits}, tl.uint8), tl.float8e5, bitcast=True)", bits=bits
    )


def _e5m2_ties_round_away() -> bool:
    """Whether Triton's conversion of an fp32 value to ``fp8e5`` for the
    kernel's target rounds a tie of two values of the dtype away from zero.

    From compute capability 8.9 on Triton converts with an instruction that
    rounds to the nearest even value.  Below 8.9 it converts in software,
    and before Triton 3.9 that software truncates the value to fp16, clears
    the last bit and adds half of the dtype's last place: 1.125, halfway
    between 1.0 and 1.25, becomes 1.25 where eager has 1.0, and a NaN
    becomes -0.0.  Triton 3.9 rounds to even there too.  Where the kernel's
    PTX capability is not known (no CUDA target, ROCm, TileIR, whose
    compiler is not Triton's) the conversion stays the backend's cast."""
    from ..compile_environment import CompileEnvironment

    if not CompileEnvironment.has_current():
        return False
    capability = CompileEnvironment.current().ptx_capability
    return (
        capability is not None
        and capability < (8, 9)
        and _compat.get_triton_version().release < (3, 9)
    )


def _e5m2_converted(f: ast.AST, lift: Callable[[ast.AST], ast.AST]) -> ast.AST:
    """The ``float8_e5m2`` value of the fp32 ``f``, ties rounded to the even
    value as eager rounds them; ``lift`` names a part of the expression (or
    returns it as it is).

    Triton's cast, where it rounds so (``_e5m2_ties_round_away``).
    Otherwise the value is made as Triton 3.9 makes it: ``f`` truncated to
    fp16 with its last bit set when the fp16 value is not ``f`` (fp16 has
    more than two bits beyond the dtype's, so the bit keeps which side of a
    tie ``f`` is on), then the fp16 bits rounded to the dtype's byte, the
    high byte of an fp16 value, to the even one; a NaN is the dtype's NaN of
    its sign, as eager's.  No carry reaches the sign: a value from 61440 on
    is the infinity that ``_e5m2_byte`` selects, and the largest finite
    fp16 value rounds to the dtype's infinity."""
    if not _e5m2_ties_round_away():
        return expr_from_string("tl.cast({f}, tl.float8e5)", f=f)
    half = lift(
        expr_from_string("tl.cast({f}, tl.float16, fp_downcast_rounding='rtz')", f=f)
    )
    odd = lift(
        expr_from_string(
            "tl.cast(tl.cast({half}, tl.uint16, bitcast=True), tl.int32)"
            " | tl.cast(tl.cast({half}, tl.float32) != {f}, tl.int32)",
            half=half,
            f=f,
        )
    )
    byte = lift(
        expr_from_string("(({odd} + 127 + (({odd} >> 8) & 1)) >> 8) & 255", odd=odd)
    )
    nan = lift(
        expr_from_string(
            "((tl.cast({f}, tl.int32, bitcast=True) >> 24) & 128) | 127", f=f
        )
    )
    return expr_from_string(
        "tl.cast(tl.cast(tl.where({f} == {f}, {byte}, {nan}), tl.uint8), "
        "tl.float8e5, bitcast=True)",
        f=f,
        byte=byte,
        nan=nan,
    )


def float8_e5m2_of_number(
    value: ast.AST, lift: Callable[[ast.AST], ast.AST]
) -> ast.AST:
    """The ``float8_e5m2`` value of the float number ``value``, a name or a
    constant, for a store or a fill: its conversion as a tensor's elements
    are converted, ties to the even value (``_e5m2_converted``, whose parts
    ``lift`` names) and the infinity of its sign from 61440 on
    (``_e5m2_byte``).  The number is converted to fp32 for the conversion
    made in the kernel, which reads fp32 bits: Triton holds a float outside
    fp32's normal range as an fp64 value, a written 1e100 or a tunable's
    value of 1e100 or 1e-40 (1e100 is stored as an infinity, as fp32 holds
    it); a float argument is fp32 already, and its cast is no operation."""
    single = value
    if _e5m2_ties_round_away():
        single = lift(expr_from_string("tl.cast({f}, tl.float32)", f=value))
    converted = _e5m2_converted(single, lift)
    return _e5m2_of_byte(_e5m2_byte(value, converted))


def _rounded_integer(value: ast.AST, dtype: torch.dtype) -> ast.AST:
    """Keep the explicit precision of a cast, or eager's fp32 step for bf16."""
    via = "tl.float64" if dtype is torch.float64 else "tl.float32"
    return expr_from_string(f"tl.cast({{x}}, {via}) + 0.0", x=value)


def integer_float_operand(
    value: ast.AST,
    traced: object,
    dtype: torch.dtype,
    node: torch.fx.Node | None = None,
) -> ast.AST:
    """Keep the first rounding before a fill, store, atomic or promotion.

    The enclosing operation converts the result to its final dtype.
    A scalar fill can also be rendered outside a kernel, with no graph
    or config to consult.
    """
    if isinstance(traced, torch.Tensor):
        if traced.dtype not in WIDE_INTEGERS:
            return value
        source = traced.dtype
    elif isinstance(traced, torch.SymInt) or (
        type(traced) is int and abs(traced) > 2**24 and -(2**63) <= traced < 2**64
    ):
        source = torch.int64
    else:
        return value

    from ..compile_environment import CompileEnvironment
    from ..device_function import DeviceFunction
    from ..inductor_lowering import integer_rounds_before_bf16

    if not CompileEnvironment.has_current():
        return value
    env = CompileEnvironment.current()
    if not env.backend.uses_triton_compiler or not integer_rounds_before_bf16(
        source, dtype, node
    ):
        return value
    if isinstance(traced, torch.SymInt):
        # A block size known to fit exactly in fp32 needs no cast.
        number = env.config_value(traced, DeviceFunction.current().config)
        if number is not None and abs(number) <= 2**24:
            return value
    return _rounded_integer(value, dtype)


class TritonHandlerOpOverrides(HandlerOpOverrides):
    @staticmethod
    def _bf16_helper_extremum(
        handler: GenerateASTFromInductor, a: object, b: object, *, maximum: bool
    ) -> str | None:
        from torch._inductor.virtualized import V

        from ..compile_environment import CompileEnvironment
        from ..helper_function import HelperCodegen
        from .reduce_ops import EXTREMUM_IS_MAXIMUM
        from .reduce_ops import interpreter_hasattr

        node = V.current_node
        env = CompileEnvironment.current()
        if (
            not isinstance(handler.cg, HelperCodegen)
            or env.backend_name != "triton"
            # The kernel's setting, as for the slot casts that go with this
            # helper (``match_bfloat16_combine_slots``).
            or env.settings.fast_math
            or node is None
            or EXTREMUM_IS_MAXIMUM.get(node.target) is not maximum
            or len(node.args) != 2
            or not all(
                isinstance(arg, torch.fx.Node)
                and isinstance(arg.meta.get("val"), torch.Tensor)
                and arg.meta["val"].dtype is torch.bfloat16
                for arg in node.args
            )
        ):
            return None
        operation = (
            handler.parent_handler.maximum
            if maximum
            else handler.parent_handler.minimum
        )
        check = interpreter_hasattr(handler.cg.device_function)
        fresh = handler.cg.device_function.new_var
        left, right = fresh("left_fp32"), fresh("right_fp32")
        left_word, right_word = fresh("left_word"), fresh("right_word")
        winner, winner_word = fresh("winner_fp32"), fresh("winner_word")
        left_magnitude, right_magnitude = (
            fresh("left_magnitude"),
            fresh("right_magnitude"),
        )
        pick = fresh("pick_left")
        result = fresh("extremum")

        # Triton 3.7 and 3.9 interpreter handles carry array data. Widen
        # their bf16 words into the high 16 bits of fp32, including subnormals.
        widen = (
            "({value}.to(tl.uint16, bitcast=True).to(tl.uint32) << 16)"
            ".to(tl.float32, bitcast=True) if {value}.dtype == tl.bfloat16 else {value}"
        )
        operands = [handler._to_ast(value) for value in (a, b)]
        left_wide, right_wide = [
            expr_from_string(widen, value=operand) for operand in operands
        ]
        # On a host flushing denormals, compare distinct subnormals/zeros by
        # their IEEE order. Negative words reverse, positive words flip sign.

        def ordered(word: str) -> str:
            return f"tl.where(({word} >> 31) != 0, {word} ^ 0xffffffff, {word} ^ 0x80000000)"

        op = ">" if maximum else "<"
        handler.cg.add_statement(
            statement_from_string(
                "if tl.constexpr({check}({a}, 'handle') and {check}({b}, 'handle')"
                " and {check}({a}.handle, 'data')"
                " and ({a}.dtype == tl.bfloat16 or {a}.dtype == tl.float32)"
                " and ({b}.dtype == tl.bfloat16 or {b}.dtype == tl.float32)"
                " and ({a}.dtype == tl.bfloat16 or {b}.dtype == tl.bfloat16)):\n"
                f"    {left} = {{left_wide}}\n"
                f"    {right} = {{right_wide}}\n"
                f"    {winner} = {{numeric}}\n"
                f"    {left_word} = {left}.to(tl.uint32, bitcast=True)\n"
                f"    {right_word} = {right}.to(tl.uint32, bitcast=True)\n"
                f"    {winner_word} = {winner}.to(tl.uint32, bitcast=True)\n"
                # Preserve the installed operation's tie and NaN choice. If
                # it canonicalizes a NaN, select an original NaN operand.
                f"    {pick} = ({winner_word} == {left_word}) | "
                f"(({left} != {left}) & ({winner_word} != {right_word}))\n"
                f"    {left_magnitude} = {left_word} & 0x7fffffff\n"
                f"    {right_magnitude} = {right_word} & 0x7fffffff\n"
                f"    {pick} = tl.where((({left_magnitude} | {right_magnitude}) != 0)"
                f" & (({left_magnitude} < 0x00800000) | ({right_magnitude} < 0x00800000))"
                f" & ({left_magnitude} <= 0x7f800000) & ({right_magnitude} <= 0x7f800000),"
                f" {ordered(left_word)} {op} {ordered(right_word)}, {pick})\n"
                "    if {a}.dtype == tl.bfloat16 and {b}.dtype == tl.bfloat16:\n"
                f"        {result} = tl.where({pick}, {{a}}, {{b}})\n"
                "    else:\n"
                f"        {result} = tl.where({pick}, {left_word}, {right_word}).to(tl.float32, bitcast=True)\n"
                "else:\n"
                f"    {result} = {{native}}",
                a=operands[0],
                b=operands[1],
                check=ast.Name(id=check, ctx=ast.Load()),
                left_wide=left_wide,
                right_wide=right_wide,
                numeric=handler._parse_op(operation(left, right)),
                native=handler._parse_op(operation(a, b)),
            )
        )
        return result

    def maximum(
        self, handler: GenerateASTFromInductor, a: object, b: object
    ) -> str | None:
        return self._bf16_helper_extremum(handler, a, b, maximum=True)

    def minimum(
        self, handler: GenerateASTFromInductor, a: object, b: object
    ) -> str | None:
        return self._bf16_helper_extremum(handler, a, b, maximum=False)

    def neg(self, handler: GenerateASTFromInductor, x: object) -> str | None:
        # Before Triton 3.8 unary minus was 0 - x. That loses the sign
        # change at +0.0. Multiplication by -1 is exact, including at zero.
        if _compat.get_triton_version().release < (3, 8):
            dtype = handler._expected_tensor_dtype()
            if dtype is not None and dtype.is_floating_point:
                return handler._lift(
                    expr_from_string("({x} * -1.0)", x=handler._to_ast(x))
                )
        return None

    def to_dtype(
        self,
        handler: GenerateASTFromInductor,
        x: object,
        dtype: torch.dtype,
        src_dtype: torch.dtype | None,
    ) -> str | None:
        # A conversion to or from an fp8 dtype that Triton holds as a float.
        # Triton converts such a value to and from fp16, bf16 and fp32.  It
        # refuses a conversion between an fp8 dtype and a bool or an integer
        # (``cannot cast``), and one to or from fp64 or the other fp8 dtype
        # fails in its compiler (``PassManager::run failed``): these go
        # through fp32, which holds each fp8 value.  Two of the conversions
        # that Triton has are not eager's, and are corrected.
        #
        # A float16, bfloat16, float32 or float64 value converted to uint8
        # goes through int64, as eager's does; the conversions of these
        # floats to the other integer dtypes stay Triton's casts.
        #
        # ``src_dtype`` is None where a lowering converts a value without
        # naming its dtype: that conversion stays the single cast it was.
        if src_dtype is None or src_dtype == dtype:
            return None
        if src_dtype in WIDE_INTEGERS and dtype in (
            torch.float32,
            torch.float64,
            torch.bfloat16,
        ):
            from ..compile_environment import CompileEnvironment
            from ..inductor_lowering import integer_rounds_before_bf16

            if (
                CompileEnvironment.current().backend.uses_triton_compiler
                and integer_rounds_before_bf16(src_dtype, dtype)
            ):
                rounded = _rounded_integer(handler._to_ast(x), dtype)
                if dtype is torch.bfloat16:
                    rounded = handler._create_cast_expr(rounded, dtype)
                return handler._lift(rounded)
        if dtype in _FP8:
            return self._to_fp8(handler, x, dtype, src_dtype)
        if src_dtype in _FP8:
            return self._from_fp8(handler, x, dtype, src_dtype)
        if dtype == torch.uint8 and src_dtype in _FLOATS_OF_STANDARD_WIDTH:
            return self._float_to_uint8(handler, x)
        if {dtype, src_dtype} == _HALVES and lowers_to_ptx():
            # In ``x[i].to(torch.float16).to(torch.int32)`` of a bfloat16 tensor, ptxas
            # merges ``cvt.rn.f16.bf16`` and the ``cvt.rzi.s32.f16`` behind it into one
            # instruction, which reads the bits of the bf16 value as an fp16 one: 7 gives
            # 2.  It does not merge the conversions through fp32.
            widened = handler._lift(handler._create_cast_expr(x, torch.float32))
            return handler._lift(handler._create_cast_expr(widened, dtype))
        return None

    def _from_fp8(
        self,
        handler: GenerateASTFromInductor,
        x: object,
        dtype: torch.dtype,
        src_dtype: torch.dtype,
    ) -> str | None:
        if dtype == torch.bfloat16:
            # Triton's fp8e5 -> bf16 turns the infinities and the NaNs of
            # float8_e5m2 into finite values.
            if src_dtype != torch.float8_e5m2:
                return None
        elif dtype != torch.float64 and not _is_bool_or_integer(dtype):
            return None
        # fp32 holds the fp8 value, and Triton converts fp32 to each of
        # these dtypes.
        widened = handler._lift(handler._create_cast_expr(x, torch.float32))
        if dtype == torch.uint8:
            return self._float_to_uint8(handler, widened)
        return handler._lift(handler._create_cast_expr(widened, dtype))

    @staticmethod
    def _float_to_uint8(handler: GenerateASTFromInductor, x: object) -> str:
        """The uint8 of the float ``x``.  Eager converts a float to uint8
        through int64 and keeps the low byte
        (``static_cast_with_inter_type<uint8_t, ...>`` of its
        ``TypeCast.h``): -1.0 is 255 and 65536.0 is 0.  Triton's cast of a
        float to uint8 is 0 for -1.0 or less and 255 for 65536.0 or more.
        ``x`` is converted to int64 as it is: a float64 value is not rounded
        to fp32 on the way, which does not hold each integer that it has."""
        whole = handler._lift(handler._create_cast_expr(x, torch.int64))
        return handler._lift(handler._create_cast_expr(whole, torch.uint8))

    def _to_fp8(
        self,
        handler: GenerateASTFromInductor,
        x: object,
        dtype: torch.dtype,
        src_dtype: torch.dtype,
    ) -> str | None:
        if src_dtype == torch.float64:
            widened = self._fp64_rounded_to_odd(handler, x)
        elif src_dtype in _FP8_PARTNERS:
            if dtype != torch.float8_e5m2:
                return None
            widened = handler._lift(handler._create_cast_expr(x, torch.float32))
        elif src_dtype in _FP8 or _is_bool_or_integer(src_dtype):
            # An integer below 2**24 is an fp32 value; from 2**24 on the
            # integer and its fp32 value are both past the largest finite
            # value of either fp8 dtype.
            widened = handler._lift(handler._create_cast_expr(x, torch.float32))
        else:
            return None
        if dtype != torch.float8_e5m2:
            return handler._lift(handler._create_cast_expr(widened, dtype))
        converted = handler._lift(
            _e5m2_converted(
                expr_from_string(widened),
                lambda part: expr_from_string(handler._lift(part)),
            )
        )
        bits = handler._lift(
            _e5m2_byte(expr_from_string(widened), expr_from_string(converted))
        )
        return handler._lift(_e5m2_of_byte(expr_from_string(bits)))

    def _fp64_rounded_to_odd(self, handler: GenerateASTFromInductor, x: object) -> str:
        """The fp32 value that an fp64 ``x`` is rounded to an fp8 dtype from.

        Eager rounds an fp64 value to the fp8 dtype once.  Rounded to the
        nearest fp32 value first, a value beside a tie of two fp8 values
        becomes the tie, and is then rounded to the even neighbour whichever
        side it was on.  It is rounded to odd instead, as eager rounds it
        (``round_to_odd_float`` of its ``TypeCast.h``): the fp32 value
        toward zero, with its last bit set when ``x`` is not that value.
        fp32 has more than two bits beyond either fp8 dtype's, so one
        rounding of that value to the fp8 dtype is the rounding of ``x``.
        From Triton 3.9 on, its conversion of an fp32 value is one
        rounding: a single instruction from compute capability 8.9 on, and
        below it, where only ``float8_e5m2`` exists, a truncation to fp16 of
        the value with a sticky bit set.  Earlier releases round twice below
        capability 9.0 (KNOWN_GAPS.md, fp8-conversions-before-triton-3-9)."""
        nearest = handler._lift(handler._create_cast_expr(x, torch.float32))
        back = handler._lift(handler._create_cast_expr(nearest, torch.float64))
        # The bits of a float count up with its magnitude under either sign.
        toward_zero = handler._lift(
            expr_from_string(
                "tl.cast({nearest}, tl.int32, bitcast=True)"
                " - tl.cast(tl.abs({back}) > tl.abs({x}), tl.int32)",
                nearest=expr_from_string(nearest),
                back=expr_from_string(back),
                x=handler._to_ast(x),
            )
        )
        return handler._lift(
            expr_from_string(
                "tl.cast({toward_zero} | tl.cast({back} != {x}, tl.int32), "
                "tl.float32, bitcast=True)",
                toward_zero=expr_from_string(toward_zero),
                back=expr_from_string(back),
                x=handler._to_ast(x),
            )
        )

    def pow(self, handler: GenerateASTFromInductor, a: object, b: object) -> str | None:
        # Inductor's ``TritonOverrides.pow`` picks the function and the casts
        # of its operands by the dtypes of their CSE variables, and its dtype
        # rule refuses the plain names this handler passes ("expected non-str
        # arg"): nothing that reached ``ops.pow`` lowered.  ``libdevice.pow``
        # takes fp32 and fp64.  The names carry no dtype here either, so both
        # operands are converted to the dtype the node computes its power in:
        # fp64 for an fp64 node and fp32 otherwise.  The lowering of a 16-bit
        # power asks with fp32 operands and rounds the result
        # (``FP32_FALLBACK_OPS_BINARY``).
        dtype = handler._expected_tensor_dtype()
        if dtype is None or not dtype.is_floating_point:
            return None
        compute = torch.float64 if dtype == torch.float64 else torch.float32
        return handler._lift(
            expr_from_string(
                "libdevice.pow({a}, {b})",
                a=handler._create_cast_expr(a, compute),
                b=handler._create_cast_expr(b, compute),
            )
        )

    def integer_shift(
        self,
        handler: GenerateASTFromInductor,
        name: str,
        x: object,
        y: object,
        dtype: torch.dtype | None,
        *,
        selected: bool,
    ) -> str | None:
        if selected and dtype in (torch.int64, torch.uint64):
            # PTX's shift takes a 32-bit count and gives zero from the width
            # on.  LLVM's NVPTX backend hands it the low word of a 64-bit
            # count, and the one of some Triton releases also drops the
            # select on that count around the shift, as if the instruction
            # had read all 64 bits: a count of 2**32 + 3 shifted by three.
            # The masked count is the count wherever the select takes the
            # shift, and the backend keeps a select around a shift by it.
            last_bit = handler._default("constant", (63, dtype), {})
            y = handler._default("bitwise_and", (y, last_bit), {})
            return handler._default(name, (x, y), {})
        return None

    def float_test(
        self,
        handler: GenerateASTFromInductor,
        name: str,
        x: object,
        dtype: torch.dtype | None,
    ) -> str | None:
        # Inductor tests a float with ``libdevice.isnan``, ``libdevice.isinf``
        # and ``libdevice.signbit``, which have a form for fp32 and for fp64
        # and no other.  Triton refused to compile ``isnan`` and ``isinf`` of
        # any other value, and ``signbit`` of one was ``x < 0``, which is
        # False for -0.0 and for a NaN with its sign set.
        #
        # ``dtype`` is known for the ``torch.isnan`` / ``torch.isinf`` /
        # ``torch.signbit`` node itself, whose value is an element of the
        # tensor it tests.  Another node's lowering tests a value of its own
        # (``torch.remainder``: one that it holds in fp32), and keeps the
        # test it had.
        #
        # A packed fp4 tensor is bound as its bytes, and the packed dtype
        # counts as a float.  Neither fp4 value of a byte is a NaN, and eager
        # returns False for every element.  A byte compared with itself is
        # that, and is what the CuTe backend emits.
        if name == "isnan" and dtype is _PACKED_FP4:
            return handler._lift(expr_from_string("({x} != {x})", x=handler._to_ast(x)))
        # A narrower float is tested in fp32, which holds each of its values:
        # a NaN stays a NaN there, an infinity an infinity, a sign a sign.
        if dtype is not None and dtype in _TESTED_IN_FP32[name]:
            if dtype in _HALVES:
                # The value may be held in fp32 and not yet rounded: the
                # quotient of two 16-bit tensors is, until what reads it
                # casts it (``truediv``).  65504 / 0.5 is an infinity of
                # float16 and the finite 131008 of fp32.
                x = handler._create_cast_expr(x, dtype)
                if name == "signbit":
                    # The bit itself: a GPU's conversion of a float16 NaN to
                    # fp32 gives the canonical NaN, whose sign is not set
                    # (1,023 patterns, on a B200), and eager reads the bit
                    # (eager's CUDA kernel did not before PyTorch 2.17).
                    return handler._lift(
                        expr_from_string("({x}.to(tl.int16, bitcast=True) < 0)", x=x)
                    )
            widened = handler._lift(handler._create_cast_expr(x, torch.float32))
            return handler._default(name, (widened,), {})
        return None

    def compare(
        self,
        handler: GenerateASTFromInductor,
        name: str,
        a: object,
        b: object,
        dtypes: frozenset[torch.dtype],
    ) -> str | None:
        # Triton compiles no compare of two fp8 values (``PassManager::run
        # failed``).  The two values of a compare node whose tensors are all
        # fp8 are compared in fp32, which holds each fp8 value.  A number
        # that the kernel compares such a tensor with arrives as the fp32
        # constant of the value that eager converts it to
        # (``compared_fp8_number`` of the Triton overrides), and the number
        # of a decomposition's compare as Inductor's constant of the dtype.
        #
        # ``dtypes`` is empty for a compare that another node's lowering
        # writes, and holds another dtype when a tensor of the node is not
        # fp8 (eager has no promotion for an fp8 dtype): Inductor's compare.
        if dtypes and dtypes <= _FP8:
            widened = [
                handler._lift(handler._create_cast_expr(value, torch.float32))
                for value in (a, b)
            ]
            return handler._default(name, tuple(widened), {})
        return None

    def div_rn(
        self, handler: GenerateASTFromInductor, a: object, b: object
    ) -> str | None:
        # Triton's ``/`` is ``div.full.f32``: a reciprocal and a multiply,
        # within 2 ulp.  ``tl.div_rn`` is ``div.rn.f32``; like ``/`` it
        # divides in fp32 (half-precision and integer operands are promoted
        # first) and the result stays fp32, for the consumer to cast.
        return handler._lift(
            expr_from_string(
                "tl.div_rn({a}, {b})",
                a=handler._create_cast_expr(a, torch.float32),
                b=handler._create_cast_expr(b, torch.float32),
            )
        )

    def mul_rn(
        self, handler: GenerateASTFromInductor, a: object, b: object
    ) -> str | None:
        # Triton can link libdevice with flush-to-zero. For a scaled addcmul
        # with x = 0, y = z = 1e-20 and value = 2, libdevice.mul_rn(y, z)
        # gives 0, where mul.rn.f32 keeps 1e-40 and the result is 2e-40.
        # A plain * can contract into an fma with the next step, as it did
        # in a floor division by a host scalar's reciprocal. Use mul.rn
        # for every explicitly rounded product on NVIDIA GPUs.
        from torch._inductor.virtualized import V

        from ..compile_environment import CompileEnvironment
        from ..inductor_lowering import division_dtype
        from ..inductor_lowering import rounds_its_quotient

        node = V.current_node
        if not isinstance(node, torch.fx.Node):
            return None
        if CompileEnvironment.current().device.type != "cuda" or _compat.is_hip():
            # No PTX: keep the floor division's plain product and Inductor's
            # handling of every other product.
            if rounds_its_quotient(node):
                return handler._default("mul", (a, b), {})
            return None
        wide = division_dtype(node) == torch.float64
        dtype, name, ptx, register = (
            (torch.float64, "float64", "f64", "d")
            if wide
            else (torch.float32, "float32", "f32", "f")
        )
        return handler._lift(
            expr_from_string(
                f"tl.inline_asm_elementwise('mul.rn.{ptx} $0, $1, $2;', "
                f"'={register},{register},{register}', [{{a}}, {{b}}], "
                f"dtype=tl.{name}, is_pure=True, pack=1)",
                a=handler._create_cast_expr(a, dtype),
                b=handler._create_cast_expr(b, dtype),
            )
        )


class TileIRHandlerOpOverrides(TritonHandlerOpOverrides):
    def div_rn(
        self, handler: GenerateASTFromInductor, a: object, b: object
    ) -> str | None:
        # ``tl.div_rn`` was not tried on TileIR: it keeps ``/``.
        return None

    def mul_rn(
        self, handler: GenerateASTFromInductor, a: object, b: object
    ) -> str | None:
        # TileIR's compiler takes no PTX, and failed on Inductor's
        # ``libdevice.mul_rn`` (``tt.extern_elementwise`` is not legalized),
        # the product of a scaled ``addcmul``: a plain product.  That one is
        # a multiplicand of an fma, which no contraction takes into another.
        return handler._default("mul", (a, b), {})


class TileIRBackend(TritonBackend):
    """TileIR code generation backend (extends Triton)."""

    @property
    def _rounds_scalars_on_host(self) -> bool:
        return True

    def _device_scalar_rounding(self, *, rounded: str, operand: str) -> str:
        # The float-to-integer cast already truncates toward zero.
        if rounded != "trunc":
            operand = f"tl.{rounded}({operand})"
        return f"tl.cast({operand}, tl.int64)"

    @property
    def name(self) -> str:
        return "tileir"

    @property
    def compiler_pipelines_ranges(self) -> bool:
        # TileIR's Triton front end feeds another compiler.
        return False

    @property
    def uses_triton_compiler(self) -> bool:
        return False

    @property
    def float_floor_division(self) -> FloorDivision:
        # TileIR's compiler fails on ``libdevice.fmod`` and on
        # ``libdevice.copysign`` (``PassManager::run``).
        return FloorDivision.INDUCTOR

    def handler_op_overrides(self) -> HandlerOpOverrides:
        return TileIRHandlerOpOverrides()

    def llm_prompt_profile(self) -> LlmPromptProfile:
        # The prompts name this backend by its registry name.
        return Backend.llm_prompt_profile(self)

    @property
    def lowers_philox_words(self) -> bool:
        # Whether the TileIR pass pipeline legalizes ``tl.randint4x``'s
        # ``tt.mulhiui`` is untested: keep the portable words.
        return False

    @property
    def supports_inter_loop_barriers(self) -> bool:
        # ``tl.debug_barrier()`` lowers to ``ttg.barrier``, which the TileIR
        # pass pipeline does not legalize.
        return False

    def supports_intra_loop_barriers(self, *, in_divergent_control_flow: bool) -> bool:
        return False

    @property
    def intra_loop_barriers_order_reads(self) -> bool:
        # No barrier walk runs here: the write hazards would only pin loops
        # out of ``range_warp_specialize``.
        return False

    @property
    def intra_loop_barriers_carry_iterations(self) -> bool:
        # Likewise for the hazards carried across iterations.
        return False

    @property
    def intra_loop_barriers_order_flat_loads(self) -> bool:
        # And for the packed quantized loads.
        return False

    @property
    def lowers_chunk_unbind(self) -> bool:
        return False

    @property
    def lowers_histogram(self) -> bool:
        return False

    @property
    def warns_fast_math_unused(self) -> bool:
        return False

    @property
    def codegen_name(self) -> str:
        return "triton"

    def supports_config_key(self, key: str) -> bool:
        # Override TritonBackend/Backend rejections for tileir-specific tunables
        if key in {"num_ctas", "occupancy"}:
            return True
        return super().supports_config_key(key)

    def supports_block_ptr_indexing(self) -> bool:
        return False

    # Tile IR distributes a tile over no warps of the config.
    thread_tensor_elements_limit = None

    def autotuner_heuristics(self) -> tuple[AutotunerHeuristicType, ...]:
        from ..autotuner_heuristics.tileir import TILEIR_HEURISTICS

        return TILEIR_HEURISTICS

    def tunable_fragments(self) -> dict[str, ConfigSpecFragment]:
        from ...autotuner.config_fragment import PowerOfTwoFragment

        return {
            **super().tunable_fragments(),
            "num_ctas": PowerOfTwoFragment(1, 2, 1),
            "occupancy": PowerOfTwoFragment(1, 8, 1),
        }

    @staticmethod
    def reserved_launch_param_names() -> frozenset[str]:
        return frozenset(
            {"grid", "warmup", "num_warps", "num_stages", "num_ctas", "occupancy"}
        )
