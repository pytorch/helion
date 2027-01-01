from __future__ import annotations

import abc
import collections
import dataclasses
import enum
import functools
import logging
import math
import operator
import os
from typing import TYPE_CHECKING
from typing import Any
from typing import Callable
from typing import Protocol
from typing import Sequence

import torch
from torch._inductor.codegen.simd import constant_repr

from .. import exc
from .._process_state import with_own_settings
from .._utils import next_power_of_2
from .ast_extension import expr_from_string
from .emitter_protocols import NO_RETRY
from .inductor_matmul import MatmulPlan
from .utils import is_full_slice

if TYPE_CHECKING:
    import ast
    from collections.abc import Collection
    from collections.abc import Mapping
    from collections.abc import Sequence
    import contextlib

    import sympy
    from torch._inductor.ops_handler import OpsHandler

    from ..autotuner.config_fragment import ConfigSpecFragment
    from ..autotuner.config_priors import ValuePrior
    from ..autotuner.config_spec import ConfigSpec
    from ..autotuner.llm.profile import LlmPromptProfile
    from ..autotuner.search_surface import BackendSearchSurface
    from ..runtime.config import Config
    from ..runtime.kernel import BoundKernel
    from ..runtime.kernel import OutputCodeOptions
    from ..runtime.settings import DotPrecision
    from ..runtime.settings import PrecompileMode
    from ..runtime.settings import Settings
    from ..runtime.structural_policy import StructuralPolicy
    from .aten_lowering import Lowering
    from .aten_lowering import LoweringContext
    from .autotuner_heuristics.registry import AutotunerHeuristicType
    from .autotuner_heuristics.registry import CompilerHeuristicSpecializationFact
    from .compile_environment import CompileEnvironment
    from .cute.lane_loops.statements import LanePlacement
    from .cute.lane_loops.statements import LaneScope
    from .device_function import Argument
    from .device_function import DeviceBodyContext
    from .device_function import DeviceFunction
    from .device_ir import DeviceIR
    from .device_ir import ForLoopGraphInfo
    from .device_ir import GraphInfo
    from .device_ir_analysis import DeviceIRAnalysis
    from .emitter_protocols import KernelGenerator
    from .emitter_protocols import RetryPolicy
    from .emitter_protocols import RootEmitter
    from .generate_ast import GenerateAST
    from .helper_function import CodegenInterface
    from .host_function import HostFunction
    from .inductor_lowering import CodegenState
    from .inductor_lowering import GenerateASTFromInductor
    from .inductor_lowering import GraphInterpreter
    from .inductor_matmul import MatmulFacts
    from .program_id import ForEachProgramID
    from .program_id import ProgramIDs
    from .reduction_strategy import BlockReductionStrategy
    from .reduction_strategy import ReductionEmitter
    from .reduction_strategy import ReductionStrategy
    from .tile_dispatch import TileStrategyDispatch
    from .tile_strategy import DeviceGridState
    from .tile_strategy import DeviceLoopState
    from .tile_strategy import PerThreadNDTileStrategy
    from .tile_strategy import TileStrategy
    from .tile_strategy import VecLaneWrapper

    InductorOpOverrides = OpsHandler[Any]

log: logging.Logger = logging.getLogger(__name__)


@dataclasses.dataclass(frozen=True)
class LauncherInfo:
    """Per-backend info for inlining the dependency-free launcher as a local
    ``helion.runtime`` shim (see :mod:`helion.runtime.precompile`), used by
    ``BoundKernel.to_code(options=OutputCodeOptions(allow_helion_deps=False))``."""

    launcher_module: str  # dotted path of the dep-free launcher, inlined verbatim
    launcher_symbol: str  # public launcher name that module defines
    launcher_alias: str  # underscore alias generated code binds it to
    deps: str  # runtime deps, for the header comment
    # ``helion.runtime.<fn>`` runtime helpers the generated host wrapper calls
    # (besides the launcher); the shim re-exports these so the body runs verbatim.
    runtime_helper_names: tuple[str, ...] = ()


class SeparateLoops(Protocol):
    """The top-level loops of a kernel, each of which a config can launch alone
    (``Backend.separate_loops``)."""

    @property
    def loops(self) -> Sequence[BoundKernel[Any]]:
        """Each loop as the bound kernel that holds it alone."""
        ...

    @property
    def defaults(self) -> list[Config]:
        """What each of them runs with untuned."""
        ...

    def arguments(
        self, configs: Sequence[Config], index: int, args: Sequence[object]
    ) -> tuple[object, ...]:
        """What a call with ``args`` passes to loop ``index``, once the loops before it
        ran with ``configs``. Those store into ``args``."""
        ...

    def joined(self, configs: Sequence[Config]) -> Config:
        """The kernel's config that launches each loop with its own."""
        ...

    def shared(self) -> Config | None:
        """The starting config of one launch for all loops, if their defaults fit one."""
        ...

    @property
    def few_elements(self) -> bool:
        """Whether the loops have so little to compute that a launch more counts."""
        ...

    @property
    def one_launch(self) -> Mapping[str, object]:
        """The ``autotune_config_overrides`` under which every config of the kernel has
        one launch for all loops."""
        ...


@dataclasses.dataclass(frozen=True)
class AutotuneGridPolicy:
    """How a backend limits grid-shaped autotune candidates.

    ``raise_independent_axis_block_size_minimums`` applies the legacy
    search-space heuristic that limits each grid axis separately.
    ``max_programs_per_root_grid`` enables a coupled candidate check on the
    product of all axes in each root grid. Backends may select either policy or
    both explicitly.
    """

    raise_independent_axis_block_size_minimums: bool = True
    max_programs_per_root_grid: int | None = None


def read_launcher_source(module_name: str) -> str:
    """Raw source of a dependency-free launcher module."""
    import importlib
    from pathlib import Path

    module = importlib.import_module(module_name)
    assert module.__file__ is not None
    return Path(module.__file__).read_text()


def dedupe_preserve_order(items: list[str]) -> list[str]:
    """De-duplicate ``items`` keeping first-seen order."""
    seen: set[str] = set()
    out: list[str] = []
    for item in items:
        if item not in seen:
            seen.add(item)
            out.append(item)
    return out


def ldexp_product(x: torch.Tensor, n: torch.Tensor) -> str | None:
    """What to write for a ``torch.ldexp(x, n)`` that a backend refuses, as
    a sentence of the refusal, or None where no product is eager's ldexp.

    Eager computes a float ``n``, and an integer or bool ``n`` under an
    integer or bool ``x``, as ``x * pow(2.0, n)``: the power in the dtype of
    ``n`` (fp32 for an integer or bool one), which is the dtype of the power
    of two tensors.  For an ``n`` with dimensions that product is eager's
    ldexp bit for bit (measured against eager on a B200).  ``x * 2.0 ** n``
    is not: Inductor lowers a base of 2 as ``exp2``.

    No product is named for a 0-dim ``n``, whose power eager computes under
    an fp64 or 16-bit ``x`` in the dtype the two promote to, and none for a
    float ``x`` with an integer or bool ``n``, which eager scales exactly: a
    power of two overflows, or is rounded, where the scaled value is not."""
    if n.ndim == 0 or (x.dtype.is_floating_point and not n.dtype.is_floating_point):
        return None
    if n.dtype.is_floating_point:
        product = "`x * torch.full_like(n, 2.0) ** n`"
    else:
        product = "`x * torch.full_like(w, 2.0) ** w` with `w = n.float()`"
    return (
        f"Write the product with the power of a tensor, {product}, which is "
        "what PyTorch computes for these operands"
    )


def _validate_subscript_indices(index: list[object]) -> int:
    """Validate supported kernel-tensor indices and count narrowing entries."""
    narrowed = 0
    for value in index:
        if value is None or is_full_slice(value):
            continue
        if isinstance(value, int):
            valid = value >= 0
        elif isinstance(value, slice):
            valid = (
                value.step in (None, 1)
                and isinstance(value.start, int)
                and isinstance(value.stop, int)
                and value.start >= 0
                and value.stop > value.start
            )
        else:
            valid = isinstance(value, torch.SymInt) or (
                isinstance(value, torch.Tensor) and value.ndim == 1
            )
        if not valid:
            raise exc.InvalidIndexingType(repr(value))
        narrowed += 1
    if narrowed > 1:
        raise exc.InvalidIndexingType(repr(index))
    return narrowed


class HandlerOpOverrides:
    """Backend overrides for the shared Inductor op handler.

    ``GenerateASTFromInductor`` asks these before its own lowering of the few
    ops whose backend form needs the handler's lifting facilities
    (``_lift``, ``_to_ast``, ``_create_cast_expr``, ``_expected_tensor_dtype``,
    ``parent_handler``).  Each method returns the lifted result name, or
    ``None`` to run the shared lowering.  The base class overrides nothing.
    """

    def to_dtype(
        self,
        handler: GenerateASTFromInductor,
        x: object,
        dtype: torch.dtype,
        src_dtype: torch.dtype | None,
    ) -> str | None:
        return None

    def rsqrt(self, handler: GenerateASTFromInductor, x: object) -> str | None:
        return None

    def div_rn(
        self, handler: GenerateASTFromInductor, a: object, b: object
    ) -> str | None:
        """The round-to-nearest fp32 quotient of a 32-bit or 16-bit float
        division (operands widened, the quotient left in fp32), on a backend
        whose ``/`` is not one; ``None`` where it is.  Asked for a quotient
        that is then truncated (``GenerateASTFromInductor.truediv``), and
        for a lowering's ``ops.div_rn``, a floor division's among them
        (``GenerateASTFromInductor.div_rn``)."""
        return None

    def mul_rn(
        self, handler: GenerateASTFromInductor, a: object, b: object
    ) -> str | None:
        """The product a lowering rounds before it uses it (``ops.mul_rn``:
        a floor division's by a host scalar's reciprocal, a scaled
        ``addcmul``'s), on a backend where Inductor's form of it is not that
        product; ``None`` where it is."""
        return None

    def integer_binary(
        self, handler: GenerateASTFromInductor, name: str, x: object, y: object
    ) -> str | None:
        return None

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
        """``x << y`` or ``x >> y`` (``name`` is the op's), computed in
        ``dtype``.  ``selected``: the count is not a literal, and a select
        on it takes the result where the count is in range and zero
        elsewhere."""
        return None

    def select_arm(
        self, handler: GenerateASTFromInductor, value: object, dtype: torch.dtype
    ) -> str | None:
        """``value``, an integer literal or an operand, as an arm of a
        select whose other arm has ``dtype``, on a backend where the two
        arms have to be of one type; ``None`` where the value takes the
        other arm's."""
        return None

    def join_arm(
        self,
        handler: GenerateASTFromInductor,
        arm: object,
        other: object,
        dtype: torch.dtype,
    ) -> str | None:
        """``arm``, an arm of ``dtype`` (``select_arm``'s), in the type of
        the select's ``other`` arm, a value of ``dtype`` that the backend
        holds in another type; ``None`` where ``arm`` stands as it is."""
        return None

    def neg(self, handler: GenerateASTFromInductor, x: object) -> str | None:
        return None

    def abs(self, handler: GenerateASTFromInductor, x: object) -> str | None:
        return None

    def float_test(
        self,
        handler: GenerateASTFromInductor,
        name: str,
        x: object,
        dtype: torch.dtype | None,
    ) -> str | None:
        """The test ``name`` (``isnan``, ``isinf`` or ``signbit``) of the
        value ``x``.  ``dtype`` is the dtype of the tensor that the node
        being lowered tests when that node is ``torch.<name>`` itself, and
        None when another node's lowering asks for the test of a value of
        its own (``GenerateASTFromInductor.tested_dtype``)."""
        return None

    def compare(
        self,
        handler: GenerateASTFromInductor,
        name: str,
        a: object,
        b: object,
        dtypes: frozenset[torch.dtype],
    ) -> str | None:
        """The compare ``name`` (``eq``, ``ne``, ``lt``, ``le``, ``gt``,
        ``ge``) of the values ``a`` and ``b``.  ``dtypes`` holds the dtypes
        of the tensors that the node being lowered compares when that node
        is the compare itself, and is empty when another node's lowering
        compares values of its own
        (``GenerateASTFromInductor.compared_dtypes``)."""
        return None

    def maximum(
        self, handler: GenerateASTFromInductor, a: object, b: object
    ) -> str | None:
        return None

    def minimum(
        self, handler: GenerateASTFromInductor, a: object, b: object
    ) -> str | None:
        return None

    def pow(self, handler: GenerateASTFromInductor, a: object, b: object) -> str | None:
        """The power a lowering asks for with ``ops.pow``, on a backend whose
        parent handler cannot render it from the handler's operands, which
        are names without a dtype.  The node being lowered says what dtype
        the power is computed in (``_expected_tensor_dtype``)."""
        return None


class BackendState(enum.Enum):
    """Maturity of a codegen backend."""

    EXPERIMENTAL = "experimental"  # Warns on use
    BETA = "beta"  # No warning, but no backwards-compat guarantee
    STABLE = "stable"


class FloorDivision(enum.Enum):
    """How a backend lowers the floor division of floats
    (``inductor_lowering_extra.div_mode``)."""

    # Inductor's lowering, the floor of the rounded quotient: for a backend
    # that cannot run the float remainder which eager's algorithm takes.
    INDUCTOR = "inductor"
    # ``c10::div_floor_floating`` in the operation's math dtype (float32 for
    # a 16-bit one): eager's kernel on Metal.
    EAGER = "eager"
    # Eager's CUDA kernel, which multiplies by a host scalar's reciprocal
    # and rounds to a 16-bit dtype twice.
    EAGER_CUDA = "eager_cuda"


class DeviceIRStage(enum.Enum):
    """Positions in device-IR lowering at which :meth:`Backend.rewrite_device_ir`
    runs, in pipeline order.

    ``lower_to_device_ir`` calls each stage at most once, in this order (the
    ``REDUCTION_*`` stages from inside
    :meth:`DeviceIR.register_rollable_reductions`, which returns after
    ``REDUCTION_BLOCK_IDS_REGISTERED`` for a reduction-free kernel), each
    between the same core steps a backend's inline block once separated, so
    a backend pass keeps its position relative to ``prepare_graph_lowerings``,
    the reduction roller, the structural analysis and the fact builders.
    """

    # After tracing, before ``rewrite_implicit_random_ops``.
    BEFORE_RANDOM_OPS = "before_random_ops"
    # Before ``prepare_graph_lowerings`` (graphs carry no lowerings yet).
    BEFORE_GRAPH_LOWERINGS = "before_graph_lowerings"
    # After ``prepare_graph_lowerings``.
    AFTER_GRAPH_LOWERINGS = "after_graph_lowerings"
    # After ``validate_host_tensor_usage``, the masking cleanup and the
    # ``range_warp_specialize`` pinning.
    AFTER_WARP_SPECIALIZE_PINNING = "after_warp_specialize_pinning"
    # After the epilogue-subtile candidate detection, before reduction rolling.
    AFTER_EPILOGUE_SUBTILE_DETECTION = "after_epilogue_subtile_detection"
    # ``register_rollable_reductions`` entry: graphs are the traced ones.
    REDUCTION_ROLLING_BEGIN = "reduction_rolling_begin"
    # After the reduction dims are collected, before ``reduction_block_ids``.
    REDUCTION_DIMS_COLLECTED = "reduction_dims_collected"
    # After ``reduction_block_ids``; reduction-free kernels stop here.
    REDUCTION_BLOCK_IDS_REGISTERED = "reduction_block_ids_registered"
    # After the roller pass, before the ``ReductionLoopSpec`` entries.
    REDUCTION_ROLLING_ANALYZED = "reduction_rolling_analyzed"
    # After the ``ReductionLoopSpec`` entries (and the per-loop
    # ``register_reduction_loop_config_slots`` calls).
    REDUCTION_LOOPS_REGISTERED = "reduction_loops_registered"
    # After the multi-root shared-pid ``xyz`` disallow.
    AFTER_MULTI_ROOT_PID_RESTRICTION = "after_multi_root_pid_restriction"
    # After ``DeviceIRAnalysis.build`` and the grid policy (``analysis`` set).
    AFTER_ANALYSIS = "after_analysis"
    # After ``build_kernel_matmul_fact`` (``analysis`` set).
    AFTER_KERNEL_MATMUL_FACT = "after_kernel_matmul_fact"
    # After ``build_pointwise_facts``, the last lowering step (``analysis`` set).
    AFTER_POINTWISE_FACTS = "after_pointwise_facts"


# Operations whose lowering has a faster approximate form under the fast_math
# setting on the CuTe backend, and of which Triton approximates the exp and
# exp2 (``triton/overrides.py``'s ``exp`` / ``exp2``, and the cute
# ``exp2_fastmath`` / ``exact_division`` / gelu templates), by the name
# ``exc.FastMathUnused`` reports them under; a backend can count more, or
# fewer (``Backend.fast_math_name``, which also names an fp32 division).
FAST_MATH_SENSITIVE_TARGETS: dict[object, str] = {
    torch.ops.aten.reciprocal.default: "reciprocal",
    torch.ops.aten.exp.default: "exp",
    torch.ops.aten.exp2.default: "exp2",
    torch.ops.aten.rsqrt.default: "rsqrt",
    torch.ops.aten.erf.default: "erf",
    torch.ops.aten.gelu.default: "gelu",
}


class Backend(abc.ABC):
    """Abstract base class for Helion code generation backends.

    A minimal backend implements the seven abstract members -- ``name``,
    ``dtype_str``, ``acc_type``, ``function_decorator``, ``constexpr_type``,
    ``default_launcher_name`` and ``library_imports`` -- plus whichever of the
    raise-by-default hooks the kernels it compiles reach: the expression
    printers (``program_id_expr``, ``cast_expr``, ``arange_expr``,
    ``grid_index_expr``, ``loop_index_expr``, ``scalar_load_expr``,
    ``where_expr``, ``minimum_expr``, ``zeros_expr``, ``full_expr``,
    ``reshape_expr``, ``broadcast_to_expr``, ``reduction_expr``, the lane /
    thread index and argreduce printers), ``inductor_op_overrides``,
    ``grid_barrier_stmt`` and the dependency-free launcher / JAX export hooks.
    The printers, ``inductor_op_overrides`` and ``grid_barrier_stmt`` raise
    ``BackendUnsupported`` until overridden; the launcher / JAX export hooks
    (``dependency_free_launcher_info``, ``capture_jax_launch_metadata``,
    ``build_jax_fn_code``) raise ``NotImplementedError``, and ``check_export``
    refuses the exports they stand for before any code is generated (a
    backend with a JAX launch path overrides it too).  Every other method
    has a default describing the Triton-style tile backend, so a new backend
    overrides only what differs.  Per-op codegen handlers live in the
    backend package's ``_codegen_modules`` (loaded by
    ``backend_registry.import_backend_codegen``) and the class registers
    through ``backend_registry.register_compiler_backend``.

    The methods are grouped into facets, marked by the section comments below
    in this order: identity and capability predicates; config policy; type
    strings and the expression printer; reduction lowering; reference
    execution; the autotune search surface; indexing, fake tensors and
    block-size constraints; the autotuner (fragments, seeds, benchmarking,
    compile cache); the expression printer for tensors, reductions and casts;
    the generated module skeleton and launch arguments; lowering intercepts
    and the per-thread execution model; the codegen pipeline, backend state
    and registries; host wrapper arguments; runtime hooks; strategy factories
    and the autotune entry point.  A backend-specific decision belongs behind
    a hook in one of these facets with a no-op default.
    ``scripts/check_backend_isolation.py`` fails core code that names the CuTe
    backend (a comparison against its name, a ``BackendUnsupported`` raised
    with its name as a literal, or an import of the CuTe packages) and a
    backend package that imports another backend's.
    """

    # -- identity and capability predicates ------------------------------------

    @property
    @abc.abstractmethod
    def name(self) -> str:
        """Backend name used for codegen dispatch (e.g., 'triton')."""
        ...

    @property
    def state(self) -> BackendState:
        """Maturity of this backend; experimental backends emit a warning."""
        return BackendState.EXPERIMENTAL

    @property
    def experimental_warning(self) -> str:
        """Warning shown once when this experimental backend is used."""
        return f"The '{self.name}' backend is experimental and may have limited functionality."

    def device_recommendation(self, device: torch.device) -> str | None:
        """Advice to show when another backend is selected for this device.

        Called without validating or initializing this backend's dependencies.
        Return None unless this backend is recommended for the target hardware.
        """
        return None

    def unsupported(self, detail: str) -> exc.BackendUnsupported:
        """The ``BackendUnsupported`` this backend raises for ``detail``.

        Core raises ``raise env.backend.unsupported("...")`` instead of naming
        a backend in a literal ``BackendUnsupported("<name>", ...)``.
        """
        return exc.BackendUnsupported(self.name, detail)

    def reserved_device_names(self) -> frozenset[str]:
        """Identifiers the device function never allocates as variables.

        The CuTe DSL treats ``_`` as a write-only discard binding, so a host
        local of that name must reach the kernel through a renamed argument.
        """
        return frozenset()

    def output_only_names(self) -> list[str]:
        """Host names of the output-only tensors the launcher returns.

        Filled by ``build_launcher_args`` on backends whose launcher allocates
        the kernel's outputs (Pallas); the host wrapper then assigns the
        launcher's result to these names and allocates their placeholders on
        the meta device.  Empty when the launcher returns nothing.
        """
        return []

    def cacheable_output_only_names(self) -> list[str]:
        """Output placeholders whose metadata is fixed by input specialization."""
        return self.output_only_names()

    @property
    def lowers_integer_powers(self) -> bool:
        """Whether scalar device expressions prove bounded integer powers
        (``integer_power.prepare_integer_powers``) before printing."""
        return False

    @property
    def requires_proved_integer_powers(self) -> bool:
        """Whether an integer power the proof cannot bound is a refusal
        (``BackendUnsupported``) rather than left to the sympy printer."""
        return False

    @property
    def supports_inter_loop_barriers(self) -> bool:
        """Whether a barrier can be placed between sibling device loops that
        write and then read the same tensor (``needs_barrier_before``), or
        with ``intra_loop_barriers_order_reads`` read and then write it."""
        return False

    @property
    def orders_overlapping_inputs(self) -> bool:
        """Whether the barrier walks and the tile dependencies order accesses
        through tensor arguments that overlap at runtime as accesses of one
        storage (``CompileEnvironment.input_storage_aliases``), so the cache
        key partitions tensor arguments by overlap rather than by identity
        (``_overlap_aliases``)."""
        return False

    def supports_intra_loop_barriers(self, *, in_divergent_control_flow: bool) -> bool:
        """Whether a load that may read what a store wrote, earlier in the
        same body, in an earlier iteration or through device pointers
        (``mark_intra_loop_raw_barriers``), can be preceded by a barrier, as
        can a write after a read or a store with
        ``intra_loop_barriers_order_reads``; ``in_divergent_control_flow``
        asks about an access inside a branch whose condition may differ
        across the threads that would synchronize."""
        return False

    @property
    def intra_loop_barriers_order_atomics(self) -> bool:
        """Whether atomics take part in the barriers
        ``mark_intra_loop_raw_barriers`` asks for: a load after an atomic of
        its loop body takes one, as one after a store does, and so does an
        atomic after a store (or an atomic it does not commute with) that may
        reach its target; a backend whose own barrier pass orders atomics
        says False."""
        return True

    @property
    def intra_loop_barriers_carry_iterations(self) -> bool:
        """Whether a load in a device loop's body takes the barrier
        ``mark_intra_loop_raw_barriers`` asks for when a store late in an
        earlier iteration may reach it, as one after an earlier store of the
        same iteration does; a backend whose own barrier pass orders the
        accesses of consecutive iterations says False (the walk still carries
        a loop that accesses memory through device pointers, which may reach
        any storage)."""
        return True

    @property
    def intra_loop_barriers_order_flat_loads(self) -> bool:
        """Whether a packed quantized load (``flat_offset_loads``), a read of
        anywhere in its tensor, takes the barrier
        ``mark_intra_loop_raw_barriers`` asks for: its codegen places it.  With
        False the hazard stays pending for the next access."""
        return False

    @property
    def intra_loop_barriers_order_reads(self) -> bool:
        """Whether a store (or atomic, or snippet) after another thread's read
        of its storage takes the barrier ``mark_intra_loop_raw_barriers``
        asks for, as does a later sibling loop that writes what an earlier
        one read (a write-after-read); and a store after another thread's
        store it may overwrite, and such a sibling loop (a write-after-write)."""
        return False

    @property
    def lowers_chunk_unbind(self) -> bool:
        """Whether ``torch.chunk`` / ``torch.unbind`` of a size-two axis lower
        on the device (through ``hl.split``)."""
        return False

    @property
    def lowers_device_assertions(self) -> bool:
        """Whether device code can check a value (``torch._assert_async``)."""
        return False

    @property
    def lowers_histogram(self) -> bool:
        """Whether ``hl.histogram`` lowers on the device."""
        return False

    @property
    def takes_stack_tensor_store_calls(self) -> bool:
        """Whether ``hl.store`` on a stack tensor is traced for this backend.

        Without it the call ends as it always has, in ``NotInsideKernel``
        while the kernel's types are propagated, and
        ``tensors[index] = value`` is the spelling of a store through a stack
        tensor.  A backend that returns True lowers the call, its
        ``extra_mask`` included, or refuses by name the forms it does not
        take."""
        return False

    @property
    def masks_dots_after_planning(self) -> bool:
        """Whether the backend masks the operands of an ``hl.dot`` that may hold
        inf or NaN past its K tile only once its planners have seen the graph
        (``mask_bare_dot_operands``).  CuTe finds an attention by its
        ``hl.dot(p, v)`` and Metal a 4-bit weight by the operand that unpacks
        it. Neither knows them with ``_mask_to(p, 0)`` in place of ``p``."""
        return False

    @property
    def lowers_mask_select(self) -> bool:
        """Whether the backend lowers ``_mask_select``, with which
        ``mask_loop_carries`` keeps a partial tile's padded lanes out of a
        loop carry; without it such a carry takes the values those lanes
        load (FlyDSL)."""
        return False

    def specialize_phase_dispatch(
        self, owner: ForEachProgramID, body: list[ast.AST], first: int, stop: int
    ) -> list[ast.AST]:
        """Specialize the compiler's root dispatch to one known PID interval."""
        return list(body)

    @property
    def kernels_sync_across_ranks(self) -> bool:
        """Whether the backend's kernels can synchronize across the ranks of
        a process group (symmetric memory, a cross-rank ``hl.barrier()``),
        which needs persistent kernels
        (``CompileEnvironment.restrict_pid_types_for_persistent``).  A backend
        whose kernels can't keeps its pid types in a distributed process."""
        return True

    def barrier_allows_pid_type(self, pid_type: str) -> bool:
        """Whether this PID schedule preserves a phase boundary between root loops.

        Explicit barriers and implicit dependencies both impose phase order.
        Blocked persistent execution is the default. A backend may admit
        other schedules, for example by launching phases separately or by
        restarting interleaved workers after a grid barrier.
        """
        return False

    def local_fetch_add_fake_shape(
        self, target: torch.Tensor, index: list[object]
    ) -> torch.Tensor | None:
        """The fake result of ``hl.atomic_add(..., return_old=True)`` when the
        backend lowers it as a local fetch-add returning one old value per
        logical index; ``None`` for the generic subscript shape."""
        return None

    def transform_launch_grid(self, fn: DeviceFunction, grid_expr: ast.AST) -> ast.AST:
        """Rewrite the host launch grid of ``fn`` (the pid strategy's grid)
        for backend-owned launch structure: extra CTAs per tile, cluster
        dimensions.  Returns ``grid_expr`` unchanged by default."""
        return grid_expr

    @property
    def supports_augmented_assign(self) -> bool:
        """Whether the device language accepts ``x -= y`` on a scalar."""
        return True

    @property
    def supports_masked_atomics(self) -> bool:
        """Whether ``hl.atomic_*`` takes an ``extra_mask`` here: its atomics'
        lowering predicates their lanes."""
        return False

    @property
    def folds_static_program_counts(self) -> bool:
        """Whether a statically known program count may be folded into the
        grouped-ordering arithmetic (``L2GroupingProgramIDs``)."""
        return False

    @property
    def relowered_memory_ops_take_new_slots(self) -> bool:
        """Whether a load or store that code generation lowers again (a
        ``while`` condition, again at the end of the loop's body) takes the
        next per-memory-op config slots (``indexing``,
        ``load_eviction_policies``) rather than the ones it took first."""
        return True

    @property
    def reduction_loops_allow_non_power_of_two(self) -> bool:
        """Whether a ``ReductionLoopSpec`` may take a non-power-of-two size."""
        return False

    @property
    def reduction_loops_allow_full_extent(self) -> bool:
        """Whether a ``ReductionLoopSpec`` may take the reduction's full extent."""
        return False

    def canonicalizes_reduction_loop_blocks(self) -> bool:
        """Whether ``CompileEnvironment.canonical_block_id`` follows a
        ``ReductionLoopBlockSizeSource`` to the block it was derived from (a
        backend whose reduction loops share their block's identity)."""
        return False

    @property
    def merges_reduction_dims(self) -> bool:
        """Whether a reduction over several adjacent dims lowers as one
        reduction over a flattened view (``merge_reduction_dims``; needs
        ``static_shapes`` so a later input cannot change the view's strides).
        Off for a backend whose tensor argument handling is untested with
        views."""
        return False

    @property
    def requires_merged_reduction_dims(self) -> bool:
        """Whether ``merge_reduction_dims`` flattens the dims of a multi-dim
        reduction wherever it can prove to: with everything else that is
        computed along them, and for a chain of reductions that the kernel
        writes itself.  A multi-dim ``any`` or ``all`` that it cannot flatten,
        and any multi-dim reduction without ``static_shapes``, is then a
        refusal (``BackendUnsupported``) unless
        ``defer_unmerged_reduction_chain`` requires a complete backend owner."""
        return False

    def defer_unmerged_reduction_chain(
        self, result: torch.fx.Node, source: torch.fx.Node, dims: tuple[int, ...]
    ) -> bool:
        """Require a complete backend owner for an otherwise unsupported chain.

        Returning True retains the original producer coordinates. The backend
        must reject code generation if that complete owner cannot lower it;
        this is not permission to use an unsupported scalar reduction chain.
        """
        return False

    @property
    def argreduce_returns_first_extremum(self) -> bool:
        """Whether an ``argmax`` or ``argmin`` over a dim returns the index of
        the first of equal extrema, as eager does, on every device the
        backend targets.  ``torch.max`` and ``torch.min`` over a dim of more
        than one element take their index from it (``_extremum_with_index``),
        and a backend without it refuses them (``BackendUnsupported``)."""
        return True

    @property
    def warns_fast_math_unused(self) -> bool:
        """Whether a kernel with fast-math-sensitive operations warns when the
        ``fast_math`` setting is off (``exc.FastMathUnused``)."""
        return False

    def fast_math_reaches_code(self) -> bool:
        """Whether the ``fast_math`` setting can change the code generated for
        the current kernel, asked after the ``BEFORE_GRAPH_LOWERINGS`` rewrites
        (a backend reads what its rewrites proved from the compile environment):
        False suppresses ``exc.FastMathUnused`` (a native plan proved for every
        root, whose code ignores the setting on every config)."""
        return True

    def fast_math_name(self, node: torch.fx.Node) -> str | None:
        """The name ``exc.FastMathUnused`` reports ``node``, a floating-point
        operation, under when the ``fast_math`` setting changes how it lowers,
        else None: one of ``FAST_MATH_SENSITIVE_TARGETS``, or a plain true
        division.  None does not promise the same lowering: a backend may
        also pass a fast-math flag to operations the warning does not count
        (for example ``log1p``, and ``tanh`` on ROCm's Triton)."""
        from .inductor_lowering import _is_plain_true_division
        from .inductor_lowering import functional_target

        # An in-place op lowers as its functional overload, and changes with
        # the setting as that does.
        name = FAST_MATH_SENSITIVE_TARGETS.get(functional_target(node))
        if name is None and _is_plain_true_division(node):
            return "fp32 division"
        return name

    @property
    def supports_autotune_multi(self) -> bool:
        """Whether ``Kernel.autotune_multi`` can run on this backend."""
        return False

    @property
    def controls_fp_contraction(self) -> bool:
        """Whether this backend can compile a kernel with
        ``Settings.fp_contraction`` off, contracting no separately written
        float multiply and add into an FMA (Triton's ``enable_fp_fusion=False``,
        CuTe's libNVVM ``-fma=0``).  A backend without it refuses the setting
        (``exc.BackendUnsupported``) rather than ignoring it."""
        return False

    @property
    def supports_debug_dtype_asserts(self) -> bool:
        """Whether ``Settings.debug_dtype_asserts`` can run on this backend.

        The setting emits Triton ``tl.cast`` / ``tl.static_assert`` checks
        after every device node, so only backends that generate Triton support
        it.
        """
        return False

    @property
    def supports_eager_prepared_call(self) -> bool:
        """Whether eager calls may reuse a resolved ``BoundKernel`` directly.

        The prepared call still enters the backend's generated host wrapper; it
        only bypasses Helion's repeated binding and specialization lookup.  The
        default is conservative because some backends own call-time behavior in
        :meth:`Kernel.__call__` before the wrapper is reached.
        """
        return False

    @property
    def binds_inductor_call_facts(self) -> bool:
        """Whether code generated for an Inductor graph reads facts its calls
        may not hold: base alignment past ``GPU_ALIGN_BYTES``, the binding's
        dispatch guards, the traced strides of inputs the graph keeps
        symbolic.

        Such a backend renders and tunes for the graph under the graph's
        facts (``inductor_call_facts``), tunes on a binding of its own and
        keys its configs by those facts.  A backend whose code reads none of
        them keeps one binding, and one tuned config, for eager calls and
        Inductor renders alike.
        """
        return False

    def unsearched_default_config(self, bound: BoundKernel[Any]) -> Config:
        """What to run instead of searching, before the user's overrides.

        For example ``out[t] = table[ids[t]]`` can run with a packet per
        thread instead of an element. Promoting that packet to the spec's
        default instead would also change the search's accuracy baseline,
        seed order and cache key. Leave those to ``ConfigSpec.default_config``.

        The key of a binding holds the layout guards that the default config needs and
        does not ask for this one. So this one must not read tensor descriptors.
        """
        return bound.config_spec.default_config()

    @property
    def falls_back_from_refused_default(self) -> bool:
        """Whether a kernel that does not autotune runs the autotuning
        reference config when this backend refuses to compile the default a
        heuristic promoted (``BoundKernel._with_fallback``).  Only for a
        backend whose reference config is a correct replacement for every
        default it refuses."""
        return False

    def reads_inductor_call_facts(
        self, env: CompileEnvironment, device_ir: DeviceIR
    ) -> bool:
        """Whether the code generated for the kernel traced as ``device_ir``
        reads the facts of ``binds_inductor_call_facts``: every kernel of such
        a backend, and a kernel of another one whose lowering reads them
        (``BoundKernel.reads_inductor_call_facts``).  Called with ``env``
        active."""
        return self.binds_inductor_call_facts

    @property
    def isolates_unaligned_lowering_binds(self) -> bool:
        """Whether Inductor lowering binds with an unaligned example input
        must run isolated rather than sharing the kernel's eager bind cache."""
        return False

    @property
    def supports_inductor_fusion(self) -> bool:
        """Whether generated kernels apply Inductor's prologue/epilogue hooks.

        ``torch.compile`` fusion splices Inductor-generated Triton code into the
        kernel through ``load_transform``/``store_transform``.  A backend that
        does not honor those hooks must lower its kernels unfused; otherwise
        Inductor would drop the fused producers and consumers.
        """
        return False

    @property
    def drops_unread_scratch_arguments(self) -> bool:
        """Whether a kernel-local scratch tensor the finished kernel no longer
        reads loses its parameter and launcher argument
        (``scratch_tensors.drop_unused_scratch_arguments``).

        Only a backend whose late passes drop such a tensor's stores needs
        it.  The removal deletes one positional argument of the launch, so a
        backend whose launcher keywords hold positions into those arguments
        (Pallas's output and in-place indices, Metal's by-value list) keeps
        it off.
        """
        return False

    @property
    def dynamo_captures_kernel_launch(self) -> bool:
        """Whether Dynamo may trace a kernel call inline down to its launch.

        On PyTorch builds without Helion's fusion entrypoints, ``torch.compile``
        traces ``Kernel.__call__`` and the generated host wrapper.  That is how
        Dynamo captures Triton launches (as user-defined Triton kernels) and
        where Pallas's compile capture hooks in, so it stays the default.
        Backends whose launch Dynamo cannot trace return False and are captured
        as the Helion kernel HOP instead.
        """
        return True

    @property
    def dynamo_inline_capture_loses_view_writes(self) -> bool:
        """Whether Dynamo's inline capture drops a launch's write through a view.

        A Triton launch is captured as a user-defined Triton kernel, whose
        functionalization clones a mutated view's base-storage span from the
        materialized view and so loses the write.  On builds with the template
        lowering, a call that writes an input through a view is captured as
        the Helion kernel HOP instead.
        """
        return False

    @property
    def max_tensor_numel(self) -> int | None:
        """Per-tile maximum tensor element count enforced during config search.

        Triton has a hard internal ceiling (currently 2**20) past which its
        codegen rejects the kernel, so the search must avoid generating
        configs that exceed it. Pallas/Mosaic has no analogous compile-time
        cap; tile size is bounded by VMEM bytes (already guarded at runtime
        in :mod:`helion.runtime`). Backends that don't need the cap should
        return ``None`` to disable the constraint.
        """
        from ..autotuner.config_generation import TRITON_MAX_TENSOR_NUMEL

        return TRITON_MAX_TENSOR_NUMEL

    def min_dot_search_size(self, floor: tuple[int, int, int]) -> tuple[int, int, int]:
        """The least blocks the autotuner searches for a matmul's M, N and K,
        whose ``min_dot_size`` is *floor*: a backend whose lowerings take
        smaller tiles widens the search below it.  *floor* stays the least
        block of the default config (``BlockSizeSpec.update_default_floor``),
        so a default keeps its meaning."""
        return floor

    @property
    def pads_small_matmul_dims(self) -> bool:
        """Whether a matmul output tile may be larger than a small M / N
        dimension: the lowering masks the rows / columns past the extent, so
        the autotuner may search output block sizes beyond the dimension
        (``SMALL_DIM_BLOCK_SIZE_OVERSHOOT``), where a hardware-aligned MMA
        tile runs faster than the dimension-sized one.  Backends whose
        lowerings read and write exactly the dimension keep the search
        ceiling at the extent.
        """
        return False

    @property
    def squeezes_unit_tile_loads(self) -> bool:
        """Whether a pointer load that a matmul operand reads drops the dims
        that a tile of block size 1 indexes and reshapes the result back
        (``PointerIndexingStrategy``): ``k[tile_b, tile_n, :]`` with
        ``tile_b`` one wide loads a 2-D ``[tile_n, D]`` tile, which
        ``tl.reshape`` returns to ``[1, tile_n, D]``.  The matmul lowering
        receives that full-rank tile, as without the squeeze (for a
        unit-batch ``bmm`` it reshapes the operands to 2-D for ``tl.dot``
        itself); only the load's rank changes."""
        return False

    @property
    def tiles_exceed_extents(self) -> bool:
        """Whether a tile may be larger than its dimension: a size-1 matmul
        output dimension takes its configured block (``pads_small_matmul_dims``)
        rather than 1, and a tensor descriptor's box may exceed the tensor
        (TMA zero-fills a load's excess and drops a store's) and, along the
        contiguous dimension, 256 elements (issued as several boxes)."""
        return False

    @property
    def tma_row_gathers(self) -> bool:
        """Whether a tensor-descriptor load of the rows an index tensor names
        lowers to a TMA gather (``descriptor_call("gather", ...)`` of the rows
        and the column box's start; ``indexing_strategy._row_gather``)."""
        return False

    @property
    def places_pdl_markers(self) -> bool:
        """Whether the backend's finalize hooks (``finalize_device_body`` and
        ``finalize_kernel_def``) take the kernel's entry markers
        (``hl.prefetch_code`` and the PDL entry ops) and exit ops in the body and
        place them themselves; otherwise they surround the final body."""
        return False

    @property
    def uses_triton_compiler(self) -> bool:
        """Whether kernels compile through Triton's compiler and GPU targets,
        whose libdevice, inline PTX, descriptor legality checks and outlined
        helpers Helion relies on (Triton and Gluon; not TileIR, whose Triton
        front end feeds another compiler)."""
        return False

    @property
    def refuses_paired_index_lanes_per_config(self) -> bool:
        """Whether this backend's lowering refuses, config by config, a
        subscript whose 1-D index tensors would pair the lanes of two
        sources beside a 0-d index tensor (the refusal in
        ``compute_per_dim_indexing`` of ``indexing_strategy``).  Its index
        expressions pair such lanes, which is the statement on whole tensors
        at a config whose blocks each hold their tile, so a kernel that one
        of its configs gets right has to bind: the refusal at bind
        (``CompileEnvironment.
        refuse_repeated_first_indexer_beside_a_zero_dim_index``) is left to
        the lowering."""
        return False

    @property
    def native_nested_tile_bounds(self) -> bool:
        """Whether nested tiles use the native range's counter, upper mask and edge."""
        return False

    @property
    def device_code_in_strings(self) -> bool:
        """Whether the generated module holds device code as the text of a
        string (Metal's MSL), where the names it reads are no Python names."""
        return False

    @property
    def float_floor_division(self) -> FloorDivision:
        """How a float floor division is lowered.  A backend that can run the
        float remainder (``ops.fmod``) of eager's algorithm names the eager
        kernel of the devices its kernels run on."""
        return FloorDivision.INDUCTOR

    @property
    def lowers_ldexp_product(self) -> bool:
        """Whether to trace the product form of ldexp as separate operations
        so each gets its own dtype. Backends that refuse this form need the
        original node for their diagnostic."""
        return False

    @property
    def refuses_bool_power_by_loop_bool(self) -> bool:
        """Whether a power of a bool tensor by a bool that the device loop
        computes (``x ** (n + n > 4)``) is refused by name
        (``check_scalar_operand`` of ``inductor_lowering_extra``).  Eager has
        no check of such an exponent: the power is the tensor or ones by
        that bool, which the lowering selects (``pow_tensor_scalar``).  A
        backend on which the form never compiled names itself and keeps
        refusing it; one on which it compiled keeps compiling it."""
        return False

    @property
    def compiler_pipelines_ranges(self) -> bool:
        """Whether the compiler software-pipelines ``tl.range`` loops by their
        ``num_stages`` (Triton's), issuing an iteration's loads ahead of the
        body by data dependencies alone."""
        return False

    @property
    def pad_factory_tensors_to_power_of_2(self) -> bool:
        """Whether on-device tensor factory ops (zeros/ones/empty/full/...) should
        have their integer dim sizes rounded up to the next power of 2.

        Triton requires power-of-2 block sizes, so the default is True. Pallas
        does not require this and the padding causes broadcast mismatches
        against unpadded full-tensor loads.
        """
        return True

    def joins_factory_extents(self, host_function: HostFunction) -> bool:
        """Whether device IR types this kernel's factory tensors of static
        dims on the dims of the full slices their padded extents pinned
        (``CompileEnvironment.renew_factory_pinned_extents``).

        A backend that pads factory tensors types ``weight.new_zeros(n)``
        with the next power of two of ``n``.  An op between that tensor and a
        full slice of ``n`` elements then pins the slice's dim to the power
        of two, and the reductions over the pinned values take a second dim
        of that size. A backend can give the axis one dim for both uses,
        retaining a mask for any padding lanes. The default keeps the
        padded literal.
        """
        return False

    @property
    def requires_shape_specialized_module(self) -> bool:
        """Whether distinct ``static_shapes`` specializations must compile to
        distinct Python modules (i.e. the generated module holds shape-specific
        mutable state cached across calls).

        Pallas caches output-meta descriptors proven fixed by a static input
        specialization on the generated module. Since ``PyCodeCache`` keys
        modules by source text, distinct static bindings could otherwise share
        a module and inherit its first descriptors. The compiler folds the input
        signature into the module cache key to prevent that.

        Backends that allocate outputs fresh each call and hold no shape-dependent
        module state (e.g. Triton) return False and may freely share a module
        across shapes.

        This signature only distinguishes inputs that ``bind()`` already keys to
        separate BoundKernels. Pallas creates other output descriptors per call
        and keys launcher state, padding decisions and direct-call signatures
        by the actual argument metadata. Runtime scalar extents and post-mutation
        shapes therefore do not require a separate module per value.
        """
        return False

    @property
    def codegen_name(self) -> str:
        """Backend name used to look up registered codegen functions."""
        return self.name

    def validate_environment(self) -> None:
        """Raise a ``helion.exc.*`` error if this backend cannot run here.

        Called once per :class:`CompileEnvironment` for the *selected* backend
        (never at registration time), so a backend can hard-require libraries,
        CUDA versions, or hardware and fail fast with an actionable message
        instead of crashing deep in codegen. The default is a no-op.
        """
        return None

    def rng_streams(self) -> tuple[str, ...]:
        """The ``cute_rng_stream`` settings this backend's RNG lowering accepts,
        its default first: a backend without a stream choice keeps the inert
        single-word stream (``word0``)."""
        return ("word0",)

    @property
    def lowers_philox_words(self) -> bool:
        """Whether this backend generates code for ``random_ops._philox_word``
        (one Philox4x32-10 output word). The RNG ops then draw their words
        through it instead of the portable int64 arithmetic of
        ``random_ops._philox_uint32x4``, whose 16-bit limb products cost
        several times the instructions of native 32-bit multiplies."""
        return False

    def collective_owns_tile(self, fn: DeviceFunction, block_id: int) -> bool:
        """Whether a typed physical collective owns an axis's element coordinates."""
        return False

    # -- config policy ---------------------------------------------------------

    def codegen_config(self, config: Config) -> Config:
        """Resolve a backend-owned physical schedule without mutating search input."""
        return config

    def output_block_sizes(
        self, spec: ConfigSpec, config: Config, indices: tuple[int, ...]
    ) -> tuple[list[int], dict[str, object]]:
        """Physical block sizes and the backend settings a baseline must
        inherit to reproduce those at the returned tensor's shape axes."""
        return config.block_sizes, {}

    def unpin_reference_tiles(
        self, spec: ConfigSpec, reference: Config
    ) -> list[Config]:
        """Other reference templates, if a schedule pins the output tile."""
        return []

    def config_value_priors(self, config_spec: ConfigSpec) -> dict[str, ValuePrior]:
        """Per-config-key priors that bias the autotuner's random exploration.

        Returns a mapping from config-key name (e.g. ``"num_warps"``,
        ``"indexing"``, ``"tcgen05_cluster_m"``) to a
        :data:`~helion.autotuner.config_priors.ValuePrior`. Half of the random
        portion of the initial population is drawn using these priors (the other
        half stays uniform), so the search starts denser in the region good
        configs tend to occupy without losing coverage. Keys without a prior --
        and every key when this returns an empty mapping -- are sampled
        uniformly. The default is no bias.
        """
        return {}

    def can_reuse_autotune_result(self, spec: ConfigSpec, config: Config) -> bool:
        """Check a cached winner's optional local runtime dependencies on this host."""
        return True

    def refuses_cached_config(self, spec: ConfigSpec, config: Config) -> bool:
        """Whether this backend refuses an entry of a local or remote autotune
        cache, which the cache then takes as a miss and tunes again
        (``AutotuneCacheBase._get_usable_config``), or of an AOT cache's
        collected tuning data, whose shape the collect mode then tunes
        again.  The default keeps every entry: ``set_config`` reports one
        that it refuses.  The AOT evaluate and compile modes do not ask:
        the evaluate mode replaces a config that this binding refuses
        through its own check (``AOTAutotuneCache._binds_here``), and the
        compile mode holds a slot to its config.

        This hook answers from the config.  An entry of a local or remote
        cache that it keeps and that the kernel's code generation then
        refuses (``BackendUnsupported``) is tuned again as well
        (``BoundKernel.autotune``)."""
        return False

    def standalone_config(
        self, spec: ConfigSpec, config: Config, *, stored: bool = False
    ) -> Config:
        """Resolve a recorded choice to the portable program exported for its slot."""
        return config

    def validate_aot_bundle_config(self, config: Mapping[str, object]) -> None:
        """Reject a new backend schedule the legacy AOT bundle cannot reproduce."""
        return None

    def render_checked_static_aot(
        self,
        bound: BoundKernel[Any],
        config: Config,
        render: Callable[[Config], ast.Module],
    ) -> ast.Module | None:
        """Retry a refused static AOT config behind a guard on its host entry.
        Return None when this backend has no checked variant for the call.
        """
        return None

    @classmethod
    def aot_runtime_imports(
        cls,
    ) -> tuple[str, tuple[str, ...], tuple[str, ...]] | None:
        """The installed launcher, the helpers allowed in any AOT variant of this
        backend and those allowed only in an exact static one, or None for a
        self-contained runtime.
        """
        return None

    @property
    def reads_aot_export_facts(self) -> bool:
        """Whether code generation reads what an AOT cache holds a binding
        to (``AOTAutotuneCache._hold_to_exported_code``).

        The code that such a binding compiled before the hold is not what
        it generates afterwards, and the cache drops it.  A backend that
        generates the same code either way keeps it, but for a kernel with a
        row that an export refuses to roll (``DeviceIR.rows_beside_wider_ones``).
        """
        return False

    def aot_fallback_config(self, spec: ConfigSpec, config: Config) -> Config:
        """Choose a usable program when an AOT winner needs an unavailable dependency."""
        return spec.default_config()

    def config_is_left_to_the_caller(
        self, config_spec: ConfigSpec, config: Config
    ) -> bool:
        """Whether only a config that the caller names may take what
        ``config`` selects on this binding.

        A backend answers True for a lowering that holds on this binding
        under a precondition on the caller's data.  No search generates such
        a config here, and tuning data collected on another shape of the
        kernel is neither measured nor reused here
        (``AOTAutotuneCache._tuner_may_apply``).  A config passed to the
        kernel is not asked.
        """
        return False

    def autotune_config_is_viable(
        self, config_spec: ConfigSpec, config: Config
    ) -> bool:
        """Return whether an automatically generated config is worth compiling.

        This hook only screens candidates produced during autotuning. An explicit
        fixed config still reaches normal backend validation and compilation.
        """
        return True

    def autotune_grid_policy(self, config_spec: ConfigSpec) -> AutotuneGridPolicy:
        """Return how autotuning should limit grid-shaped candidates."""
        return AutotuneGridPolicy()

    # -- type strings and the expression printer (scalars, indices, loops) -----

    def root_coordinate_type_str(self, dtype: torch.dtype) -> str:
        """Signed arithmetic type for an axis with a noncanonical grid range."""
        return self.dtype_str(dtype)

    @abc.abstractmethod
    def dtype_str(self, dtype: torch.dtype) -> str:
        """Convert a torch dtype to a backend-specific type string.

        For example, Triton returns 'tl.float32' for torch.float32.
        """
        ...

    @abc.abstractmethod
    def acc_type(self, dtype: torch.dtype) -> str:
        """Get the accumulator type string for reductions.

        Some backends may promote certain types for numerical stability
        during reductions (e.g., fp16 -> fp32).
        """
        ...

    # Automatic index width accounts for the strides seen by device code.
    # A launcher that always materializes contiguous inputs can opt out.
    indexes_strided_inputs: bool = True
    # Whether a tensor of more than 2**31 elements that the kernel creates makes the
    # automatic index width Int64. Triton refuses an access that Int32 cannot reach.
    widens_for_created_tensors: bool = False

    # A backend where adding a padded lane to a signed 64-bit coordinate
    # can overflow before the mask runs uses this unsigned carrier instead.
    unsigned_lane_offset_type: str | None = None

    def tile_index_dtype(
        self, index_dtype: torch.dtype, *, serial_device_lane: bool = False
    ) -> torch.dtype:
        """The tensor dtype of a physical tile coordinate."""
        return index_dtype

    def index_type_str(self, index_dtype: torch.dtype) -> str:
        """Get the index type string for the given dtype.

        Defaults to dtype_str, but backends may override for special handling.
        """
        return self.dtype_str(self.tile_index_dtype(index_dtype))

    def uint64_expr(self, value: str) -> str:
        """Use an unsigned 64-bit arithmetic value for range counts and coordinates."""
        return self.cast_expr(value, self.dtype_str(torch.uint64))

    def bounded_uint64_grid_expr(self, value: str) -> str:
        """Render a grid coordinate proved to fit the signed index domain."""
        return value

    def unbounded_uint64_grid_expr(self, name: str, value: str) -> str:
        raise exc.InvalidConfig(
            f"{self.name} cannot represent an unbounded UInt64 grid coordinate"
        )

    def program_id_expr(self, dim: int, *, index_dtype: str) -> str:
        """Expression reading the program id of grid axis ``dim`` as ``index_dtype``."""
        raise exc.BackendUnsupported(self.name, "program IDs")

    def flat_tile_coordinate_expr(
        self, expr: str, count: int | None, *, index_dtype: str
    ) -> str:
        """The tile coordinate a block runs, given ``expr``, its linear
        coordinate along a grid axis of ``count`` tiles (``None`` when the
        count is not static).  A backend may run a static axis in another
        order (a bijection of the axis); the default is the linear one."""
        return expr

    def cdiv_expr(self, numel: str, block_size: str, *, is_device: bool) -> str:
        """Ceil-division of ``numel`` by ``block_size`` as an expression;
        ``is_device`` says whether it renders in the kernel or the host wrapper."""
        return f"(({numel}) + ({block_size}) - 1) // ({block_size})"

    def cast_expr(self, expr_str: str, dtype_str: str) -> str:
        """Generate a backend-specific type cast expression."""
        raise exc.BackendUnsupported(self.name, "cast")

    def sympy_printer_expr(self, expr: sympy.Expr) -> str:
        """Render a SymPy expression for this backend's device code."""
        from .triton.printer import texpr

        return texpr(expr)

    @property
    def double_tunable_math(self) -> bool:
        """Whether mixed scalar tunable arithmetic and its joins use fp64."""
        return False

    # Backends without int64 keep runtime roundings floating on device.
    host_tunable_roundings_as_float: bool = False

    @property
    def host_tunable_math(self) -> bool:
        """Evaluate uniform tunable expressions ahead of an fp32 launch."""
        return False

    @property
    def integer_quotient_truncates(self) -> bool:
        """Whether ``a // b`` of two integer scalars in this backend's device
        code rounds toward zero where Python floors: the two differ for a
        negative quotient that is no integer (``-3 // 2`` is -1 and not
        -2).  Triton's does; the CuTe DSL's floors."""
        return False

    @property
    def _lift_host_division(self) -> bool:
        """Compute integer / and floating // in the Python wrapper."""
        return False

    @property
    def _checks_scalar_errors(self) -> bool:
        """Whether a compile-time flag can guard a device precondition."""
        return False

    def _scalar_error_check(self, fn: DeviceFunction, failure: str) -> str | None:
        """Device statement reporting a failed scalar operation at its read."""
        if not self._checks_scalar_errors:
            return None
        failed = fn.new_var("scalar_failed")
        fn.constexpr_arg(failed, failure)
        error = self.device_error_stmt("invalid scalar arithmetic")
        return f"if {failed}:\n    {error}"

    @property
    def _scalar_integer_range(self) -> tuple[int, int]:
        """The launcher's inclusive lower and exclusive upper integer bounds."""
        return -(2**63), 2**63

    @property
    def _rounds_scalars_on_host(self) -> bool:
        """Round host scalars in Python when device math lacks the operation."""
        return False

    def _device_scalar_rounding(self, *, rounded: str, operand: str) -> str:
        """Integer rounding for device-only operands without libdevice."""
        raise exc.BackendUnsupported(self.name, f"scalar {rounded}")

    @property
    def rounds_floats_as_floats(self) -> bool:
        """Whether ``float_rounding_expr`` has a text.  Where it has none,
        a float takes the integer that ``sympy_printer_expr`` prints for the
        rounding of a float scalar."""
        return False

    def float_rounding_expr(self, rounding: str, operand: str) -> str:
        """Device text for the floor, the ceiling, the truncation or the
        nearest integer (``rounding``: ``floor``, ``ceil``, ``trunc``,
        ``round``, a half to the even neighbour) of ``operand``, the text of
        a float scalar expression, as a float: what a float takes for
        ``math.floor(s)``, where an integer in between would not hold a
        whole float from 2**63 (``host_function.float_rounding``).  A zero
        is +0.0, as the float of Python's integer 0 is.  Only on a backend
        with ``rounds_floats_as_floats``."""
        raise exc.BackendUnsupported(self.name, "the rounding of a float as a float")

    @property
    def range_requires_python_int(self) -> bool:
        """Whether range bounds must be plain Python ints (not traced values).

        When True, the codegen will skip dtype casts on range end/step
        expressions so that ``range()`` receives concrete Python integers
        instead of backend-traced values.
        """
        return False

    def range_str(
        self,
        begin: str | None,
        end: str,
        step: str | None,
    ) -> str | None:
        """Generate a backend-specific range expression, or None to use the default."""
        return None

    def validate_root_loop_bound(self, value: torch.Tensor) -> None:
        """Validate a tensor bound that the count of a root loop's grid reads."""
        return None

    def device_error_stmt(self, message: str) -> str:
        raise exc.BackendUnsupported(self.name, "checking a device precondition")

    def double_from_bits(self, bits: str) -> str:
        """Read a Python double transported as a signed int64."""
        raise exc.BackendUnsupported(self.name, "reading an fp64 scale")

    def persistent_range_str(
        self, begin: str, end: str, step: str | None
    ) -> str | None:
        """A device range which preserves a possibly wide persistent PID bound."""
        return None

    def pid_extent_expr(self, expr: str, dtype: str) -> str:
        """Render a tile extent in its scheduling type before ceiling division."""
        return self.cast_expr(expr, dtype)

    def flat_pid_count_expr(self, count: str) -> str:
        """A flat launch's run-time tile count along one axis, which divides
        and takes the remainder of the launch's program id."""
        return count

    def wide_cumulative_program_ids(self, counts: list[str], *, blocked: bool) -> bool:
        """Whether these device scheduling offsets need independent Int64 arithmetic."""
        return False

    def persistent_program_loop(
        self, loop: ast.For, device_function: DeviceFunction
    ) -> ast.For:
        """Lower a generated positive-stride loop over logical programs."""
        return loop

    def program_id_range_str(
        self, begin: str | None, end: str, step: str | None
    ) -> str | None:
        """Range of logical programs in a persistent launch, in index units."""
        return self.range_str(begin, end, step)

    def arange_expr(
        self,
        offsets_var: str,
        lid: str,
        block_size_var: str,
        dtype: str,
        *,
        axis: int = 0,
    ) -> str:
        """Generate a backend-specific arange expression for loop offsets."""
        raise exc.BackendUnsupported(self.name, "arange")

    def grid_index_expr(
        self, offset_var: str, block_size_var: str, dtype: str, *, axis: int
    ) -> str:
        """Generate backend-specific grid index expression from an offset."""
        raise exc.BackendUnsupported(self.name, "grid index")

    def leading_virtual_pid_axis(
        self, device_function: DeviceFunction, block_ids: Sequence[int]
    ) -> tuple[str, int] | None:
        """A PID axis the backend runs ahead of a root grid's own axes, as
        ``(pid variable, extent)``, or None. It has no block size, offset or
        index of its own: the backend's codegen reads its pid variable."""
        return None

    def loop_index_expr(
        self, offset_var: str, block_size_var: str, dtype: str, *, axis: int
    ) -> str:
        """Generate backend-specific device-loop index expression from an offset."""
        raise exc.BackendUnsupported(self.name, "loop index")

    def scalar_load_expr(self, tensor_name: str, index_expr: str | None = None) -> str:
        """Load scalar value from a tensor argument."""
        raise exc.BackendUnsupported(self.name, "scalar load")

    def scalar_tensor_index_expr(self, tensor_name: str) -> str:
        """Read a rank-zero tensor argument at a memory indexing operation."""
        return self.scalar_load_expr(tensor_name)

    def ast_to_dtype_expr(self, expr_str: str, dtype_str: str) -> str:
        """Generate dtype conversion expression for AST values."""
        return self.cast_expr(expr_str, dtype_str)

    def thread_in_tile_mask_expr(
        self, block_size_var: str, *, axis: int = 0
    ) -> str | None:
        """Optional per-thread mask restricting active threads to tile width."""
        return None

    # -- reduction lowering ----------------------------------------------------

    def max_reduction_threads(self) -> int | None:
        """Maximum threads for a single warp-level reduction, or None if unlimited."""
        return None

    def max_reduction_loop(self) -> int | None:
        """Maximum user-visible loop chunk for a rolled reduction."""
        return self.max_reduction_threads()

    def rolls_topk(self) -> bool:
        """Whether this backend's ``torch.topk`` lowering carries a selection
        across the chunks of a rolled reduction loop over the selected dim
        and merges it after the loop, so ``ReductionRoller`` may roll that
        dim like a reduction's.  Without it the dim stays persistent."""
        return False

    def gives_rolled_stores_loops(self) -> bool:
        """Whether a store or an atomic along a rolled dim that reads nothing along it
        gets a loop over the dim (``ReductionRoller.is_follower``).  Not where the code
        is that of one thread: a value from outside the loop has no chunk there."""
        return False

    def runs_rolled_stores_by_lane(self) -> bool:
        """Whether such a store or atomic runs behind the loop instead, in a loop over
        the lanes of each thread.  That covers the row for a plain store only
        (``ReductionRoller.follower_refusal``)."""
        return False

    def loads_slices_fast(self, dtype: torch.dtype, columns: int) -> bool:
        """Whether a kernel that sums over a whole rdim, and so loads slices
        ``x[:, tile_x]`` of rows of ``columns`` elements, is about as fast there as
        one that loads ``x`` in flat tiles, for an ``x`` whose storage starts at a
        multiple of 16 bytes.  helion.inductor computes what such a sum reads, and
        updates a tensor in place, in the kernel of the sum only where this holds for
        all tensors (``choices.joins_whole_sum``).

        The default is no.  Triton can load slices as fast.  But its search starts
        from tiles of a few columns that hold all rows, and after a quick one the
        kernel that also computed what it sums was more than 5% slower than the two in
        23 of 204 cases, 0.67x at worst (GB300).

        ``inductor_rules_key`` covers the code of an override.
        """
        return False

    def prefers_persistent_padded_reduction(
        self, extent: int, *, masked: bool, late_reads: int = 0, run: int = 0
    ) -> bool:
        """Whether a persistent reduction over ``extent`` static elements runs
        faster as one block than as a loop on this backend: a tensor factory's
        reduction dim, padded to a power of two (a reduction dim of its own,
        which ``Config.reduction_loops`` can roll) or a power of two already
        (its own dim, one block whatever the config).  ``masked`` says
        whether the kernel has masked parts (a cat's, a pad's), ``late_reads``
        how many tensors it reads along the reduction dim only after its
        reductions (a residual added to the normalized output;
        ``HelionScheduling.late_reads``), and ``run`` the length of the
        reduction dim's contiguous runs in memory (the HW of an NCHW
        BatchNorm's N runs; ``extent`` for a contiguous reduction dim; 0 where
        it is unknown, as for a strided one).  helion.inductor emits such a
        reduction dim as one block only where this holds
        (``HelionScheduling.rolls_factory_rdim``).

        The default, for a backend that has not measured a bound of its own:
        one padded block of at most 2048 elements, and a loop for a kernel
        with masked parts, whatever the kernel reads late and in what runs,
        and for a power of two, which could not roll.
        """
        return (
            not masked
            and extent & (extent - 1) != 0
            and next_power_of_2(extent) <= 2048
        )

    def default_reduction_loop(self, size_hint: int, max_threads: int) -> int:
        """Loop chunk for a reduction wider than ``max_threads`` that no
        ``reduction_loops`` config entry sizes (``TileStrategyDispatch``).

        Tile-level backends roll it at the thread cap; a thread-level backend
        may cover a wider chunk per trip (more live lanes or per-thread lanes).
        """
        return max_threads

    def adjust_reduction_thread_count(
        self, requested: int, existing_strategies: list[TileStrategy]
    ) -> int:
        """Adjust reduction thread count to fit within hardware thread limits.

        Tile-level backends return the count unchanged. Thread-level backends
        (e.g., CuTe) override this to cap against the per-block thread budget
        shared across all tiled dimensions.
        """
        return requested

    def reduction_block_size_is_inlined_constexpr(self) -> bool:
        """Whether the reduction-loop block size is inlined as a module-level
        literal instead of a constexpr kernel param.

        FlyDSL's scf.for step must be a value produced inside the loop, not an
        external constexpr param, so it inlines the block size as a literal.
        Other backends return False and use a constexpr kernel param.
        """
        return False

    def create_synthetic_reduction_lanes(
        self,
        thread_count: int,
        size_hint: int,
    ) -> int | None:
        """Determine if a synthetic lane loop is needed for a persistent reduction.

        Returns the lane extent when lanes are needed, or None if not.
        Tile-level backends never need lanes. Thread-level backends
        (e.g., CuTe) override this to create lanes when the padded
        reduction size exceeds the thread count.
        """
        return None

    def grid_barrier_scratch_words(self, config: Config, joins: int) -> int:
        """Number of private uint32 words to zero for a local phase pipeline."""
        return 1

    @property
    def walks_wide_persistent_reductions(self) -> bool:
        """Whether a persistent reduction wider than the reduction threads
        (``max_reduction_threads``) walks the rest of its extent in a lane
        loop on the threads it gets, so that a ``reduction_loops`` entry of
        None that ``Settings.autotune_config_overrides`` gives a reduction
        that wide can hold (``ConfigSpec.mark_override_persistent_reductions``).
        Without it such a reduction would cover only its threads' share of
        the extent, so the thread budget rolls it into chunks, the override
        notwithstanding.  A backend with it may still refuse a lane walk it
        cannot lower (BackendUnsupported); a config it refuses so renders
        with the reduction rolled as before
        (``BoundKernel.render_rolled_fallback``, which rolls a refused row
        the backend holds wide in registers too,
        ``BackendSearchSurface.keeps_wide_persistent_reduction``).  A
        backend without a thread budget covers any persistent extent and
        never asks."""
        return False

    def grid_barrier_stmt(self, sem_arg: str) -> str | None:
        """Statement emitted between persistent phases, if supported."""
        raise exc.BackendUnsupported(self.name, "hl.barrier()")

    def reduction_axis_first(self) -> bool:
        """Whether reduction strategies should occupy the first (lowest) thread axes."""
        return False

    def supports_lane_loop_reductions(self) -> bool:
        """Whether reductions may be carried by a tile strategy's lane loop."""
        return False

    def rolls_user_reduction(self, device_ir: DeviceIR, node: torch.fx.Node) -> bool:
        """Whether a reduction loop can fold the ``hl.reduce`` node ``node``
        chunk by chunk: each lane keeps its own accumulators, which the
        user's combine function joins after the loop.  Otherwise the dim it
        reduces stays persistent."""
        return False

    def tells_equal_slices_apart(self) -> bool:
        """Whether a value may have whole slices of one size along two of its axes, one
        from each operand, as ``x[:, :] @ y[:, :]`` has where ``y`` has as many columns as
        ``x`` has rows.  Where it may not, ``helion.experimental.backward`` gives the
        slices of the products that it writes other sizes."""
        return True

    def numeric_pointwise_operand(
        self,
        value: ast.AST,
        operand: torch.dtype,
        op: object,
        device_function: DeviceFunction,
    ) -> ast.AST:
        """The scalar tensor value consumed by a pointwise operator."""
        return value

    def numeric_reduction_operand(
        self, name: str, dtype: torch.dtype, device_function: DeviceFunction
    ) -> str:
        """Materialize the numeric value consumed by a reduction."""
        return name

    def validate_reduction_input(
        self, state: CodegenState, block_index: int, value: torch.Tensor, dim: int
    ) -> None:
        """Validate a value before lowering its reduction ``state.fx_node`` over ``dim``,
        for which the block ``block_index`` was found."""
        return None

    def force_tile_mask(self) -> bool:
        """Whether tile strategies must emit explicit masks for all tiles."""
        return False

    def launches_surplus_tile_threads(self) -> bool:
        """Whether an axis may be launched wider than the tile it indexes."""
        return False

    def elides_tile_masks_by_loop_bounds(self) -> bool:
        """Whether a device loop's tile mask may go when the arithmetic that
        computes its bounds proves the extent a multiple of the block
        (``loop_bounds.whole_tile_loops``: ``begin = idx * 128`` and ``end =
        min(begin + 128, N)`` with a 128-divisible ``N``), as well as when the
        extent is a static multiple.  The mask is all true either way; the
        other rules for dropping it (``force_tile_mask``,
        ``allows_elided_tile_mask``) still apply."""
        return False

    # -- reference execution ---------------------------------------------------

    def reference_override(
        self, function: object, args: tuple[object, ...]
    ) -> tuple[bool, object]:
        """Optional backend semantic policy for a public operation's reference."""
        return False, None

    def validate_implicit_rng_reference(self) -> None:
        """Validate implicit RNG support under the selected semantic policy."""
        return None

    # -- autotune search surface -----------------------------------------------

    def config_spec_extension(self) -> BackendSearchSurface:
        """The backend's contribution to ``ConfigSpec``'s autotune search surface.

        Stateless: ``ConfigSpec`` stores the object once per spec and calls it
        at the fixed positions of its field table and ``normalize`` pipeline
        (see ``helion/autotuner/search_surface.py``).  The default is the
        shared no-op surface, which adds nothing beyond
        :meth:`tunable_fragments`.
        """
        from ..autotuner.search_surface import EMPTY_SEARCH_SURFACE

        return EMPTY_SEARCH_SURFACE

    def supports_config_key(self, key: str) -> bool:
        """Whether configs for this backend may carry ``key``.

        Two-set rule: a key is accepted when the backend's own search surface
        declares it, or when no backend declares it as specific (so the
        generic keys stay portable across backends).
        """
        from ..autotuner.config_spec import backend_specific_keys

        return (
            self.config_spec_extension().supports_key(key)
            or key not in backend_specific_keys()
        )

    def default_num_sm_multiplier(self) -> int:
        """``num_sm_multiplier`` of a persistent config that names none, and
        the value the autotuner's search starts persistent launches from."""
        from ..autotuner.config_spec import DEFAULT_NUM_SM_MULTIPLIER

        return DEFAULT_NUM_SM_MULTIPLIER

    def cross_loop_pipelines(self) -> tuple[str, ...]:
        """``cross_loop_pipeline`` values this backend can lower.

        Consulted only when the backend supports the ``cross_loop_pipeline``
        config key.
        """
        from ..autotuner.config_spec import VALID_CROSS_LOOP_PIPELINES

        return VALID_CROSS_LOOP_PIPELINES

    def tmem_prefetch_candidates(self, device_ir: DeviceIR) -> list[list[int]]:
        """The block ids of each K loop ``cross_loop_tmem_prefetch`` may stream
        into tensor memory (one config entry each), from the device IR and its
        tile dependency graph.

        Consulted only when the backend supports the
        ``cross_loop_tmem_prefetch`` config key.
        """
        return []

    def prefetch_box_possible(
        self, tensor: torch.Tensor, index: Sequence[object], has_extra_mask: bool
    ) -> bool:
        """Whether ``hl.prefetch(tensor, index)`` lowers to TMA box prefetches
        from a host-built tensor map under some config (``prefetch_indexing``
        "tensor_descriptor"): the bound kernel then keys the base's alignment."""
        return False

    # -- indexing, fake tensors and block-size constraints ---------------------

    def supports_block_ptr_indexing(self) -> bool:
        """Whether ``indexing="block_ptr"`` is a valid config value for this backend."""
        return True

    def host_tensor_descriptors(self, config: Config) -> bool:
        """Whether ``config``'s tensor descriptors are built on the host."""
        return config.host_tensor_descriptors

    def range_warp_specializes(self, config: Config) -> list[bool | None]:
        """The loops whose warp specialization ``config`` asks the compiler for."""
        return config.range_warp_specializes

    def loop_pipeline_stages(
        self, config: Config, block_id: int, stages: int, *, program_ids: bool = False
    ) -> int:
        """The pipeline stages of the device loop over ``block_id``, which
        ``config`` pipelines ``stages`` deep (its ``range_num_stages``, else
        the kernel's ``num_stages``).  Asked only for a loop that can take a
        per-loop option (``TileStrategy.takes_loop_num_stages``).  With
        ``program_ids`` the loop is a persistent kernel's ``tl.range`` over
        its program ids, which takes the option of the root's first grid
        block (``TileStrategy.get_range_call_str``)."""
        return stages

    def kernel_num_stages(self, config: Config) -> int:
        """The kernel's ``num_stages`` launch option, which the device loops
        without an option of their own run at."""
        return config.num_stages

    def descriptor_call(self, method: str, desc: str, args: str) -> str:
        """A tensor descriptor's ``load`` / ``store`` in generated code."""
        return f"{desc}.{method}({args})"

    def codegen_node(self, interp: GraphInterpreter, node: torch.fx.Node) -> object:
        """This backend's own lowering of ``node``, or NotImplemented (its
        ``Lowering``'s)."""
        return NotImplemented

    # Generated-code helper functions with no side effects: dead-code
    # elimination may drop a scalar assignment whose value only calls them
    # (``generate_ast._is_pure_scalar_expr``).
    pure_scalar_helpers: frozenset[str] = frozenset()

    def process_fake_tensor_load(
        self,
        tensor: torch.Tensor,
        index: list[object],
    ) -> None:
        """Called during `type_propagation` when processing a `load` memory op on fake tensors"""
        return

    def normalize_input_fake_tensor(self, tensor: torch.Tensor) -> torch.Tensor:
        """Return the tensor metadata used while tracing a kernel input."""
        return tensor

    def fake_subscript_shape(
        self,
        tensor: torch.Tensor,
        index: list[object],
    ) -> list[int | torch.SymInt]:
        """Validate a kernel-tensor subscript and return its fake output shape.

        All backends support shape-only ``None`` and full-slice indexing.
        Backends that implement narrowing override this method so unsupported
        indexing cannot reach backend codegen that assumes shape-only views.
        """
        if _validate_subscript_indices(index):
            raise exc.BackendUnsupported(
                self.name, "narrowing kernel-tensor subscripts"
            )

        input_size = collections.deque(tensor.size())
        output_size: list[int | torch.SymInt] = []
        for value in index:
            if value is None:
                output_size.append(1)
            elif is_full_slice(value):
                output_size.append(input_size.popleft())
            else:
                raise exc.InvalidIndexingType(repr(value))
        assert len(input_size) == 0
        return output_size

    def adjust_block_size_constraints(
        self,
        block_specs: list[object],
        ndim: int,
        block_sizes: list[object] | None = None,
        kernel_tensor_sizes: dict[tuple[object, ...], int] | None = None,
        min_element_bits: int = 32,
    ) -> None:
        """Adjust block-size min/max constraints for backend-specific alignment.

        Called after all block-size specs have been created.  ``block_specs``
        is a list of ``BlockSizeSpec`` objects (one per tiled dimension).
        ``ndim`` is the total number of tiled dimensions.
        ``block_sizes``, ``kernel_tensor_sizes``, and ``min_element_bits``
        provide additional context for backends that need physical tensor
        dimension info.

        The default does nothing.  Backends with alignment requirements
        (e.g., Pallas/TPU) override this to enforce minimums.
        """
        return

    # -- autotuner: fragments, seeds, benchmarking, compile cache --------------

    def tunable_fragments(self) -> dict[str, ConfigSpecFragment]:
        """Extra ``ConfigSpec`` fragments (config key -> fragment) this backend
        adds to every kernel's search space; ``{}`` for none."""
        return {}

    def default_final_selection_regime(self) -> str | None:
        """The regime the autotuner's final selection times finalists in
        when neither ``HELION_AUTOTUNE_L2_FLUSH`` nor
        ``HELION_AUTOTUNE_FINAL_L2_FLUSH`` names one (see
        ``final_selection_l2_flush_mode``); a per-call flushed one (``call``
        or ``kernel``) also times a warm selection's cold tie-break column
        (``final_selection_second_regime``). ``None`` keeps the search's
        regime and a ``call`` column. ``kernel`` (the CUDA activity trace)
        stands for the searches that time their candidates from the trace
        (``autotune_short_kernel_below_us``): one that kept the event timer
        because its kernel is long against an event step ranks its
        finalists per call between CUDA events, read by the central mean
        of a window (``PopulationBasedSearch._events_rank_finalists``)."""
        return None

    def autotuner_heuristics(self) -> tuple[AutotunerHeuristicType, ...]:
        """The compiler-seed heuristics this backend plants, in ranked order.

        The order is part of a seed list's identity (prefix contracts, the
        promoted default and the autotune cache fingerprint depend on it).
        ``()`` means the backend plants no compiler seeds.
        """
        return ()

    @property
    def defers_compiler_seeds(self) -> bool:
        """Whether ranking this backend's compiler seeds writes nothing but the
        config spec's seed fields, so that a binding may rank them only when a
        default config or a search asks (``deferred_seed_heuristics``)."""
        return False

    def seed_fact_heuristics(self) -> tuple[AutotunerHeuristicType, ...]:
        """Heuristics outside :meth:`autotuner_heuristics` that own cache facts.

        :meth:`postprocess_seed_configs` may append seeds from heuristics kept
        out of the ranked tuple on purpose; naming them here lets a fired one
        still contribute its ``CACHE_SPECIALIZATION_FACTS``.
        """
        return ()

    def register_seed_facts(
        self, env: CompileEnvironment, device_ir: DeviceIR
    ) -> frozenset[CompilerHeuristicSpecializationFact]:
        """Register backend-wide correctness facts before any seed is built.

        Runs next to every heuristic's ``register_facts``, also when autotuner
        heuristics are disabled. Returns the runtime facts the registration
        depends on (see ``AutotunerHeuristic.register_facts``).
        """
        return frozenset()

    def postprocess_seed_configs(
        self, env: CompileEnvironment, device_ir: DeviceIR, configs: list[Config]
    ) -> list[Config]:
        """Rewrite the deduplicated compiler seed list after every heuristic ran.

        Backends append carriers and derived seeds here; the order they return
        is kept (only exact duplicates are folded afterwards). The list and
        the promoted default are final when the hook returns, so it is also
        where a backend names the seeds a search times first
        (``ConfigSpec.autotuner_lead_seeds``).
        """
        return configs

    def register_coverage_groups(
        self, env: CompileEnvironment, device_ir: DeviceIR
    ) -> None:
        """Declare compiler coverage groups once every ordinary field is final."""
        return

    def get_do_bench(self) -> Callable[..., float | tuple[float, ...]] | None:
        """Return the benchmarking function for this backend.

        The default returns ``None`` which causes the autotuner to use the
        module-level ``do_bench`` (patchable by tests).  Backends that need
        a different timing mechanism (e.g., Pallas/TPU) should override
        this to return their own function.
        """
        return None

    def prefers_wall_clock_bench(self) -> bool:
        """Whether the subprocess benchmark worker times with the wall clock
        when this backend's ``get_do_bench`` returns the generic
        ``do_bench_generic`` (``benchmark_provider._subprocess_benchmark_uses_wall_clock``).
        A backend that keeps the default ``get_do_bench`` (``None``) is timed
        with device events and is never asked."""
        return False

    def llm_prompt_profile(self) -> LlmPromptProfile:
        """The backend-specific prose of the LLM autotuner's prompts
        (``helion.autotuner.llm``): the default names the backend and
        describes the Triton-style config space."""
        from ..autotuner.llm.profile import LlmPromptProfile

        return LlmPromptProfile(self.name)

    def final_rebenchmark_top_k(self) -> int | None:
        """How many finalists the autotuner's final rebenchmark verifies, or
        ``None`` for the autotuner's default (``base_search``)."""
        return None

    def final_rebenchmark_isolated(self) -> bool:
        """Whether the final rebenchmark times each finalist in its own steady
        window by default rather than interleaved with its rivals."""
        return False

    def final_selection_seed_spread(self) -> float | None:
        """The factor (at least 1) of the search's best reading within which
        a pinned compiler seed is shortlisted for the autotuner's final
        selection, or ``None`` to shortlist every pinned seed.

        A pinned seed reaches the final selection whatever the search read
        for it, so that one noisy reading cannot drop a seed that is a few
        percent ahead, and every shortlisted config costs a screen window of
        about a second. A backend whose heuristics plant many seeds returns
        a factor: the seeds the search read beyond it lose that place
        (``PopulationBasedSearch._shortlisted_pinned``, which keeps the best
        few seeds whatever they read and every config pinned for another
        reason: the user's seed configs, a caller's best-available seeds,
        the autotuning reference config)."""
        return None

    def autotune_path_restart_rounds(self) -> int:
        """How many more rounds of search paths a surrogate pattern search
        starts once every path has ended with generations left
        (``LFBOPatternSearch._path_restart_pool``): each round gives the
        next ``copies`` best members of the first population that got no
        path one of their own.  0 keeps the search to the paths it starts
        with.

        The rounds stay inside ``max_generations``.  Each costs the
        generations its paths live for: where a search's first paths end at
        generation 2 to 10 of 20, one more round is 3 to 8 generations
        (``CuteBackend.autotune_path_restart_rounds`` has what two rounds
        gained and cost there)."""
        return 0

    def probe_long_autotune_kernels(self, config_spec: ConfigSpec) -> bool:
        """Whether candidate timing should first probe for a long-running kernel.

        The probe avoids repeatedly executing a candidate whose first measured
        call already exceeds the benchmark's warmup and measurement windows.
        """
        return False

    def autotune_short_kernel_below_us(self, config_spec: ConfigSpec) -> float | None:
        """Opt the autotuner's search into resolving short kernels.

        The search times a candidate with a CUDA event pair around one
        flushed launch, which reads in the event clock's steps (about 2 us
        on a B200) and includes the launch latency, so configs of a kernel
        of a few tens of microseconds read alike. A population search that
        reads an initial population (the pattern, LFBO and
        differential-evolution searches; not the LLM-guided search, which
        times every batch as it comes and keeps the event timer) and whose
        initial population's best config reads below the returned number of
        microseconds reads that population once more and times every later
        candidate in the benchmark worker from the CUDA activity trace
        instead, as ``default_final_selection_regime``'s ``kernel`` does for
        finalists (``PopulationBasedSearch._settle_candidate_timer``), and
        its pattern search paths count a step smaller than the repeatability
        of those readings as a tie (``PatternSearch._reading_tolerance``), as
        the early stop of a differential-evolution search counts such a move
        of its best reading as no improvement
        (``DifferentialEvolutionSearch._stop_tolerance``). A search
        that times its candidates in its own process (no benchmark worker,
        where alone the trace is read) moves to batched CUDA graph replays
        in the same way and with the same ties, and its bound is the
        returned number or one replay batch of kernel time
        (``benchmarking.SEARCH_REPLAY_BATCH_US``), whichever is larger
        (``PopulationBasedSearch._settle_on_graph_replays``). A
        search whose best initial reading is at or above its bound (unless
        it is behind a benchmark prelude,
        ``helion.autotuner.benchmark_prelude``, where it moves to the trace
        whatever that reading), and every search with ``None``, keeps the
        event timer and the fixed ``min_improvement_delta``. A backend
        answers ``None`` for a search
        that re-times its members with another timer than the benchmark
        worker's (CuTe: the flash search, whose terminal refinement compares
        members by mirrored wall-clock sweeps in this process).
        """
        return None

    def separate_loops(self, bound_kernel: BoundKernel[Any]) -> SeparateLoops | None:
        """The top-level loops of ``bound_kernel`` as kernels of their own, where a
        config can launch each of them alone: a search then tunes each of them alone
        (``LoopSearch``).  ``None`` where its loops share a launch."""
        return None

    def default_autotuner(
        self, bound_kernel: BoundKernel[Any]
    ) -> tuple[str, Mapping[str, object]] | None:
        """The search that ``default_autotuner_fn`` runs for ``bound_kernel``
        where the user names none (``HELION_AUTOTUNER`` unset or blank), by
        its name in ``helion.autotuner.search_algorithms``, and the
        constructor arguments that stand in for the effort profile's;
        ``None`` for LFBOTreeSearch with the profile's.

        What the user says about the search wins over the answer. A search
        named with ``HELION_AUTOTUNER`` is built from the effort profile as
        on any backend, and this hook is not asked. Where it is, the
        caller's keyword arguments and the settings that name a constructor
        argument (``autotune_max_generations`` among them; listed by
        ``_default_search_arguments_named`` in ``helion.runtime.settings``)
        replace the answer's, and a kernel keeps LFBOTreeSearch with the
        profile's arguments when either names a constructor argument that
        the answer's search does not take: until a backend answered, such
        an argument was LFBOTreeSearch's. So does a kernel for which either
        asks for finishing rounds (a positive ``finishing_rounds``) where
        the answer's search takes that argument and runs none
        (``BaseSearch.runs_finishing_rounds``).

        A backend answers for the kernels its search has been run for, and
        ``None`` for the others, which keep LFBOTreeSearch: CuTe for the
        kernel of a ``torch.distributed`` process group, and for a kernel
        that another kernel of its sequence runs right behind
        (``benchmark_prelude.followed_in_sequence``, a mark of the context
        the hook is asked in, which is the search's).
        """
        return None

    def get_interleaved_bench(
        self,
    ) -> Callable[..., list[float]] | None:
        """Return the interleaved benchmarking function for this backend.

        The default returns ``None`` which causes the autotuner to use the
        module-level ``interleaved_bench``.  Backends without Triton event
        timing should override.
        """
        return None

    @classmethod
    def finalist_preference(cls, config: Config, source: Callable[[], str]) -> int:
        """Rank of ``config`` among the autotuner's finalists it cannot tell
        apart (``BaseSearch._prefer_backend_preference_within_tolerance``):
        lower wins, equal ranks keep the faster config.  For what a config
        costs or saves outside the kernel's own isolated timing; the default
        prefers nothing.  ``source`` gives the finalist's generated module on
        demand, the one that the search timed or else a new render (the
        rendered kernel, not the config's keys, says which lowering a config
        took).  A class method: the search reaches it
        through the backend's registered name (``Settings.backend``), without
        an instance.
        """
        return 0

    @classmethod
    def default_defends_final_selection(cls) -> bool:
        """Whether the kernel of a promoted compiler default runs the rounds
        of the autotuner's final selection (``PopulationBasedSearch.
        _run_final_selection``) whatever it screens, as the incumbent and
        the best pinned seed do, where it is a live finalist.

        The promoted default (``ConfigSpec.compiler_default_config``) is the
        config a kernel runs without autotuning. A search that pins its
        seeds (pattern search, LFBO, a best-available population) has it as
        one pinned seed among many, and only the best pinned seed by a
        single screen window goes on to the rounds: a search whose default
        is cut there never compares its pick with what the kernel would
        have run untuned, and can return a config a step of the screen's
        resolution slower. With this hook the best-ranked live finalist
        that stands for the default's kernel is timed in the rounds, one
        finalist more at most, and the selection then read at least as fast
        as the code the kernel runs untuned in the same interleaved windows
        (up to the documented pinned and backend preference tolerances). A
        win returns the config that finalist is listed under, or a simpler
        config with the same generated source where the search simplifies
        its selection (``simplified_selected_config``).

        The search has the rule
        (``PopulationBasedSearch._stands_for_defending_default``): which
        finalist stands for the default's kernel, by its generated source
        or by its config, and the defaults the rule does not reach (one
        whose kernel is no live finalist, one the search never compiled).

        By default a promoted default has no such standing. A class method:
        the search reaches it through the config spec's backend
        (``PopulationBasedSearch._default_defends_final_selection``), while
        it reaches ``finalist_preference`` through the backend's registered
        name in ``Settings.backend``.
        """
        return False

    @classmethod
    def names_releasing_twins(cls, config_spec: ConfigSpec) -> bool:
        """Whether ``releasing_twin`` can name a twin for a config of
        ``config_spec`` (the default: never): the autotuner's final-selection
        budget counts one more finalist for a followed kernel where it can
        (``PopulationBasedSearch._twin_survivors``)."""
        return False

    @classmethod
    def releasing_twin(cls, config: Config, config_spec: ConfigSpec) -> Config | None:
        """The twin of ``config`` that releases the kernel's successor in its
        call sequence early, where ``config`` does not and the search can
        set it; ``None`` otherwise (the default: no such knob).  A kernel
        another kernel of its sequence runs right behind times it in its
        final selection beside its fastest finalist
        (``PopulationBasedSearch._releasing_twins``), so that the
        preference band (``finalist_preference``) has the twin to choose.
        A class method, reached like ``finalist_preference``.
        """
        return None

    def get_paired_device_micros_bench(
        self,
    ) -> Callable[..., list[tuple[float, float]]] | None:
        """Paired device-µs bench for the autotune final-pick re-rank, or None.

        Backends that can cheaply report per-call on-device µs override this to
        return a callable ``fn(candidates, reference, *, desc) ->
        list[(candidate_device_micros, paired_delta_micros)]``. The default returns None,
        leaving final-pick on its wall-clock rebench.
        """
        return None

    def supports_precompile(self) -> bool:
        """Whether this backend supports subprocess precompilation.

        Triton backends use fork/spawn to precompile kernels and detect hangs.
        Other backends (Pallas, CuTe) may not need or support this.
        """
        return True

    def supports_parallel_render(self) -> bool:
        """Whether autotune candidates may be rendered in forked workers.

        Code generation for such a backend is a function of the bound
        kernel's state and the config whose only CUDA reads are the device
        facts ``helion.autotuner.render_pool.CudaDeviceFacts`` captures, so a
        child forked from the autotuning process renders the source the
        parent would at that moment, without touching the driver. A backend
        without a precompile pool renders each streamed config ahead of its
        turn; one with a pool renders the batch ahead of the parent's load,
        which is otherwise the serial step before the precompiles. See
        :mod:`helion.autotuner.render_pool`.
        """
        return False

    def setup_compile_cache_dir(self, device_index: int) -> None:
        """Point the backend's on-disk compile cache at Helion's cache root.

        Called from :meth:`BoundKernel.compile_config` before compilation.
        Backends that use a per-device on-disk cache of compiled artifacts
        (Triton, CuTe) override this to set the relevant environment variable
        (respecting any user override).  The default is a no-op.
        """
        return None

    def make_ephemeral_cache(
        self,
    ) -> contextlib.AbstractContextManager[None] | None:
        """Return a context manager that redirects the on-disk compile cache
        to a throwaway directory during autotuning, or ``None`` when the
        backend has no ephemeral-cache behavior.

        Autotuning compiles many candidate configs; without this they would
        pollute the persistent cache.  The winning config's artifact is
        restored into the real cache afterward (see
        :meth:`finalize_ephemeral_cache`).
        """
        return None

    @staticmethod
    def keep_compile_cache_requested() -> bool:
        """Whether the user asked to keep every candidate's compile-cache
        artifact during autotuning (i.e. disable the ephemeral cache).

        ``HELION_KEEP_CACHE`` is the backend-agnostic control, matching the
        rest of the ``HELION_*CACHE*`` env-var family.
        """
        return os.environ.get("HELION_KEEP_CACHE", "") == "1"

    def finalize_ephemeral_cache(
        self, bound_kernel: BoundKernel[Any], config: Config
    ) -> None:
        """Post-autotune cleanup after running inside an ephemeral cache.

        Restores the winning config's artifact into the real (persistent)
        cache: CuTe re-persists the in-memory compiled module directly;
        Triton evicts the in-memory artifact so the next call recompiles
        into the real cache.  No-op by default.
        """
        return None

    def compiled_cache_key(
        self, bound_kernel: BoundKernel[Any], compiled_fn: object
    ) -> str | None:
        """Return a stable backend cache key for an already-compiled callable.

        ``compiled_fn`` is the value stored in ``bound_kernel._compile_cache``
        for the requested config.  Returns ``None`` if the backend has no cache
        key or the kernel has not been JIT-compiled yet.
        """
        return None

    def annotate_compiled_module(
        self, module: object, source: str, kernel_name: str
    ) -> None:
        """Record codegen metadata on a freshly-loaded generated module.

        Called from :meth:`BoundKernel.compile_config` after the generated
        source has been imported.  Backends that derive a cross-process compile
        cache key from the generated source (CuTe) override this.  No-op default.
        """
        return None

    def generated_source_hash(self, compiled_fn: object) -> str | None:
        """Return the exact generated-source hash attached to ``compiled_fn``.

        Backends may return ``None`` when generated-source identity is not
        available. The autotuner uses a non-``None`` value only for
        backend-scoped effective-code deduplication.
        """
        return None

    def rendered_source_hash(self, source: str) -> str | None:
        """The ``generated_source_hash`` of the function that
        ``BoundKernel.compile_config`` loads from ``source``, read off the
        source itself, or ``None`` (the default) where the backend has no
        such identity.

        The autotuner compares the source a render worker made of a config
        with a kernel it has measured by it, without loading the source
        (``PopulationBasedSearch._simplified_selected_config``); where it
        is ``None`` the autotuner renders the config itself instead.
        """
        return None

    def should_deduplicate_generated_sources(self, config_spec: ConfigSpec) -> bool:
        """Whether the autotuner may merge source-identical candidates.

        This is disabled by default because source identity is not necessarily
        sufficient to establish benchmark equivalence for every backend and
        search domain.
        """
        return False

    def collapses_generated_source_aliases(self, config_spec: ConfigSpec) -> bool:
        """Whether a search counts a source alias as the candidate it repeats.

        A source alias is a candidate whose generated source an earlier
        candidate of the run already produced (its result has the status
        ``"deduplicated"``, so this needs
        ``should_deduplicate_generated_sources``): a config that differs from
        the earlier one only in settings the code does not depend on.  With
        this hook a population search treats it as another config of the
        kernel it repeats instead of a candidate of its own, wherever its
        benchmark provider reports aliases; what follows from that is
        described at ``PopulationBasedSearch._collapses_source_aliases``.
        Off by default, which leaves every alias a candidate of its own.
        """
        return False

    def simplified_selected_config(
        self,
        config_spec: ConfigSpec,
        config: Config,
        same_source: Callable[[Config], bool],
    ) -> Config:
        """A simpler config with the generated source of the selected one.

        Asked after a search that drops source aliases
        (``collapses_generated_source_aliases``) has selected ``config``.
        Such a search times a kernel under the first config that produced
        it, which may carry settings the code does not depend on.
        ``same_source(candidate)`` says whether ``candidate`` may stand for
        the selection: it passes the search's config filters as it is and
        renders to the generated source of the kernel the search measured
        (``False`` for a render that fails, and once the autotune budget is
        used up, but for a worker's answer, below).  A backend resets
        settings of its choice that can be inert and keeps each reset
        ``same_source`` accepts, so the returned config, and a pin made from
        it, does not carry those settings where the code does not depend on
        them.  It returns ``config`` or a config ``same_source`` accepted:
        the search takes no other.  It is no minimal config: a setting the
        backend does not try stays as selected, whether the code depends on
        it or not (CuTe tries ``load_eviction_policies`` only: each try is a
        render, and those policies are the setting a selection most often
        carries without effect).  The default returns ``config``.

        The procedure has to be a deterministic function of the answers it
        gets: no state kept between calls and no side effects, so that the
        same answers make it ask about the same configs in the same order
        and return the same config.  The search may run it many times.
        Where candidates render in forked workers it runs the procedure
        again for each wave of renders, against the answers known so far
        and, past the first question whose answer is not known yet, against
        guesses, to choose the configs the workers render
        (``speculative_questions.answer_in_waves``); only a run that knows
        every answer it asks for decides what is returned.  ``same_source``
        raises a ``BaseException`` that is no ``Exception`` to end a run
        early: the procedure lets it through (it catches ``Exception`` at
        most).  The answers of that last run are the ones the procedure
        gets asking one config at a time, except that a worker's render of
        a config stands for a render in the autotuning process, and the
        answer of a worker whose wait ended before the budget was used up
        stands after that as well (one whose wait ends after it is not
        used).  So ``same_source`` can accept a
        config once the budget is used up; the search renders a returned
        config that a worker's answer accepted in the autotuning process
        before it takes it, and keeps the selection where that render has
        other code or the budget is used up by then.
        """
        return config

    def classify_autotune_exception(self, err: BaseException) -> str | None:
        """Classify an exception that occurred during autotuning.

        Returns one of:
          - ``"raise"``: unexpected error, caller should re-raise
          - ``"warn"``:  notable but expected; log as warning
          - ``"debug"``: benign/expected; log at debug level
          - ``None``:    backend has no opinion; fall through to default

        The default returns ``None`` so the existing Triton-oriented
        classifier handles it.
        """
        return None

    # -- expression printer: tensors, reductions and casts ---------------------

    def cast_where_arm(
        self, value: ast.AST, original: torch.dtype, dtype: torch.dtype
    ) -> ast.AST:
        """Convert an operand before the backend chooses a selection dtype."""
        return value if original == dtype else self.cast_ast(value, dtype)

    def where_expr(self, mask: str, true_val: str, false_val: str) -> str:
        """Generate a backend-specific conditional select expression."""
        raise exc.BackendUnsupported(self.name, "where")

    def tile_edge_minimum(self, left: str, right: str) -> str:
        """Clamp a tile edge without narrowing either signed operand."""
        return f"({self.where_expr(f'{left} < {right}', left, right)})"

    def mask_padded_range_lanes(
        self, value: str, length: int, dim: int, ndim: int, identity: str
    ) -> str | None:
        """``value``, the input of a persistent reduction over dim ``dim`` of
        an ``ndim``-dim value, with that dim's lanes past the ``length``
        elements of a padded ``hl.arange`` set to the reduction's
        ``identity``, or None to leave the input as it is: the default, for
        backends whose reductions do not read those lanes through this path
        (masking them in their own emitter, or not padding the range)."""
        return None

    def minimum_expr(self, a: str, b: str) -> str:
        """Generate a backend-specific minimum expression."""
        raise exc.BackendUnsupported(self.name, "minimum")

    def arange_index_expr(self, block_size_var: str, dtype: str) -> str:
        """Generate a backend-specific arange expression for reduction index setup."""
        raise exc.BackendUnsupported(self.name, "arange index")

    def zeros_expr(self, shape: str, dtype: str) -> str:
        """Generate a backend-specific zeros expression."""
        raise exc.BackendUnsupported(self.name, "zeros")

    def full_expr(
        self, shape_dims: list[str], value_expr: str, dtype: torch.dtype
    ) -> str:
        """Expression of a ``shape_dims`` tensor filled with ``value_expr`` in ``dtype``."""
        raise exc.BackendUnsupported(self.name, "full tensor creation")

    def filled_number_expr(self, value: bool | float, dtype: torch.dtype) -> str | None:
        """Another expression than the number itself for ``value``, a number
        that the kernel writes as the fill of a ``dtype`` tensor
        (``hl.full``, ``torch.full_like``, the number beside a tensor in
        ``torch.where``), where the backend's compiler does not take the
        number as it is written; None to write the number.  A backend
        refuses here a number that its fill cannot hold."""
        return None

    def filled_scalar_expr(
        self,
        cg: CodegenInterface,
        value: ast.AST,
        traced: object,
        dtype: torch.dtype,
        *,
        rounded: bool = False,
    ) -> ast.AST:
        """The expression to fill a ``dtype`` tensor with for ``value``, a
        value of the kernel that is not a written number: ``traced`` is
        what the tracer holds for it, a symbolic scalar (a float, int or
        bool argument, or an expression of scalars) or a 0-d tensor.
        ``rounded`` says that ``value`` is not the scalar itself but its
        float rounding (``DeviceFunction.float_rounding_expr``).
        ``value`` itself, unless the backend's fill converts such a value
        otherwise than eager does; ``cg`` takes the statements of another
        conversion.  A backend refuses here a value that its fill cannot
        convert."""
        return value

    def widen_reduction_acc_dtype(
        self, reduction_type: str, dtype: torch.dtype
    ) -> torch.dtype:
        """The dtype a ``reduction_type`` reduction accumulates and combines in,
        given ``dtype``, the computation dtype of its operands
        (``reduction_strategy.reduction_acc_dtype``)."""
        return dtype

    def reduction_acc_init_expr(
        self, shape_dims: list[str], value_expr: str, dtype: torch.dtype
    ) -> str:
        """Initial value of a rolled reduction's per-thread accumulator.

        Separate from :meth:`full_expr` because the accumulator must be as wide
        as the backend's combine expression, which may promote (Metal reduces
        ``int8``/``bool`` in an ``int``).  Declaring it at storage width would
        truncate on every loop iteration.
        """
        return self.full_expr(shape_dims, value_expr, dtype)

    def looped_reduction_thread_count(
        self,
        *,
        requested: int,
        block_size: int,
        block_index: int,
        config: Config,
        config_spec: ConfigSpec,
    ) -> int | None:
        """Backend override for the per-block thread count of a looped whole-row
        reduction.

        Return None to keep the default (``requested``). Tile-level backends
        return None.
        """
        return None

    def register_reduction_loop_config_slots(
        self,
        env: CompileEnvironment,
        block_id: int,
        size_hint: int,
    ) -> None:
        """Register backend-specific config-spec slots for a rollable reduction dim.

        Called once per rollable rdim during device_ir analysis, after the shared
        ``ReductionLoopSpec`` has been appended. Default: no-op. Backends that need
        additional tuning knobs per reduction block (e.g. flydsl's
        ``cute_vector_widths``) override this instead of adding a name-check in
        device_ir.
        """
        return

    def wrap_reduction_accumulator(
        self,
        acc_full: str,
        *,
        thread_count: int,
        loop_block_size: int,
        acc_dtype: torch.dtype,
    ) -> str:
        """Wrap the looped-reduction accumulator init expression, if needed.

        FlyDSL's runtime scf.for carries the accumulator as an iter_arg whose init
        type must match the per-thread vector the loop body yields, so it wraps
        the scalar seed in ``fx.Vector.filled(...)``. Identity by default.
        """
        return acc_full

    def reshape_expr(self, expr: str, shape: str) -> str:
        """Expression reshaping ``expr`` to ``shape``."""
        raise exc.BackendUnsupported(self.name, "reshape")

    def broadcast_to_expr(self, expr: str, shape: str) -> str:
        """Expression broadcasting ``expr`` to ``shape``."""
        raise exc.BackendUnsupported(self.name, "broadcast_to")

    def one_element_block_expr(self, expr: str, shape: str) -> str | None:
        """Expression for the one element of ``expr``, a value typed with one
        element, as a block of the dims ``shape``, where the backend's code
        may hold such a value with other dims than its type has.  None where
        the code holds the typed dims, so that a subscript by them is right.
        """
        return None

    def maybe_reshape_reduction(
        self,
        expr: str,
        source_shape: Sequence[int],
        target_shape: Sequence[int],
        target_shape_expr: str,
    ) -> str:
        """Reshape a reduction result from its physical to logical shape."""
        return self.reshape_expr(expr, target_shape_expr)

    def reduction_index_expr(
        self, block_size_var: str, dtype: str, block_idx: int, *, axis: int
    ) -> str:
        """Generate the index expression for a reduction dimension."""
        raise exc.BackendUnsupported(self.name, "reduction index")

    def reduction_index_zero_expr(self, dtype: str) -> str:
        """Generate the zero-length index expression for an empty reduction."""
        raise exc.BackendUnsupported(self.name, "reduction index zero")

    def reduction_loop_index_dtype(
        self, index_dtype: torch.dtype, stop: int | None, step: int
    ) -> torch.dtype:
        """The dtype of the :meth:`reduction_index_expr` that a rolled
        reduction adds to the offset of its loop from 0 in steps of
        ``step`` under the setting ``index_dtype``, in which a rolled argmin
        or argmax also starts its index, since every iteration assigns it
        the positions: where ``stop``, the stop of the loop's range, is an
        integer, the dtype that the compiled code gives the offset plus that
        expression.  ``stop`` is ``None`` where it is symbolic.  By default
        the dtype of a tile index (:meth:`tile_index_dtype`), which the
        positions' arange has."""
        return self.tile_index_dtype(index_dtype)

    def reduction_loop_stop_expr(self, expr: str, stop: int | None, step: int) -> str:
        """The stop of a rolled reduction's loop range from 0 in steps of
        ``step`` as the device code writes it: ``expr``, whose value is
        ``stop`` where the config makes it an integer (``None`` where it is
        symbolic).  By default ``expr``."""
        return expr

    def reduction_loop_symbolic_stop_expr(self, expr: str, stop: str) -> str:
        """``expr``, the :meth:`reduction_index_expr` of a rolled reduction
        whose loop stops at the symbolic ``stop``, or the first value of the
        index of such a rolled argmin or argmax, in its type promoted with
        the type that the stop takes at the launch, as the loop's offset
        plus the positions are.  By default ``expr``."""
        return expr

    def reduction_loop_bounds_from_host(self, index_dtype: torch.dtype) -> bool:
        """Whether, under the setting ``index_dtype``, a rolled reduction over
        a symbolic extent of the host's scalars takes as arguments that the
        host computes (``DeviceFunction.root_grid_operand``) the extent,
        where it is an expression of them (``8 * x.size(1)``) rather than
        one of them, and the stop of its loop, the extent rounded up to a
        multiple of the chunk where a mask covers a partial chunk, instead
        of computing them in device code.  False by default."""
        return False

    def reduction_position_type(self, index_dtype: torch.dtype) -> str:
        """The type in which a reduction strategy holds the positions of a
        block along the reduced dim under the setting ``index_dtype``: the
        whole dim of a persistent reduction or the chunk of a split one (a
        rolled reduction's take :meth:`reduction_loop_index_dtype`).  By
        default the index type."""
        return self.index_type_str(index_dtype)

    def next_power_of_2_host_expr(self, expr: str) -> str:
        """Generate a host-side next-power-of-2 expression."""
        raise exc.BackendUnsupported(self.name, "next_power_of_2")

    def static_rdim_size(self, numel: int) -> int:
        """Return the RDIM block size for a statically known reduction dimension."""
        from torch._inductor.runtime.runtime_utils import next_power_of_2

        return next_power_of_2(numel)

    def dynamic_rdim_size_expr(self, expr: str) -> str:
        """Generate a host-side expression for RDIM size from a dynamic dimension.

        By default delegates to next_power_of_2_host_expr. Backends like Pallas
        that need exact sizes can override to return the expression unchanged.
        """
        return self.next_power_of_2_host_expr(expr)

    def lane_index_expr(
        self, offset_var: str, elements_per_thread: int, *, axis: int
    ) -> str:
        """Thread index expression with elements-per-thread stride for lane loops."""
        raise exc.BackendUnsupported(self.name, "lane index")

    def lane_offset_expr(self, lane_var: str) -> str:
        """Cast a lane variable for addition to an index expression."""
        raise exc.BackendUnsupported(self.name, "lane offset")

    def thread_index_expr(self, *, axis: int) -> str:
        """Bare thread index expression (no elements-per-thread stride),
        used by the strided lane layout."""
        raise exc.BackendUnsupported(self.name, "thread index")

    def reduction_combine_expr(
        self,
        reduction_type: str,
        acc: str,
        val: str,
        dtype: torch.dtype,
    ) -> str:
        """Generate the combine expression for looped reductions."""
        from torch._inductor.ir import get_reduction_combine_fn

        combine_fn = get_reduction_combine_fn(reduction_type, dtype)
        return str(combine_fn(acc, val))

    def float_sum_with_identity(self, value: str) -> str:
        """Include the positive-zero start value of a floating sum."""
        return value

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
        """Generate the cross-thread reduction expression.

        ``dtype`` is the accumulation dtype (``reduction_acc_dtype``: the
        output's computation dtype, the input's for argmin/argmax, as
        :meth:`widen_reduction_acc_dtype` widens it) when the caller knows it.
        Backends that allocate typed scratch storage for the reduction (e.g.
        Metal's ``threadgroup`` buffers) need it; the rest ignore it.
        """
        raise exc.BackendUnsupported(self.name, f"reduction {reduction_type!r}")

    def thread_linear_index_expr(self, axis_sizes: dict[int, int]) -> str | None:
        """Linearized thread index expression for active block axes, if available."""
        return None

    def reduction_threads_hint(self, block_size_var: str | None = None) -> int | None:
        """Best-effort thread count used by reduction_expr for the given block size."""
        return None

    def is_indexed_reduction(self, reduction_type: str) -> bool:
        """Whether this reduction type tracks an auxiliary index state."""
        return False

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
        """Generate the cross-thread argmin/argmax expression.

        ``dtype`` is the accumulation dtype of the *value* operand; see
        :meth:`reduction_expr`.
        """
        raise exc.BackendUnsupported(self.name, "argmin/argmax reductions")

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
        """Per-iteration accumulator update for a rolled argmin/argmax.

        ``dtype`` is the accumulation dtype of the value operand; see
        :meth:`reduction_expr`.
        """
        raise exc.BackendUnsupported(self.name, "argmin/argmax reductions")

    def inductor_op_overrides(self) -> InductorOpOverrides:
        """The Inductor ``OpsHandler`` the pointwise lowering prints elementwise ops through."""
        raise exc.BackendUnsupported(self.name, "Inductor OpOverrides")

    def inductor_matmul_plan(self, facts: MatmulFacts) -> MatmulPlan:
        """How helion.inductor lowers the matmul ``facts`` describes in kernels
        of this backend; the default plan lowers it as written."""
        return MatmulPlan()

    def inductor_rules_key(self) -> str:
        """A key of the code :meth:`inductor_matmul_plan` and
        :meth:`loads_slices_fast` run, part of Inductor's FX graph cache key."""
        return ""

    def parse_op_expression(self, text: str) -> ast.AST:
        """The device-code AST of *text*, an expression this backend's
        :meth:`inductor_op_overrides` returned.  Overrides write the device
        language; the default reads it as Python, the syntax the other
        backends' overrides write."""
        return expr_from_string(text)

    @property
    def pure_device_calls(self) -> frozenset[str]:
        """Qualified names of device-code calls that compute registers from
        registers (no memory access, synchronization or exchange between
        threads), so lane-loop placement may move or repeat them freely."""
        return frozenset()

    @property
    def device_range_calls(self) -> frozenset[str]:
        """Qualified names of the iterators this backend's device loops take
        in device code beside ``range`` (``for i in tl.range(...)``): a loop
        over one of them whose statements lane-loop placement may move is
        movable whole, as a ``range`` loop is."""
        return frozenset()

    def cast_ast(self, x: ast.AST, target_dtype: torch.dtype) -> ast.AST:
        """``x`` cast to ``target_dtype`` as an AST (``cast_expr`` over ``dtype_str``)."""
        return expr_from_string(
            self.cast_expr("{x}", self.dtype_str(target_dtype)),
            x=x,
        )

    def pointwise_result_ast(self, node: torch.fx.Node, result: ast.AST) -> ast.AST:
        """``result``, the completed value of the pointwise ``node``, as the
        node's dtype holds it.  A backend whose generated code computes an
        operation of numbers alone in another precision than the dtype's
        rounds the result here; the others' values have their dtype."""
        return result

    def join_cast_template(self) -> str | None:
        """An ``expr_from_string`` template casting ``{x}`` to ``{like}``'s type.

        A dynamic if whose branch reassigns a variable joins the new value
        with the old one, which must have one type.  Backends whose emitted
        values can carry a type other than their FX dtype return a cast here;
        ``None`` emits no join (CuTe joins in its own if codegen).
        """
        return None

    def scalar_literal_expr(self, value: float | bool) -> str:
        """Emit a scalar literal for device code, preserving its value and sign."""
        return constant_repr(value)

    def scalar_float_operand_ast(
        self, x: ast.AST, value: torch.SymFloat | float, *, computes_in_float64: bool
    ) -> ast.AST:
        """``x`` computes ``value``, a SymFloat operand (a Python-float host
        scalar) of an Inductor op, or a float a scalar node holds.

        The op computes with it as a float32 scalar, as torch rounds such a
        scalar to float32 (also the opmath of fp16/bf16 math, see
        ``opmath_scalar_dtype``) unless the op's math is float64.  Backends
        whose emitted scalar can carry another type cast it here.
        """
        return x

    def scalar_integer_operand_ast(self, x: ast.AST) -> ast.AST:
        """``x`` computes an integer operand (a SymInt, or an int a scalar
        node holds) of an Inductor op on 16-bit float tensors.

        The op computes with it as a float32 scalar
        (``opmath_scalar_dtype``); on its own the integer would take the
        16-bit operand's type.  A backend whose cast of the integer is not
        torch's conversion of it converts it here.
        """
        return self.cast_ast(x, torch.float32)

    def cast_scalar_ast(self, x: ast.AST, target_dtype: torch.dtype) -> ast.AST:
        """Cast a plain scalar (e.g. a bare number lifted from an index expr) to
        ``target_dtype``.

        Defaults to ``cast_ast``. Backends that write casts as ``value.to(dtype)``
        must override this, because a bare number has no ``.to()`` method --
        FlyDSL, for example, uses ``fx.Float16(5)`` instead.
        """
        return self.cast_ast(x, target_dtype)

    def expands_broadcast_dims(self) -> bool:
        """Whether the backend needs Triton-style ``[None, :]`` broadcast-expand
        of sub-rank tensors.

        Tile-level backends (Triton, etc.) broadcast-expand a sub-rank operand up
        to the output rank. Backends whose per-thread vectors carry the tile/row
        axis implicitly (e.g. FlyDSL) return False to skip the expansion.
        """
        return True

    # -- generated module skeleton, launcher name and launch arguments ---------

    @property
    @abc.abstractmethod
    def function_decorator(self) -> str:
        """Expression string for the kernel function decorator.

        For example, Triton returns 'triton.jit'.
        """
        ...

    @property
    def trace_scalar_combines(self) -> bool:
        """Trace scalar reduction and 1-D scan operands at their eager rank."""
        return False

    @property
    def helper_decorator(self) -> str:
        """Expression string for the decorator of the device helper functions a
        kernel calls (combine functions, outlined helpers)."""
        return "triton.jit"

    def function_decorator_for_args(self, args: Sequence[Argument]) -> str:
        """Expression string for the kernel function decorator.

        Backends can override this when the decorator needs to depend on the
        generated function signature.
        """
        return self.function_decorator

    def scope_inductor_kernel_globals(
        self,
        fn: ast.FunctionDef,
        original_name: str,
        renamed_globals: Mapping[str, str],
    ) -> None:
        """Scope a device kernel's globals in Inductor's namespaced wrapper.

        Most backends resolve the renamed names from the wrapper's module. A
        backend whose launcher interprets the device body may bind metadata
        with the original names instead.
        """
        return None

    @property
    @abc.abstractmethod
    def constexpr_type(self) -> str:
        """Type annotation string for compile-time constant arguments.

        For example, Triton returns 'tl.constexpr'.
        """
        ...

    def inline_constexpr(self, name: str, value: str) -> str:
        """Return the source for a module-level inlined constexpr assignment.

        For example, Triton returns '_BLOCK_SIZE_0 = tl.constexpr(256)'.
        """
        return f"{name} = {self.constexpr_type}({value})"

    @property
    @abc.abstractmethod
    def default_launcher_name(self) -> str:
        """Name of the default host-side launcher symbol for this backend."""
        ...

    def get_launcher_name(self) -> str:
        """Return the launcher name to use for the current config.

        Subclasses can override to select a different launcher based on
        the active configuration (e.g., pipeline launcher).
        """
        return self.default_launcher_name

    @property
    @abc.abstractmethod
    def library_imports(self) -> dict[str, str]:
        """Mapping of short names to import statements for generated code.

        Keys are the short names used in generated code (e.g., 'tl'),
        values are the corresponding import statements.
        """
        ...

    def embedded_helper_source(self, body: str) -> str:
        """Source of in-kernel runtime helpers to inline into the generated module.

        Backends that call a helion-defined helper from inside the generated
        kernel can return its source here (instead of importing it) so the output
        is self-contained -- which lets the precompiler produce a helion-free
        standalone. Only helpers actually referenced in ``body`` should be
        emitted. Injected between the imports and the kernel body. Default: none.
        """
        return ""

    @property
    def dependency_free_launcher_info(self) -> LauncherInfo:
        """Info for inlining this backend's dependency-free launcher as a local
        ``helion.runtime`` shim, used by
        ``to_code(options=OutputCodeOptions(allow_helion_deps=False))``. Backends
        that cannot yet emit a helion-free module raise ``NotImplementedError``.
        """
        raise NotImplementedError(
            f"the {self.name!r} backend does not support "
            "to_code(allow_helion_deps=False) yet"
        )

    def build_standalone_code(
        self,
        bound: BoundKernel[Any],
        import_lines: list[str],
        body_root: ast.Module,
    ) -> ast.Module | None:
        """Optionally specialize standalone launch code for the bound workload.

        A backend that returns a module here builds its dependency-free
        export without :attr:`dependency_free_launcher_info`.  Where it has
        no such launcher it overrides :meth:`check_export` as well: the
        default check admits a dependency-free export by that launcher
        alone, and refuses the export before this hook is asked.
        """
        return None

    def check_export(self, bound: BoundKernel[Any], options: OutputCodeOptions) -> None:
        """Refuse an export that this backend has for no config of ``bound``.

        ``to_code`` calls this for its ``options`` before it generates any
        code.  Code generation may specialize sizes on the bound kernel, and
        an export refused after it would leave them to the configs generated
        afterwards.  What an export refuses of the generated code it still
        refuses where the module is built.  Default: ``jax_fn`` needs a JAX
        launch path, which a backend that has one says by overriding this,
        and a dependency-free module needs a launcher to embed
        (:attr:`dependency_free_launcher_info`, which raises where there is
        none).  The default knows no other export path: a backend without
        that launcher whose :meth:`build_standalone_code` returns a module,
        and a backend that implements the JAX hooks
        (:meth:`capture_jax_launch_metadata` and
        :meth:`build_jax_fn_code`), override this too, or the export they
        build is refused here.
        """
        if options.jax_fn:
            raise self._jax_fn_unsupported()
        if not options.allow_helion_deps:
            _ = self.dependency_free_launcher_info

    def _jax_fn_unsupported(self) -> NotImplementedError:
        return NotImplementedError(
            f"the {self.name!r} backend does not support to_code(jax_fn=True)"
        )

    def standalone_entry_args(
        self, bound: BoundKernel[Any], args: Sequence[object]
    ) -> tuple[object, ...]:
        """The arguments of a call of ``bound`` (``args``) that the entry point
        of its standalone export takes. Default: all of them."""
        return tuple(args)

    def capture_jax_launch_metadata(
        self, bound: BoundKernel[Any], config: Config | dict[str, object]
    ) -> object:
        """Capture jax_fn launch metadata (Pallas only) by compiling the kernel and
        running a capturing launch on real tensors -- must run *outside* the
        fake-tensor env. Consumed by :meth:`build_jax_fn_code`; backends without a
        JAX launch path raise."""
        raise self._jax_fn_unsupported()

    def build_jax_fn_code(
        self,
        body_root: ast.Module,
        import_lines: list[str],
        meta: object,
        *,
        allow_helion_deps: bool,
    ) -> ast.Module:
        """Rewrite the generated module AST into a jax-native standalone module
        (Pallas only). The entrypoint operates on ``jax.Array`` inputs;
        ``allow_helion_deps`` toggles whether the launch core is inlined (helion-free)
        or imported from helion. ``meta`` is the value from
        :meth:`capture_jax_launch_metadata`. Backends without a JAX launch path raise.
        """
        raise self._jax_fn_unsupported()

    def launcher_keyword_args(self, config: Config, *, has_barrier: bool) -> list[str]:
        """Keyword arguments appended to the generated launch call
        (``num_warps=...`` and friends); ``has_barrier`` says whether the kernel
        contains a grid barrier."""
        return []

    def effective_num_warps(self, config: Config) -> int:
        """Return the warp count the backend will actually launch."""
        return config.num_warps

    # -- lowering intercepts and the per-thread execution model ----------------

    def customize_ast(self, hf: HostFunction) -> bool:
        """Run backend-specific AST customizations.

        Called after static loop unrolling but before type propagation
        and tracing.  Backends can override this to rewrite the user's
        AST for algorithmic transformations that change loop structure.
        Returns whether the AST was rewritten.
        """
        return False

    _pre_inductor_squeeze = False

    # The backend implements the rounded product, quotient and fused add
    # used by the lowering for a nonliteral alpha or value.
    lowers_symbolic_scales = False

    def pre_inductor_lowering(self, node: torch.fx.Node) -> Lowering | None:
        """Return a backend-owned lowering that must bypass Inductor IR.

        Most ATen operations use Helion's shared Inductor lowering. Backends may
        override this for operations whose Inductor representation cannot be
        consumed by that shared path.
        """
        if self._pre_inductor_squeeze and node.target in (
            torch.ops.aten.squeeze.default,
            torch.ops.aten.squeeze.dims,
        ):
            from .aten_lowering import squeeze_lowering

            # These logical views use the traced output shape, like squeeze.dim.
            # Route them before Inductor creates an unsupported ReinterpretView.
            return squeeze_lowering
        return None

    def argreduce_uses_aten_lowering(self, node: torch.fx.Node) -> bool:
        """Whether this ``argmax``/``argmin`` node takes the registered ATen
        lowering instead of Inductor's reduction lowering."""
        return False

    def emit_virtual_clone(
        self, ctx: LoweringContext, node: torch.fx.Node
    ) -> object | None:
        """Codegen for an ``aten.clone`` the backend elides; ``None`` runs the
        shared pointwise lowering."""
        return None

    def emit_completed_matmul_sum(
        self, ctx: LoweringContext, node: torch.fx.Node
    ) -> ast.AST | None:
        """Codegen for a reduction of a matmul's result that the backend
        lowers with the matmul: one it completed inside the matmul, or one
        it folds in the registers that hold the result (Metal's fragment
        row reductions); ``None`` runs the shared reduction lowering."""
        return None

    def reduction_active_block_id(
        self, state: CodegenState, node: torch.fx.Node, dim: int, size: object
    ) -> int | None:
        """The active tile block that a reduction over dim ``dim`` of extent
        ``size`` reduces across (a block-level reduction strategy); ``None``
        keeps the node's own block."""
        return None

    def handler_op_overrides(self) -> HandlerOpOverrides:
        """Overrides for the shared Inductor op handler's lifting methods."""
        return HandlerOpOverrides()

    def deferred_node_codegen(
        self,
        cg: CodegenInterface,
        node: torch.fx.Node,
        operand_env: Mapping[torch.fx.Node, object],
    ) -> object | None:
        """A stand-in result for a node whose codegen a later emitter owns;
        ``None`` lowers the node now."""
        return None

    def exchanged_node_operands(
        self,
        cg: CodegenInterface,
        node: torch.fx.Node,
        operand_env: Mapping[torch.fx.Node, object],
    ) -> dict[torch.fx.Node, ast.AST]:
        """Operand ASTs substituted while lowering ``node`` only, e.g. values
        other threads own or constants typed for a particular use."""
        return {}

    def prepare_graph_codegen(self, cg: GenerateAST, graph: torch.fx.Graph) -> None:
        """Run before a graph's nodes are lowered (``codegen_call_with_graph``)."""
        return None

    def tracks_statement_owners(self) -> bool:
        """Whether ``GenerateAST`` records, per owning fx node, the statements
        a lowering emitted (``_statements_by_owner_node_id``) and the result
        it returned: the bookkeeping a backend's root rewrites consult, and
        what names a value of an enclosing graph for a tensor descriptor's
        origin or bound (``indexing_strategy._resolve_node_ast``).  ``False``
        by default."""
        return False

    def tile_begin_expr(self, codegen: GenerateAST, block_idx: int) -> str | None:
        """The uniform first index of the current tile along ``block_idx``
        (``tile.begin`` / ``tile.end`` / ``tile.id`` render through it), or
        ``None`` to take the owning strategy's ``tile_begin_var``.  A backend
        whose thread / lane partition defines the tile's begin differently
        overrides this."""
        return None

    def end_root_loop(
        self, codegen: GenerateAST, root: GraphInfo, owner: RootEmitter | None
    ) -> None:
        """Called behind a root loop: the statements on top of
        ``codegen.statements_stack`` are its tile offsets and its body, which ``owner``
        emitted, or the ordinary lowering (None)."""
        return

    def rewrite_lowered_root(
        self, codegen: GenerateAST, grid_state: DeviceGridState, body: list[ast.AST]
    ) -> bool:
        """Replace the ordinarily lowered body of a root grid loop in place,
        after ``codegen_call_with_graph`` rendered it and before the grid
        state wraps it in its lane loops; ``True`` when the body was replaced
        (``GenerateAST.visit_For`` then emits it between the grid state's
        prefix and suffix without the lane-loop wrap).  Also the point where a
        backend records facts about the rendered root (the launch axes it
        reads).  ``False`` by default."""
        return False

    def explain_root_failure(
        self, codegen: GenerateAST, error: exc.BackendUnsupported
    ) -> exc.BackendUnsupported | exc.InvalidConfig:
        """The exception to raise for ``error``, a refusal of the ordinary
        lowering or of the device-function finalization: a backend that knows
        a prior owner declined the root for a config-level reason reports that
        reason instead.  Returns ``error`` by default."""
        return error

    def tile_loop_paths(
        self, fn: DeviceFunction
    ) -> tuple[tuple[tuple[int, ...], ...], ...]:
        """Maximal stacks of simultaneously active non-reduction tiles (block-id
        tuples, outermost first) whose sibling paths reuse thread axes; empty
        when every tile loop claims its own axes."""
        return ()

    def config_live_graph_ids(
        self, device_ir: DeviceIR, graphs: Sequence[GraphInfo], config: Config
    ) -> frozenset[int] | None:
        """Graphs lowered for this projected config, or None if no branch is pruned."""
        return None

    def constexpr_live_graph_ids(self, fn: DeviceFunction) -> frozenset[int] | None:
        """Graph ids reachable without entering the untaken side of a branch
        whose test is a constant for this config; ``None`` when no branch test
        is such a constant."""
        from .host_function import HostFunction

        return self.config_live_graph_ids(
            HostFunction.current().device_ir, fn.codegen.codegen_graphs, fn.config
        )

    def constexpr_live_block_ids(
        self, fn: DeviceFunction, live_graph_ids: frozenset[int]
    ) -> frozenset[int]:
        """Block ids the graphs in ``live_graph_ids`` still reference.  Only
        asked when :meth:`constexpr_live_graph_ids` returned graphs, which the
        base backend never does."""
        return frozenset()

    def loop_axes_above(
        self, every_root: int, per_root: Callable[[], int | None]
    ) -> int:
        """The thread axes the per-thread planner counts above a device loop
        that no tile path holds: ``every_root``, every root's grid axes, by
        default.  A backend that lays each root's loops out after its own
        grid and the tile loops around them there may take ``per_root``,
        those axes in the roots that run the loop when they agree (None
        when they don't)."""
        return every_root

    def shares_sibling_thread_axes(self) -> bool:
        """Whether sibling tile loops and mutually exclusive pid branches share
        CUDA thread axes: the dispatcher then widens narrower siblings to the
        launch, lets exclusive branches share an axis, and lays a loop that
        several grid roots run out after each root's own grid (elsewhere the
        roots must agree on its axis)."""
        return False

    def check_reduction_blocks(
        self,
        fn: DeviceFunction,
        block_ids: Sequence[int],
        live_graph_ids: frozenset[int] | None,
    ) -> None:
        """Refuse a kernel whose live reduction blocks (``block_ids``, the ones
        ``reduction_strategy_block_ids`` gives a strategy) this backend cannot
        lay out beside its tile loops in the graphs this config emits
        (``live_graph_ids``, the result of :meth:`constexpr_live_graph_ids`);
        the dispatcher asks before it plans any strategy."""
        return None

    def roots_may_reserve_distinct_thread_axes(self) -> bool:
        """Whether separate root loops may reserve different synthetic or
        reduction axes, so a grid mask is elided only if every root's axes
        fit the extent."""
        return False

    def pointwise_op_is_pure_scalar(self, node: torch.fx.Node) -> bool:
        """Whether a node from the pointwise fact's unsafe-op set (inline
        assembly) is a pure per-element scalar computation the fact may still
        describe."""
        return False

    def rolls_free_iota_reductions(self) -> bool:
        """Whether a reduction fed by a free rank-one ``hl.arange`` (one that
        indexes no load) may still roll into a reduction loop."""
        return False

    def free_iota_reductions(
        self, graphs: list[GraphInfo]
    ) -> Mapping[torch.fx.Node, tuple[torch.fx.Node, ...]]:
        """The free-iota reductions a backend lowering takes over; only those
        roll (:meth:`rolls_free_iota_reductions`)."""
        return {}

    # Policy of the shared per-thread tile planner
    # (``per_thread_planning.plan_per_thread_loop_strategy``, used by CuTe and
    # Metal).

    def boundary_only_grid_block_ids(self, fn: DeviceFunction) -> set[int]:
        """1-D grid tiles whose elements the body never observes (they only
        bound an inner tile), so the per-thread planner gives them no threads."""
        return set()

    def tile_loop_thread_count(
        self, fn: DeviceFunction, config: Config, inactive_grid_block_ids: set[int]
    ) -> int:
        """Threads the simultaneously active grid and device-loop tiles of
        ``fn`` claim under ``config``, for the per-thread planner's budget.

        The default multiplies every active non-reduction loop block's thread
        count (Metal's allocation policy); CuTe budgets sibling passes that
        reuse axes instead.
        """
        from .compile_environment import CompileEnvironment

        env = CompileEnvironment.current()
        total_threads = 1
        for block_id in _active_loop_block_ids(fn):
            info = env.block_sizes[block_id]
            if info.reduction:
                continue
            bs = info.from_config(config)
            if isinstance(bs, int):
                nt = int(
                    env.config_spec.num_threads.config_get(
                        config.num_threads, block_id, 0
                    )
                )
                total_threads *= nt if nt > 0 else bs
        return total_threads

    def thread_axis_extent_limits(self) -> tuple[int, ...] | None:
        """The most threads each launch axis takes (CUDA: 1024, 1024, 64): the
        per-thread planner caps an automatic thread count it places on a
        narrower axis and walks the rest of the tile in a lane loop, and in a
        kernel of several root loops a reduction whose shared-launch threads
        would push a tile past its axis's extent keeps the backend's budget
        (``TileStrategyDispatch.shared_launch_reduction_threads``); ``None``
        when no axis is narrower than the per-block thread limit."""
        return None

    def per_thread_reduction_lays_out_tiles(
        self, config_spec: ConfigSpec, config: Config, tile_threads: int
    ) -> bool:
        """Whether a reduction under ``config``, beside tiles of
        ``tile_threads`` threads, lays the tiles' thread axes out itself (a
        CuTe register tile puts them below its own axis), so the per-thread
        planner cannot tell which launch axis a tile lands on and caps no
        automatic thread count (``thread_axis_extent_limits``)."""
        return False

    def packed_grid_block(self, config: Config) -> tuple[int, int] | None:
        """``(block_id, tiles_per_block)`` of the grid axis packed several
        tiles wide under ``config`` (its thread axis holds one tile per
        sub-group of threads), or ``None`` when no axis is packed."""
        return None

    def packed_grid_block_id(self, config: Config) -> int | None:
        """Block id of the grid axis packed several tiles wide, which stays a
        thread axis even when the body never distributes over it."""
        packed = self.packed_grid_block(config)
        return None if packed is None else packed[0]

    def matmul_contraction_thread_reserve(
        self, fn: DeviceFunction, tile_block_ids: list[int]
    ) -> int:
        """Threads the per-thread planner reserves for the matmul-contraction
        reduction axes outside ``tile_block_ids`` before it splits what is left
        over the free tile axes (``plan_per_thread_loop_strategy``).  The
        default reserves each such axis's full power-of-two extent, capped at
        ``max_reduction_threads``, for a scalar contraction that cannot walk K
        in lanes; a backend whose matmul lowering contracts its own K returns
        1 (Metal)."""
        from . import per_thread_planning

        return per_thread_planning.matmul_contraction_thread_reserve(
            self, tile_block_ids
        )

    def free_auto_thread_axis_count(self, fn: DeviceFunction, config: Config) -> int:
        """The kernel's free (non-reduction) tile axes that auto-thread and so
        share the budget the contraction reserve leaves; the planner splits
        that budget so their product stays within it."""
        from . import per_thread_planning

        return per_thread_planning.free_auto_thread_axis_count(fn, config)

    def per_thread_mma_candidate_loop(
        self,
        fn: DeviceFunction,
        block_ids: list[int],
        *,
        block_sizes: Sequence[int | torch.SymInt],
        num_threads_config: Sequence[int],
        grid_ids: set[int],
    ) -> bool:
        """Whether the device loop over ``block_ids`` is a tensor-core
        contraction candidate: the per-thread planner then keeps its axes
        active, its configured thread counts and the full thread budget.

        The default is the backend-neutral operand test
        (``per_thread_planning.matmul_loop_contracts_root_grid``): an
        accumulating fp32 / fp16 / bf16 matmul whose output axes are the
        root grid's and whose contraction axis is in the loop.  A backend
        with its own operand analysis answers from it instead.
        """
        from .per_thread_planning import matmul_loop_contracts_root_grid

        return matmul_loop_contracts_root_grid(
            fn,
            block_ids,
            block_sizes=block_sizes,
            num_threads_config=num_threads_config,
            grid_ids=grid_ids,
        )

    def per_thread_matmul_loop_has_mma_path(
        self, fn: DeviceFunction, block_ids: list[int], config: Config
    ) -> bool:
        """Whether a multi-dimensional device loop containing a matmul has a
        tensor-core lowering under ``config``; without one the per-thread
        planner caps its automatic thread counts at 256.  The default answers
        yes when any device loop of the kernel is a contraction candidate
        (``per_thread_mma_candidate_loop``), as the CuTe planner's probe did
        for every backend before the planner moved to core: Metal's root
        tiles beside a tensor-core-dtype K loop keep the full budget."""
        from . import per_thread_planning

        return per_thread_planning.kernel_has_contraction_candidate_loop(
            self, fn, config
        )

    def per_thread_mma_mode(
        self,
        fn: DeviceFunction,
        block_ids: list[int],
        config: Config,
        *,
        block_sizes: Sequence[int | torch.SymInt],
    ) -> bool:
        """Whether a dedicated tensor-core body (MMA, flash, warp-MMA) emits
        the device loop over ``block_ids``, so the per-thread strategy
        suppresses its synthetic lane loops (``mma_mode``)."""
        return False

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
        """Per-axis thread counts of the root tile ``block_ids`` when a
        tensor-core root plan fixes them (``num_threads_config`` is the
        planner's resolution so far, ``original_num_threads_config`` the
        config's), or None to keep the planner's."""
        return None

    # Thread layout and lane loops of the tile strategies (``tile_strategy``).
    # The defaults describe a backend without a per-thread layout; the
    # per-thread strategies are shared by CuTe and Metal, so each CuTe
    # behaviour they branch on is a hook here.

    def loop_var_prefixes(self) -> tuple[str, str]:
        """Prefixes of the tile-offset variables (``offset_<block>``) and the
        lifted loop-step variables (``step_<n>``) the tile strategies name.
        A backend whose DSL reserves those names answers others."""
        return ("offset", "step")

    def plans_launch_thread_axes(self) -> bool:
        """Whether the launch's thread layout is planned kernel-wide from the
        strategies' axes (``TileStrategyDispatch.thread_axis_for_strategy``):
        the body's thread axes are then checked against the plan, a
        barrier-phase kernel takes the dispatcher's reservation, and an
        argument-sized tile records the axis it lives on
        (``ThreadAxisTracker.record_symbolic_axis``)."""
        return False

    def single_thread_tile_claims_axis(self) -> bool:
        """Whether a flattened tile whose thread extent is one still claims
        its thread axis (``offsets = pid * BLOCK + thread_idx[axis]`` and the
        ``thread_idx[axis] < BLOCK`` mask term).  ``False`` leaves the axis
        free for a synthetic thread axis to reuse."""
        return True

    def flat_strided_tile_walks_elements(self) -> bool:
        """Whether a single-block flattened tile over a strided range
        (``hl.tile(begin, end, step)``) on a thread axis walks the elements of
        the range (``numel = end - begin``, ``index = begin + offset``) rather
        than its trips (``index = begin + offset * step``)."""
        return False

    def tracks_flat_grid_origins(self) -> bool:
        """Whether ``FlattenedTileStrategy`` records each block's uniform tile
        origin (``grid_origin_var``) for the backend's root emitters."""
        return False

    def flattened_tile_shares_one_index(self) -> bool:
        """Whether a flattened tile's dims share one index, a run of the
        flattened loop rather than a block of it: one dimension of the
        values (``TileStrategyDispatch.physical_dims``) or one thread axis.
        No dim of the tile is then a dim of its own, so an op along one pins
        its loop unflattened (``pin_unflattened_loops``).  ``False`` keeps
        the tile's block shape and every dim of it."""
        return True

    def reduces_every_dim_one_at_a_time(self) -> bool:
        """Whether ``hl.reduce`` without a dim reduces one dim at a time
        rather than the whole value at once (``tl.reduce(x, None, fn)``).
        One at a time, each dim of a flattened tile would reduce the whole
        tile (``flattened_tile_shares_one_index``), so such a reduction pins
        the loops of its tile dims unflattened."""
        return False

    def reflattens_pointwise_tiles(self) -> bool:
        """Whether a flatten-loop spec that a partial-block access or a
        tile.index read disables stays a candidate
        (``ConfigSpec.cute_reflatten_candidates``) for the device-IR analysis
        to re-register once the kernel proves pointwise: the backend decodes
        a flattened tile's per-dim indices per element."""
        return False

    def tunes_lane_vector_widths(self) -> bool:
        """Whether the search surface registers a vector-width slot
        (``ConfigSpec.cute_vector_widths``) for every static-size tile block,
        so a lane loop without one is a bug rather than a scalar lane."""
        return False

    def thread_axis_limit(self) -> int | None:
        """Number of thread axes a launch has, so the per-thread N-D strategy
        demotes the blocks beyond them to single-thread lane loops; ``None``
        never demotes."""
        return None

    def allows_elided_tile_mask(
        self, block_id: int, thread_axis: int | None, thread_extent: int | None
    ) -> bool:
        """Whether a tile may drop the bounds mask of ``block_id``, which the
        shared rule found redundant: its block divides the extent and the
        dispatch plans no surplus threads on ``thread_axis`` (None: the tile
        is on no thread axis), where it is ``thread_extent`` threads wide
        (None: a launch-time size).  A backend whose launch may differ from
        the dispatch's plan records the axes it relied on and checks them
        against the launch."""
        return True

    def record_launch_thread_extent(
        self, fn: DeviceFunction, name: str, axis: int, extent: int
    ) -> None:
        """Note that the index variable ``name`` of a tile lives on thread
        ``axis`` of the launch, ``extent`` threads wide (the launch shape)."""
        return None

    def record_grid_thread_extent(
        self, fn: DeviceFunction, name: str, axis: int, extent: int
    ) -> None:
        """Note that ``name`` is a root tile's own coordinate on thread
        ``axis``, ``extent`` wide (the evidence a pointwise root's producer
        axes are read from)."""
        return None

    def referenced_thread_axes(self, statements: Sequence[ast.AST]) -> list[int]:
        """The launch thread axes ``statements`` read (an axis per reference,
        repeats included), so the code generator can grow the launch block to
        the extent of every axis a statement touches.  A backend whose
        per-thread code reads thread coordinates reports them; the default has
        none."""
        return []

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
        """Note the outer-lane x constexpr-V partition ``wrapper`` a strategy
        built for ``block_id``: ``index_var`` / ``mask_var`` are the per-element
        index and mask inside it, and ``begin`` / ``extent`` / ``step`` the
        tile's range (whether every V-wide chunk starts aligned and stays
        inside the extent follows from them)."""
        return None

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
        """Whether a one-block flattened tile prepares its constexpr V-loop
        ``wrapper`` for sinking under ``fn``'s config, noting it as
        ``record_vloop_wrapper`` does.  The tile then spells its element
        index from the chunk base and the V-lane, and its bounds mask from
        that index (the same values).  ``False`` leaves the tile as it is."""
        return False

    def apply_lane_cluster_split(
        self, strategy: PerThreadNDTileStrategy, state: CodegenState
    ) -> None:
        """Split the lane-looped axis of ``strategy`` across the CTAs of a
        thread-block cluster when the config asks for one and the loop
        qualifies; runs once per strategy, before its first device loop."""
        return None

    def lane_loop_semantic_reads(self, body: list[ast.AST]) -> set[str]:
        """Lane dependencies carried by backend markers rather than AST names."""
        return set()

    def uniform_comparison_placeholder(
        self, device_function: DeviceFunction
    ) -> str | None:
        """The name of the call that stands in ``device_function``'s body for
        the comparison of a uniform draw with a probability until a pass of
        the backend resolves it where it stands; None for a backend that
        emits no such placeholder.  The lane-loop distribution, which every
        backend with lane loops shares, reads such a call as a register
        computation of its operands."""
        return None

    def check_lane_loop_nest(self, state: DeviceLoopState) -> None:
        """Make the lane loop nest a device loop built around its body the
        tile program (redistribute or reject an inexact nest, order the
        accesses threads could race on), once the body is complete."""
        return None

    def unroll_grid_lane_loops(
        self, state: DeviceGridState, body: list[ast.AST]
    ) -> list[ast.AST]:
        """Unroll into ``body`` the lane loops of a root body that the backend
        holds in registers, before the body is placed around the rest
        (``DeviceGridState.wrap_body``); an unrolled loop leaves
        ``state.lane_loops``.  The default unrolls none."""
        return body

    def lane_repeat_read_proof(
        self, renames: Mapping[str, str]
    ) -> (
        Callable[[ast.AST, frozenset[str], frozenset[str], frozenset[str]], bool] | None
    ):
        """Optional proof that a structurally pinned peer records all its effects.

        A backend that needs an active function must check for it itself:
        lane placement also runs without a device function in scope.

        The callback sees the peer, its read and write tensor names, and the
        surrounding program's addressed tensors. It must preserve all real
        conflicts, including aliases, and enforce any launch-time assumptions.
        """
        return None

    def rewrites_lane_nest(
        self, body: list[ast.AST], uniform_comparison: str | None
    ) -> bool:
        """Whether a later pass rewrites the lane loops around ``body`` as a whole, where
        one of them is in ``DeviceGridState.undistributable_lane_vars``.  A call of
        ``uniform_comparison`` (``uniform_comparison_placeholder``) is replaced where it
        stands, and asks for no such pass."""
        return True

    def add_lane_nest_barriers(
        self,
        state: DeviceGridState,
        placement: list[ast.AST | LanePlacement],
        scopes: Sequence[LaneScope],
        rename_groups: Mapping[str, str],
    ) -> None:
        """Order across threads the accesses of a root body placed around its
        lane loops (``placement``, described by ``scopes``), in place."""
        return None

    def demote_grid_tile_vec_stores(
        self,
        state: DeviceGridState,
        body: list[ast.AST],
        placement: list[ast.AST | LanePlacement] | None,
    ) -> bool:
        """Restore to scalar form the collected tile-vector stores of a root
        body that a later statement of their lane loop observes
        (``placement`` is the body placed around the loops, or ``None`` for
        the full nest).  True when a store was demoted and the body must be
        placed again."""
        return False

    def demote_loop_tile_vec_stores(
        self, strategy: TileStrategy, block_ids: list[int]
    ) -> None:
        """Restore the tile-vector stores of a device loop's vectorized lanes
        (``block_ids``) that a later statement of the loop body observes,
        once the body is complete."""
        return None

    # -- codegen pipeline, backend state and registries ------------------------

    def pre_codegen(
        self,
        graphs: list[GraphInfo],
        config: Config,
        tile_strategy: TileStrategyDispatch,
    ) -> None:
        """Run backend-specific passes after tiling is finalized, before codegen.

        Backends can override this to analyze or transform the graphs.
        """
        return None

    def pdl_capability(self, env: CompileEnvironment) -> tuple[int, int] | None:
        """NVIDIA target capability for explicit programmatic launch, if any."""
        return None

    def pdl_instruction(self, operation: str) -> str:
        """Render an explicit PDL marker at its validated entry/exit position."""
        raise exc.BackendUnsupported(self.name, "programmatic dependent launch")

    def finalize_device_body(
        self, body: list[ast.stmt], ctx: DeviceBodyContext
    ) -> tuple[list[ast.stmt], list[ast.arg]]:
        """Rewrite the rendered kernel body before variable renaming.

        Called by ``DeviceFunction.codegen_function_def`` once every statement
        of the kernel body (preambles and computation, plus the entry and exit
        markers when ``places_pdl_markers``) is rendered and before
        ``ast_rename`` applies the loop-carried aliases.
        Returns the body and the kernel parameters to append to the signature
        (``ctx.args`` is the signature so far).  Facts for
        ``finalize_kernel_def`` go on ``ctx``.  The default changes nothing.
        """
        return body, []

    def finalize_kernel_def(
        self,
        fn_def: ast.FunctionDef,
        prefix: list[ast.stmt],
        ctx: DeviceBodyContext,
    ) -> list[ast.stmt]:
        """Rewrite the renamed kernel ``FunctionDef`` in place and return the
        module-level statements that follow it.

        Called after ``ast_rename``; ``prefix`` holds the module-level
        statements emitted ahead of the definition.  The default changes
        nothing and returns ``[]``.
        """
        return []

    def pipeline_loops(
        self, body: list[ast.stmt], device_function: DeviceFunction
    ) -> list[ast.stmt]:
        """``body`` (a kernel's, after ``finalize_kernel_def``, or an outlined
        helper's) with its loops software pipelined by the backend, or
        constrained for the pipelining its compiler does (Triton's).
        Triton also resolves helper names against the final locals here.
        The default returns the body unchanged."""
        return body

    def validate_codegen_config(
        self, env: CompileEnvironment, device_ir: DeviceIR, config: Config
    ) -> None:
        """Validate ``config`` against ``device_ir`` before the top-level
        kernel is generated (not for the codegen graphs a caller supplies);
        raise ``InvalidConfig`` for a request the kernel cannot honour."""
        return None

    def after_device_codegen(
        self, codegen: GenerateAST, host: HostFunction, config: Config
    ) -> None:
        """Run once every host statement has been visited and the device body is
        complete, before ``codegen_function_def``: deferred checks and the
        device-side additions that depend on the whole body."""
        return None

    def nd_device_loop_args(self, state: CodegenState) -> list[object]:
        """Operands used for both the native range and its tile masks."""
        return state.ast_args

    def divergent_loops(self, codegen: GenerateAST) -> Collection[torch.fx.Node]:
        """The calls of the device loops that the threads of a block run a different
        number of times, where a block-wide barrier hangs.  None by default: a program
        runs its loops as a whole."""
        return ()

    def prepare_device_loop(
        self,
        graph_info: ForLoopGraphInfo,
        state: CodegenState,
        device_loop: DeviceLoopState,
    ) -> None:
        """Run before the body of the device loop ``graph_info`` is rendered
        into ``device_loop`` (checks over the loop's carries, planning that
        the body's lowering consults).  No-op by default."""
        return None

    def finish_device_loop_body(
        self,
        state: CodegenState,
        device_loop: DeviceLoopState,
        outputs: list[object],
        initials: dict[int, str],
    ) -> None:
        """Run after the body of ``device_loop`` is rendered and before its
        carried outputs are recorded: ``outputs`` are the loop's outputs (the
        phi after the loop merges ``outputs[i]`` with ``initials[i]``) and may
        be rewritten in place.  No-op by default."""
        return None

    def finish_while_loop_body(
        self, state: CodegenState, outputs: list[object], initials: dict[int, str]
    ) -> None:
        """Run after the body of a ``while`` loop is rendered and before its
        condition is evaluated again; ``outputs`` and ``initials`` are as in
        ``finish_device_loop_body``.  No-op by default."""
        return None

    def while_loop_condition(
        self, state: CodegenState, condition: ast.expr
    ) -> ast.expr:
        """What the code tests for the ``condition`` of the ``while`` loop at hand; that
        by default."""
        return condition

    def split_persistent_post_loop(
        self, fn: DeviceFunction, body: list[ast.AST]
    ) -> tuple[list[ast.AST], list[ast.stmt]]:
        """Split the statements a persistent kernel runs once after its tile
        loop (one-shot teardown the body's lowering registered) out of the
        loop body ``body``; ``(body, [])`` by default."""
        return body, []

    def collective_sibling_blocks(
        self, env: CompileEnvironment, config: Config
    ) -> tuple[set[int], set[tuple[int, ...]]] | None:
        """The blocks a collective (hardware-cooperative) matmul owns and the
        root loops that hold one, when ``config`` selects such a lowering:
        ``TileStrategyDispatch`` then fits the independent SIMT loops of other
        roots to the collective's physical launch.  ``None`` by default."""
        return None

    def finalize_host_statements(
        self, codegen: GenerateAST, host: HostFunction, statements: list[ast.AST]
    ) -> tuple[list[ast.AST], list[ast.AST]]:
        """Rewrite the host wrapper's statements after dead-code elimination;
        returns them with the statements to emit after the kernel's module
        metadata (``[]`` by default).  A backend that annotates the kernel
        object from the host (CuTe's wrapper plans, cluster shape and
        shape-bake exemption) renders those statements here."""
        return statements, []

    def host_attribute_statements(
        self, host: HostFunction, host_def: ast.stmt
    ) -> list[ast.stmt]:
        """Statements for the module after the finished host function
        ``host_def``, such as attributes that it needs (CuTe's count of kernel
        launches per call). ``[]`` by default."""
        return []

    def synthetic_thread_axis_sizes(self, codegen: GenerateAST) -> Mapping[int, int]:
        """The thread extent along each launch axis the body being generated
        addresses outside its loop strategies (CuTe: the free ``hl.arange``
        dims' synthetic axes); ``GenerateAST.active_thread_axis_sizes`` folds
        them in.  Empty by default."""
        return {}

    def consume_root_lane_loop_suppression(self, fn: DeviceFunction) -> bool:
        """Whether the root body about to be emitted drops its lane loops: a
        one-shot request a collective lowering of ``fn`` registered because it
        owns the lanes itself.  ``False`` by default."""
        return False

    def roots_fissioned(self, env: CompileEnvironment) -> bool:
        """Whether the backend launches this kernel's root loops separately
        itself (CuTe's materialized fission), so the shared-program-id rules
        of a multi-root kernel do not apply.  ``False`` by default."""
        return False

    def lower_dependency_phases_as_ordered_launches(
        self, host: HostFunction, ir: DeviceIR
    ) -> bool:
        """Discharge analyzed local dependencies through proved ordered launches.

        Called only after the normal dependency graph and phases are installed;
        it cannot substitute for that analysis or mark roots as already split.
        """
        return False

    # Backend state.  Each core compile object carries one opaque
    # ``backend_state`` slot the backend fills through these hooks and reads
    # back through its own typed accessors; core never names the fields.  The
    # defaults are ``None``: a backend without per-compile state leaves the
    # slots empty, and core reaches a backend's state only through hooks.

    def new_env_state(self) -> object | None:
        """State stored in ``CompileEnvironment.backend_state`` for the compile."""
        return None

    def new_codegen_state(self) -> object | None:
        """State stored in ``GenerateAST.backend_state`` for one codegen pass."""
        return None

    def new_device_state(self, config: Config) -> object | None:
        """State stored in ``DeviceFunction.backend_state`` for one device
        function rendered under ``config``."""
        return None

    def root_emitters(self) -> tuple[RootEmitter, ...]:
        """Special-purpose emitters tried in order for each root loop before
        its ordinary lowering (``GenerateAST.visit_For``)."""
        return ()

    def kernel_generators(self) -> tuple[KernelGenerator, ...]:
        """Whole-kernel generators tried in order before the ordinary
        ``GenerateAST`` pass (``_generate_ast``)."""
        return ()

    def retry_policy(self) -> RetryPolicy:
        """The regeneration signals ``generate_ast`` retries on and how each
        pass repairs the config."""
        return NO_RETRY

    def decomp_table_overrides(
        self, table: dict[torch._ops.OpOverload, Callable[..., object]]
    ) -> None:
        """Customize the copied decomposition table before other device rewrites.

        The table includes the effect-preserving default assertion decomposition.
        A backend may replace it, or remove it to lower the default overload itself.
        """
        return

    def rewrite_device_ir(
        self,
        stage: DeviceIRStage,
        func: HostFunction | None,
        device_ir: DeviceIR,
        analysis: DeviceIRAnalysis | None = None,
    ) -> None:
        """Run the backend's device-IR passes for ``stage``.

        Called at most once per :class:`DeviceIRStage` during
        ``lower_to_device_ir``, in enum order (``func`` is the owning
        ``HostFunction``; ``analysis`` is the shared ``DeviceIRAnalysis`` from
        ``AFTER_ANALYSIS`` on).  Passes may rewrite
        the graphs or the host AST and register config-spec slots; they must
        not reorder themselves across stages.  Default: no-op.
        """
        return

    def register_search_surface(
        self, device_ir: DeviceIR, config_spec: ConfigSpec
    ) -> None:
        """Enable the backend's structural autotune knob families.

        Called once after ``register_rollable_reductions`` and before the
        multi-root pid restriction; the backend detects the kernel shapes its
        special-purpose emitters cover and widens ``config_spec`` for them.
        Default: no-op.
        """
        return

    # -- host wrapper arguments ------------------------------------------------

    @staticmethod
    def reserved_launch_param_names() -> frozenset[str]:
        """Names reserved by this backend's kernel launch mechanism.

        These names cannot be used as kernel variables because they
        collide with parameters of the backend's kernel launch API
        (e.g., Triton's ``run()`` method uses ``grid``, ``num_warps``,
        ``num_stages``, etc.).
        """
        return frozenset()

    def transform_host_arg(
        self,
        arg: Argument,
        host_str: str,
        tensor_host_args: list[str],
    ) -> str:
        """Transform a host argument expression before passing to the launcher.

        Backends can override this to wrap certain argument types.
        Called during codegen for each argument in sorted order.
        """
        return host_str

    def tensor_descriptor_host_base(
        self, fake_value: torch.Tensor, host_str: str
    ) -> str:
        """Return the host tensor expression used to construct a descriptor."""
        return host_str

    # Whether the storage fact that keys a bound kernel also names the pairs of
    # arguments that are views of one storage without a common element
    # (``runtime_tensor_guards.ELEMENTS_APART``).
    tells_views_apart: bool = False

    def launches_keep_views_apart(self, env: CompileEnvironment) -> bool:
        """Whether two arguments that the key names so (``tells_views_apart``)
        share no element at any launch of the kernel's code."""
        return False

    def tensors_proven_disjoint(
        self,
        env: CompileEnvironment,
        left: torch.Tensor,
        right: torch.Tensor,
        *,
        allow_unbound: bool = False,
    ) -> bool:
        """Whether two input tensors behind kernel arguments are proven not to
        alias by a runtime fact that is part of the bound kernel's cache key
        (``DeviceFunction.proven_disjoint_tensor_pairs``).  ``False`` by
        default: no backend-owned runtime storage fact. Discovery may explicitly
        request registered live facts before bound results exist; the backend
        must opt into that proof as well."""
        return False

    def scalar_arg_preamble(self, arg: Argument) -> list[ast.AST]:
        """Generate preamble statements for scalar arguments in the device function.

        Backends can override to dereference scalar refs, etc.
        """
        return []

    def rng_seed_buffer_expr(self, count: int) -> str:
        """Return the Python expression string that creates the RNG seed buffer.

        Backends can override to customize seed generation (e.g. for devices
        that don't support int64 randint).
        """
        return f"inductor_prims.seeds({count}, torch.accelerator.current_accelerator())"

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
        """The argument list of the generated launch call: ``args`` (the kernel's
        positional arguments) followed by ``launcher_keyword_args``.
        ``tensor_host_args`` / ``sorted_args`` let a backend add host-side tensor
        metadata; kernels with RNG ops are rejected by default."""
        if has_rng_ops:
            raise exc.BackendUnsupported(self.name, "RNG ops")
        return [*args, *self.launcher_keyword_args(config, has_barrier=has_barrier)]

    # -- runtime hooks (``helion.runtime.kernel``) ---------------------------
    # Each hook sits at one fixed position of the bind / render / compile
    # sequence; the defaults do nothing.

    def on_bind(
        self,
        bound: BoundKernel[Any],
        args: tuple[object, ...],
        *,
        rewrite_ast: bool,
    ) -> None:
        """Plan backend-owned rewrites of a kernel being bound.

        Called from ``BoundKernel.__init__`` after its ``CompileEnvironment``
        exists and before the host function is traced; ``rewrite_ast`` is the
        bind's flag of the same name.
        """
        return None

    def refuses_a_row_inside_lanes(self, refusal: Exception) -> bool:
        """Whether ``refusal`` is of a config that keeps a reduction persistent inside
        the lanes of another slice, where the backend has no lowering for it, and has one
        for the reduction in chunks.  (``BoundKernel.render_rolled_fallback`` renders the
        config in that form.)"""
        return False

    def after_bind(self, bound: BoundKernel[Any], args: tuple[object, ...]) -> None:
        """Check a traced binding against ``args``, outside its compile environment.

        Called once at the end of ``BoundKernel.__init__``, after the host
        function is traced and the compiler seeds are generated, with no compile
        environment active (a check may bind the kernel again in an environment of
        its own); it may raise to refuse the binding.
        """
        return None

    def host_structural_facts(
        self, host_function: HostFunction, config_spec: ConfigSpec
    ) -> None:
        """Record structural facts about the traced host function on the spec.

        Called once per bind, inside the compile environment and before the
        compiler seeds are generated, so seeds and heuristics read final facts.
        """
        return None

    def before_codegen(self, bound: BoundKernel[Any], config: Config) -> None:
        """Runs in ``BoundKernel.to_code`` right before ``generate_ast``."""
        return None

    def after_codegen(self, bound: BoundKernel[Any], config: Config) -> None:
        """Runs in ``BoundKernel.to_code`` after a successful render, once the
        guarded input facts are published, or, on a backend whose renders
        start alike (``renders_start_alike``), once they are taken, still
        in the environment and under the compile lock, before they are
        published; backends register the specializations their generated
        code depends on here."""
        return None

    def renders_start_alike(self) -> bool:
        """Whether every render of a bound kernel starts from the shape facts
        its first render started from (``BoundKernel._start_codegen``): the
        guards a render records key the binding but don't reach the renders
        after it, so a config's code doesn't depend on what was rendered
        before it.  Only for a backend that renders in this process alone: a
        render worker's guards stay in the worker, and the pool's check of a
        worker's source (``render_pool.shape_env_state``) and the guard facts
        published for it come from this process's state (KNOWN_GAPS.md,
        to-code-specializes-sizes-for-later-configs)."""
        return False

    def render_registers_specializations(self) -> bool:
        """Whether the backend's code generation hooks (``before_codegen``,
        ``after_codegen``) register specializations on the bound kernel,
        which loading a render worker's source would miss: no render runs
        them (``after_compile`` runs for a loaded source too).

        A config whose source came from a render worker is then rendered again
        in this process before it runs for real
        (``BoundKernel.prime_rendered_code``). Otherwise the kernel loaded
        from the worker's source is the one that runs, as one rendered here
        would: the autotuner hands over only a source this process would
        render now, from a render that left the state later renders are known
        to read as it was (``render_pool.shape_env_state``), and the process
        publishes the guard facts itself.
        """
        return True

    def after_compile(self, bound: BoundKernel[Any], config: Config) -> None:
        """Runs in ``BoundKernel.compile_config`` whenever a compiled callable
        is handed out (fresh or from the in-memory cache)."""
        return None

    def guard_launches(
        self, bound: BoundKernel[Any], run: Callable[..., Any]
    ) -> Callable[..., Any]:
        """Runs in ``BoundKernel.set_config`` on the compiled callable that
        the bound kernel is about to launch its calls by: the callable that
        it launches them by instead. A backend returns ``run`` behind what it
        asks of every call of this bind; the generated code is not its to
        change here."""
        return run

    def after_failed_search(
        self, bound: BoundKernel[Any], args: Sequence[object]
    ) -> None:
        """Runs in ``BoundKernel.autotune`` when the search over ``args``
        ended without a config (``exc.InvalidConfig``, ``exc.NoConfigFound``):
        none of the configs that it compiled for ``bound`` ran on them.  A
        backend keys here what the code of those configs shows to set
        ``args`` apart from the binding, as it does for a config compiled to
        run; ``autotune`` then searches on the binding that the kernel gives
        for ``args`` where that is another one, and raises the error where
        it is not.  Not called after an unrecoverable error or in a
        distributed search, where the error is raised as it is."""
        return None

    def render_record(self, bound: BoundKernel[Any], config: Config) -> object:
        """Runs in a render worker (``autotuner.render_pool``) once it has
        generated the code of ``config``: what that code generation recorded
        on the worker's copy of ``bound`` and the searching process is to
        know with the source, or None.  It is pickled with the source, and
        ``adopt_render_record`` takes it in the searching process."""
        return None

    def compile_in_render_worker(
        self,
        bound: BoundKernel[Any],
        config: Config,
        code: str,
        args: Sequence[object],
    ) -> None:
        """Runs in a render worker (``autotuner.render_pool``) once the source
        ``code`` of ``config`` is on its way to the searching process: whatever of
        the config's compile the worker can leave in a cache that the process
        which times the config reads.  ``args`` are the search's arguments: the
        worker reads their types and layouts, not their values, and does not call
        the driver.  Where this raises, the timing process compiles as without
        it."""
        return

    def adopt_render_record(
        self, bound: BoundKernel[Any], config: Config, record: object
    ) -> None:
        """Runs in ``BoundKernel.compile_config`` when it loads the source
        that a render worker made for ``config`` instead of generating it,
        with the worker's ``render_record`` when that is not None."""
        return None

    def decorator_settings(self, settings: Settings) -> list[str]:
        """Extra ``name=value`` parts of the ``@helion.kernel`` repro decorator.

        Resolved from ``settings.backend`` (not from a compile environment) by
        ``BoundKernel.format_kernel_decorator``; the parts follow ``config``,
        ``static_shapes`` and ``index_dtype`` in the printed decorator.
        """
        return []

    def structural_policy_type(self) -> type[StructuralPolicy] | None:
        """The backend's structural policy class, or None when its config
        schema does not depend on Settings (see
        :mod:`helion.runtime.structural_policy`)."""
        return None

    # -- strategy factories and the autotune entry point -----------------------

    def create_program_ids(
        self, fn: DeviceFunction, pid_type: str, block_ids: list[int]
    ) -> ProgramIDs | None:
        """A backend-owned program-id strategy for the grid ``block_ids``
        under ``pid_type``, or ``None`` to use the generic strategies.

        Called by ``BlockSizeTileStrategy.select_pid_strategy`` after the
        compact-worklist and ``xyz`` selections; the result is wrapped by
        ``L2GroupingProgramIDs`` like any generic strategy.
        """
        return None

    def create_loop_strategy(
        self, fn: DeviceFunction, block_ids: list[int], config: Config
    ) -> TileStrategy:
        """The ``TileStrategy`` driving the device loop over ``block_ids`` under
        ``config``: flattened when the first block size is flattened, else N-D
        with the loop order and L2 grouping of ``config``.  Backends with their
        own strategies override this."""
        from .compile_environment import CompileEnvironment
        from .tile_strategy import FlattenedTileStrategy
        from .tile_strategy import NDTileStrategy

        env = CompileEnvironment.current()
        block_size_infos = [env.block_sizes[i] for i in block_ids]
        loop_order = env.config_spec.loop_orders.config_get_for_tile(
            config.loop_orders, block_ids
        ) or [*range(len(block_ids))]
        l2_grouping = env.config_spec.l2_groupings.config_get(
            config.l2_groupings, block_ids[0], 1
        )

        if block_size_infos[0].is_flattened(config):
            block_size = functools.reduce(  # pyrefly: ignore[incompatible-overload-residual]
                operator.mul,
                [bs.from_config_assert(config) for bs in block_size_infos],
            )
            return FlattenedTileStrategy(
                fn,
                block_ids,
                block_size=block_size,
                loop_order=loop_order,
            )

        return NDTileStrategy(
            fn,
            block_ids,
            block_size=[bs.from_config_assert(config) for bs in block_size_infos],
            loop_order=loop_order,
            l2_grouping=l2_grouping,
        )

    def create_reduction_strategy(
        self,
        fn: DeviceFunction,
        block_id: int,
        reduction_loop: int | None,
    ) -> TileStrategy:
        """Create a reduction strategy for the given block dimension.

        Analogous to create_loop_strategy() but for reduction dimensions.
        Backends can override to return backend-specific strategy subclasses.
        """
        from .reduction_strategy import LoopedReductionStrategy
        from .reduction_strategy import PersistentReductionStrategy

        if reduction_loop is None:
            return PersistentReductionStrategy(fn, block_id)
        return LoopedReductionStrategy(fn, block_id, reduction_loop)

    def create_block_reduction_strategy(
        self,
        state: CodegenState,
        block_id: int,
    ) -> BlockReductionStrategy:
        """Create the strategy for a reduction over a tile block rather than a
        reduction dimension.

        Backends can override to return a subclass.
        """
        from .reduction_strategy import BlockReductionStrategy

        return BlockReductionStrategy(state, block_id)

    def reduction_emitter(
        self, strategy: ReductionStrategy
    ) -> ReductionEmitter[Any] | None:
        """The backend's emitter for ``strategy`` (``ReductionStrategy.emitter``).

        A thread-level backend returns the object that plans the reduction's
        thread layout and emits its cross-thread combines; ``None`` leaves
        every hook of the generic strategy classes on their default path.
        """
        return None

    def lower_owned_lane_loop(self, codegen: GenerateAST) -> None:
        """Lower the owned lane loops of a finished root body in place.

        Runs when ``GenerateAST`` leaves a root loop, after the persistent
        wrapper and before dead-code elimination, over
        ``codegen.device_function.body``.  A backend whose reduction
        strategies leave ownership markers inside per-thread lane loops
        rewrites them here (the two-pass accumulate / finalize / consume
        split, the lane / serial-loop interchange, the chunk-recurrence
        hoist); the default leaves the body as rendered.
        """
        return None

    @with_own_settings
    def autotune(
        self,
        bound_kernel: BoundKernel[Any],
        args: Sequence[object],
        *,
        force: bool = True,
        **kwargs: object,
    ) -> Config:
        """Run autotuning to find the best configuration.

        This default implementation handles:
        - Using a single provided config directly
        - Searching over finite predetermined configs
        - Running a full search algorithm

        Inside ``base_cache.without_a_search`` it launches nothing: it returns what a
        search would find in the autotune cache, else it raises ``NoConfigFound``.

        Subclasses can override to customize behavior (e.g., disabling
        precompile for backends that don't support it).
        """
        force = force or bound_kernel.settings.force_autotune

        # Backends without a precompile pool keep only the fork mode, and only
        # when they render candidates in forked workers instead.
        bound_kernel.settings.autotune_precompile = autotune_precompile_mode(
            self, bound_kernel.settings.autotune_precompile
        )

        from ..autotuner.base_cache import AutotuneCacheBase
        from ..autotuner.base_cache import is_search_off
        from ..autotuner.benchmark_provider import _SEARCHED_CASES
        from ..autotuner.benchmark_provider import _MultiShapeAutotuneArgs
        from ..autotuner.benchmark_provider import _outside_of_the_search

        # ``Kernel.autotune_multi`` asks the hook for unsearched configs of
        # each of its bindings, the anchor among them: for its carrier this
        # call returns what it selects, without the hook.
        multi = isinstance(args, _MultiShapeAutotuneArgs)

        if multi and bound_kernel.kernel._fixed_config_kind(force=force) == "default":
            # The default as the spec builds it.
            return bound_kernel.config_spec.default_config()
        # A default the overrides change is reported, as the selections below.
        config = bound_kernel._fixed_config(force=force, report=True)
        if config is not None:
            return config
        # The application's own configs: the fastest is compiled as written.
        written = bound_kernel.kernel._selects_given_config(force=force)
        if written:
            # We have finite predetermined configs, no need to precompile
            bound_kernel.settings.autotune_precompile = None

            from ..autotuner import FiniteSearch

            autotuner = FiniteSearch(bound_kernel, args, bound_kernel.configs)
        else:
            bound_kernel.settings.check_autotuning_disabled()
            with _outside_of_the_search():
                autotuner = bound_kernel.settings.autotuner_fn(
                    bound_kernel, args, **kwargs
                )
        searched = _SEARCHED_CASES.get()
        if searched is not None and searched.tunes(bound_kernel):
            searched.run_by(autotuner)
        if is_search_off.get():
            if not isinstance(autotuner, AutotuneCacheBase):
                raise exc.NoConfigFound(": the autotuner has no cache")
            config = autotuner.autotune(skip_cache=force)
        elif bound_kernel.settings.autotune_handoff:
            from ..autotuner.handoff_pipeline import autotune_with_handoff

            config = autotune_with_handoff(autotuner, skip_cache=force)
        else:
            config = autotuner.autotune(skip_cache=force)
        if written or multi:
            return config
        # The autotuner searched under the kernel's overrides, or it read the
        # config back from a cache or from tuning data, which no search under
        # those overrides need have written. The built-in caches answer for
        # their hits themselves; this covers an autotuner of the
        # application's own.
        return bound_kernel._unsearched_config(config, report=True)

    @staticmethod
    def map_dot_precision(precision: DotPrecision) -> str:
        """Map Helion dot precision to backend-specific precision string.

        Default implementation maps to Triton-compatible precision values.
        """
        triton_precision_by_dot_precision = {
            "default": "tf32",
            "high": "tf32x3",
            "highest": "ieee",
            "tf32": "tf32",
            "tf32x3": "tf32x3",
            "ieee": "ieee",
        }
        return triton_precision_by_dot_precision.get(precision, "")


def _largest_divisor_at_most(size: int, limit: int) -> int:
    # For small limits the descending scan is already bounded.
    if size and limit > 64:
        size = abs(size)
        if limit >= size:
            return size
        root = math.isqrt(size)
        if root < limit:
            # A large divisor fits only if its smaller partner is at least
            # ceil(size / limit). Scan those partners once in quotient order.
            first = (size + limit - 1) // limit
            for partner in range(first, root + 1):
                if size % partner == 0:
                    return size // partner
            # No partner already checked divides size. The largest remaining
            # divisor is the first one below that interval.
            limit = first - 1
    for divisor in range(limit, 0, -1):
        if size % divisor == 0:
            return divisor
    return 1


def _loop_contains_matmul(
    fn: DeviceFunction,
    block_ids: list[int],
) -> bool:
    """Whether the device loop over ``block_ids`` (nested for-loops included)
    calls an aten matmul or ``hl.dot``."""
    from ..language._decorators import is_api_func
    from .device_ir import iter_loop_graph_nodes

    matmul_targets = {
        torch.ops.aten.mm.default,
        torch.ops.aten.addmm.default,
        torch.ops.aten.bmm.default,
        torch.ops.aten.baddbmm.default,
    }
    return any(
        node.op == "call_function"
        and (
            node.target in matmul_targets
            or (is_api_func(node.target) and node.target.__name__ == "dot")
        )
        for node in iter_loop_graph_nodes(fn, block_ids)
    )


def _active_loop_block_ids(fn: DeviceFunction) -> set[int]:
    from .device_ir import ForLoopGraphInfo
    from .host_function import HostFunction

    device_ir = HostFunction.current().device_ir
    active: set[int] = {
        block_id for block_ids in device_ir.grid_block_ids for block_id in block_ids
    }
    for graph_info in fn.codegen.codegen_graphs:
        if isinstance(graph_info, ForLoopGraphInfo):
            active.update(graph_info.block_ids)
    return active


def autotune_precompile_mode(
    backend: Backend, requested: PrecompileMode
) -> PrecompileMode:
    """The ``autotune_precompile`` mode ``backend`` honours.

    A backend with a precompile pool takes the setting as is. One without
    keeps ``"fork"`` only to render candidates in forked workers
    (``Backend.supports_parallel_render``); ``"spawn"`` has no equivalent
    there and turns into ``None`` like any other mode. A function rather
    than a method so any object with ``supports_precompile`` (test doubles
    included) can stand in for a backend that has a pool.
    """
    if backend.supports_precompile():
        return requested
    if requested == "fork" and backend.supports_parallel_render():
        return "fork"
    return None
