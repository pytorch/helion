from __future__ import annotations

import ast
import builtins
from collections import defaultdict
import contextlib
import dataclasses
import enum
import itertools
import logging
import math
import struct
import threading
from typing import TYPE_CHECKING
from typing import Any
from typing import NamedTuple
from typing import Protocol
from typing import TypeVar
from typing import cast

import sympy
import torch
from torch._dynamo.source import TensorProperty
from torch._dynamo.source import TensorPropertySource
from torch._inductor.utils import device_supports_fp64
from torch.fx.graph import _Namespace
from torch.utils._sympy.functions import ToFloat
from torch.utils._sympy.value_ranges import ValueRanges
from torch.utils._sympy.value_ranges import bound_sympy

from .. import exc
from .._compat import get_tensor_descriptor_fn_name
from .._compat import is_hip
from .._utils import indexing_uses_tensor_descriptor
from .ast_extension import ExtendedAST
from .ast_extension import clone_ast
from .ast_extension import create
from .ast_extension import create_arg
from .ast_extension import create_arguments
from .ast_extension import expr_from_string
from .ast_extension import statement_from_string
from .ast_read_writes import ReadWrites
from .ast_read_writes import ast_rename
from .ast_read_writes import dead_assignment_elimination
from .ast_read_writes import dead_expression_elimination
from .ast_read_writes import dead_lane_loop_elimination
from .backend_registry import all_reserved_launch_param_names
from .compile_environment import CompileEnvironment
from .compile_environment import _to_sympy
from .host_function import FLOAT_ROUNDINGS
from .host_function import FloatSymbol
from .host_function import HostFunction
from .host_function import NoCurrentFunction
from .host_function import float_rounding
from .host_function import named_symbol
from .lane_loop_context import LaneLoopContext
from .output_header import reserved_names
from .runtime_tensor_guards import tensor_pairs_with_proven_disjoint_storage
from .scalar_expressions import OrderedFloat
from .scalar_expressions import OrderedFloatValue
from .scalar_expressions import device_float_expr
from .scalar_expressions import double_tunable_expr
from .scalar_expressions import host_tunable_operands
from .scalar_expressions import mixed_tunable_float
from .source_location import SyntheticLocation
from .variable_origin import BlockSizeOrigin
from .variable_origin import BlockSizeValueOrigin
from .variable_origin import GridOrigin
from .variable_origin import NameOrigin
from .variable_origin import Origin
from .variable_origin import ScalarArithmeticOrigin
from .variable_origin import ScalarRoundingOrigin
from .variable_origin import TensorSizeOrigin
from .variable_origin import TensorStorageOffsetOrigin
from .variable_origin import TensorStrideOrigin
from .variable_origin import TileBeginOrigin
from .variable_origin import TileExtentOrigin
from .variable_origin import guarded_arithmetic
from .variable_origin import integer_arithmetic

if TYPE_CHECKING:
    from collections.abc import Mapping

    from ..runtime.config import Config
    from ..runtime.config import IndexingLiteral
    from .cross_loop_codegen import PeerState
    from .cross_loop_dsmem import DsmemTransport
    from .cross_loop_scheduler import CrossLoopDispatchMode
    from .cross_loop_timeline import Timeline
    from .cute.bounded_cache_codegen import BoundedCacheRequest
    from .cute.device_state import CuteDeviceFunctionState
    from .device_ir import GraphInfo
    from .device_ir import HelperFunctionGraphInfo
    from .generate_ast import GenerateAST
    from .indexing_strategy import IndexingStrategy
    from .inductor_lowering_extra import HostScalarCheck
    from .inductor_lowering_extra import ScaleExpression
    from .program_id import ProgramIDs
    from .tile_dependency import Range
    from .tile_dependency import TileDependencyGraph
    from .tile_dependency import _Evaluator
    from .tile_dispatch import TileStrategyDispatch
    from .triton.distributed_ops import InbandPoll
    from .triton.gluon_ring import RingLowering
    from .triton.gluon_ring import SlotLayout
    from helion._compiler.pallas.dma import DmaResources
    from helion._compiler.pallas.ordered_carry import CarryBoundaryTile
    from helion._compiler.pallas.ordered_carry import CarryScratchKey
    from helion._compiler.pallas.plan_tiling import DimensionTiling
    from helion._compiler.pallas.plan_tiling import GridScalarIndex

    _P = TypeVar("_P", bound="TensorPropertyArg")

    class _TLS(Protocol):
        functions: list[DeviceFunction]


tls: _TLS = cast("_TLS", threading.local())
log: logging.Logger = logging.getLogger(__name__)


FLAT_GRID_ELEMENT_LIMIT = (
    "flattened root grid count exceeds signed Int64 before dividing by the tile width"
)


class _ModuleHelperName(str):
    """Identifier on compiler-owned AST fields until raw inline code has been emitted."""

    __slots__ = ()


#: The libdevice functions the Triton backend imports by name for
#: ``fast_math`` (``TritonBackend.library_imports``, ``libdevice_import``).
_LIBDEVICE_IMPORTS = frozenset({"fast_expf", "fast_dividef"})


def compiler_libdevice_function(name: str) -> str | None:
    """The libdevice function (``fast_expf``, ``fast_dividef``) that a call
    of ``name`` in the device code is the compiler's own call of, the
    fast_math exp's wrapper counting as ``fast_expf``; None for any other
    call.

    The compiler calls them by those names, except where ``libdevice_import``
    and the exp's wrapper reserve other names, recording the function each
    calls (``reserve_module_helper_name``): in a kernel with raw
    ``hl.inline_triton`` code these are markers (``_ModuleHelperName``); in
    one without, plain names, which only the compiler calls there.  A plain
    call of a name in a kernel with raw code may be that code's own: its
    local ``fast_expf`` can be ``tl.atomic_add``, and so can a local spelled
    like a reserved name.
    """
    # Each of those names is the function's name or a reserved name that
    # ends in it and underscores; other calls need no device function.
    if not name.rstrip("_").endswith(tuple(_LIBDEVICE_IMPORTS)):
        return None
    owner = DeviceFunction.current().codegen.device_function
    if isinstance(name, _ModuleHelperName) or not owner._has_raw_inline:
        if function := owner._libdevice_helpers.get(name):
            return function
    if name not in _LIBDEVICE_IMPORTS or name in owner._raw_inline_names:
        return None
    return name


#: The module helpers that only compute, under the names that the compiler
#: prefers for them (``compiler_pure_helper``): the copies of Helion's
#: persistent argreduce wrappers (``_copied_argreduce_helpers`` in
#: ``triton/backend.py``).
_PURE_HELPERS = frozenset(
    {"_helion_argreduce_max_with_index", "_helion_argreduce_min_with_index"}
)


def compiler_pure_helper(name: str) -> bool:
    """Whether a call of ``name`` in the device code is the compiler's own
    call of a module helper that it reserved as one that only computes
    (``reserve_module_helper_name``), which a cross-loop dry pass runs
    unchanged: the copies of Helion's persistent argreduce wrappers.  As
    for ``compiler_libdevice_function``, a plain call of a name in a kernel
    with raw ``hl.inline_triton`` code may be that code's own."""
    # Each reserved name is one of those names and underscores; other calls
    # need no device function.
    if name.rstrip("_") not in _PURE_HELPERS:
        return False
    owner = DeviceFunction.current().codegen.device_function
    if isinstance(name, _ModuleHelperName) or not owner._has_raw_inline:
        return name in owner._pure_helpers
    return False


class RingFallback(exc.Base):
    """The gluon ring cannot lower ``feature`` of this kernel (the ring itself,
    "ring", by default): regenerate it without that feature
    (``gluon_ring.GluonRegeneration``, ``gluon_ring.RING_FEATURES``)."""

    def __init__(self, message: str = "", feature: str = "ring") -> None:
        super().__init__(message)
        self.feature = feature

    def report(self) -> str:
        return f"gluon ring {self.feature} fallback: {self}"


class AccRingsShort(exc.Base):
    """The gluon ring's accumulator rings overfill tensor memory: regenerate the
    kernel with the dots each step issues on a ring each (``groups``: their
    step groups, ``RingLowering._step_groups``, took more), else with the
    rings merged as ``plan`` says (``RingLowering._acc_plan``), or without a
    plan, with its per-step dots issued from the body."""

    def __init__(
        self, plan: dict[object, tuple[object, str, str]] | None, groups: bool = False
    ) -> None:
        super().__init__(
            "each per-step dot on a ring of its own"
            if groups
            else "accumulator rings merged per row class"
            if plan is not None
            else "per-step dots issue from the body"
        )
        self.plan = plan
        self.groups = groups

    def report(self) -> str:
        return f"gluon ring: {self}"


def _exact_thread_block_dims(
    tile_strategy: TileStrategyDispatch,
) -> tuple[int, int, int] | None:
    """Return a proven-static launch shape, or ``None`` when inference fails.

    ``None`` as well when a launch axis is sized by a kernel argument
    (``TileStrategyDispatch.symbolic_thread_axes``) or claimed outside the
    strategies by a free ``hl.arange`` dim
    (``TileStrategyDispatch.synthetic_thread_axes``): the static shape holds
    a one for it, and a pass proving bounds from that one (the lane-tile
    bounds simplifier erased the leader guard ``cute.arch.thread_idx()[axis]
    == 0`` of an atomic beside the axis, which then ran once per thread of
    it) would prove the wrong thing.
    """

    try:
        if tile_strategy.symbolic_thread_axes():
            return None
        thread_dims = tile_strategy.thread_block_dims()
        if len(thread_dims) != 3 or any(
            not isinstance(dim, (int, sympy.Integer)) for dim in thread_dims
        ):
            return None
        result = int(thread_dims[0]), int(thread_dims[1]), int(thread_dims[2])
    except (TypeError, ValueError):
        # A sympy extent that is not an integer (``int()`` of a symbolic
        # thread count); every other failure of the strategies surfaces.
        return None
    if not all(dim > 0 for dim in result) or tile_strategy.synthetic_thread_axes():
        return None
    return result


@dataclasses.dataclass
class DeviceBodyContext:
    """What ``Backend.finalize_device_body`` / ``finalize_kernel_def`` see.

    The expressions ``DeviceFunction.codegen_function_def`` computed before
    handing the rendered kernel body to the backend, passed through as they
    are; the backend derives its frozen facts from them once per render
    (the CuTe ``PassContext``).  ``args`` is the kernel signature at the
    pre-rename hook; the hook returns the parameters it appends.
    ``constexpr_values`` carries the pre-rename stage's result (the static
    integer value of each constexpr name that has one) to the post-rename
    stage, and
    ``pass_context`` the backend's frozen facts (opaque to core).
    ``body_start`` is the index of the first statement of the traced device
    body; the statements before it are the entry markers when the backend
    ``places_pdl_markers``, then the ``scalar_arg_preamble`` statements, then
    the device function's own preamble (e.g. persistent program-id setup).
    """

    device_function: DeviceFunction
    args: tuple[ast.arg, ...]
    param_args: list[Argument]
    sorted_arguments: list[Argument]
    constexpr_to_inline: list[ConstExprArg]
    wrapper_only_params: list[str]
    bounded_cache_request: BoundedCacheRequest | None
    constexpr_values: dict[str, int] = dataclasses.field(default_factory=dict)
    pass_context: object | None = None
    body_start: int = 0


class VarInfo(NamedTuple):
    """Information about a variable derived from a sympy expression."""

    name: str
    fx_node: torch.fx.Node


def find_block_size_symbols(
    expr: sympy.Expr,
) -> tuple[dict[sympy.Symbol, int], set[sympy.Symbol]]:
    """
    Find block size symbols in a sympy expression.

    Returns:
        tuple of (block_size_mapping, non_block_size_symbols) where:
        - block_size_mapping: dict mapping block size symbols to their block_id
        - non_block_size_symbols: set of symbols that are NOT block sizes
    """
    if not isinstance(expr, sympy.Expr):
        return {}, set()

    hf = HostFunction.current()
    block_sizes = {}
    non_block_size_symbols = set()

    for symbol in expr.free_symbols:
        origin_info = hf.expr_to_origin.get(symbol)
        if origin_info is None or not isinstance(origin_info.origin, BlockSizeOrigin):
            # pyrefly: ignore [bad-argument-type]
            non_block_size_symbols.add(symbol)
        else:
            # pyrefly: ignore [unsupported-operation]
            block_sizes[symbol] = origin_info.origin.block_id

    # pyrefly: ignore[bad-return]
    return block_sizes, non_block_size_symbols


def substitute_configured_block_sizes(expr: sympy.Expr, config: Config) -> sympy.Expr:
    """Substitute only block-size symbols fixed by this config, without hints.

    Runtime size symbols remain symbolic. This also works before the device
    function's strategies exist, when Metal budgets their thread counts.
    """
    env = CompileEnvironment.current()
    block_symbols, _ = find_block_size_symbols(expr)
    values = {
        symbol: sympy.Integer(size)
        for symbol, block_id in block_symbols.items()
        if isinstance(size := env.block_sizes[block_id].from_config(config), int)
    }
    return expr.xreplace(values)


def contains_only_block_size_symbols(expr: sympy.Expr) -> bool:
    """Check if expression contains only block size symbols (no other variables)."""
    _, non_block = find_block_size_symbols(expr)
    return len(non_block) == 0


@dataclasses.dataclass
class Argument:
    name: str  # in the device function

    def host_str(self) -> str:
        raise NotImplementedError

    def arg_def_node(self) -> ast.arg:
        return create_arg(self.name)

    def sort_key(self) -> tuple[object, ...]:
        return (_sort_order[type(self)],)


@dataclasses.dataclass
class TensorArg(Argument):
    fake_value: torch.Tensor
    _host_str: str | None

    def host_str(self) -> str:
        if self._host_str is None:
            raise RuntimeError("TensorArg has no host representation")
        return self._host_str


@dataclasses.dataclass
class TensorDescriptorArg(TensorArg):
    # Permutation applied to make stride==1 dimension last
    permutation: list[int] | None = None
    # Per-tensor-dim (raw_bound_var, desc_bound_var) for device descriptors
    # with folded dynamic bounds, where desc_bound_var = max(raw_bound_var, 1).
    dynamic_bound_vars: dict[int, tuple[str, str]] = dataclasses.field(
        default_factory=dict
    )

    def host_str(self) -> str:
        if self._host_str is None:
            raise RuntimeError(
                "TensorDescriptorArg is device-only and has no host representation"
            )
        return self._host_str

    @property
    def inverse_permutation(self) -> list[int]:
        """Get the inverse permutation to undo the applied permutation."""
        if (permutation := self.permutation) is None:
            raise RuntimeError("TensorDescriptorArg.permutation is None")
        inverse_perm = [0] * len(permutation)
        for i, p in enumerate(permutation):
            inverse_perm[p] = i
        return inverse_perm


@dataclasses.dataclass
class TensorPropertyArg(Argument):
    tensor_arg: TensorArg
    dim: int

    def sort_key(self) -> tuple[object, ...]:
        return (_sort_order[type(self)], self.tensor_arg.name, self.dim)


class TensorSizeArg(TensorPropertyArg):
    def host_str(self) -> str:
        return f"{self.tensor_arg.host_str()}.size({self.dim})"


class TensorStrideArg(TensorPropertyArg):
    def host_str(self) -> str:
        return f"{self.tensor_arg.host_str()}.stride({self.dim})"


@dataclasses.dataclass
class NumericArgument(Argument):
    _host_str: str

    def host_str(self) -> str:
        return self._host_str


class ConstExprArg(NumericArgument):
    def arg_def_node(self) -> ast.arg:
        return create_arg(
            self.name, CompileEnvironment.current().backend.constexpr_type
        )


@dataclasses.dataclass
class SymbolArgument(NumericArgument):
    pass


class StaticShape(Argument):
    def __init__(self, val: int) -> None:
        super().__init__(repr(val))


_sort_order: dict[type[Argument], int] = {
    TensorDescriptorArg: 0,
    TensorArg: 0,
    TensorSizeArg: 1,
    TensorStrideArg: 2,
    SymbolArgument: 3,
    ConstExprArg: 4,
}


@dataclasses.dataclass
class SyncRole:
    """A scheduler synchronization statement, by the name it assigns: what later
    lowerings (the ring's partition slicer) keep, drop or rewrite."""

    # wait: dependency waits (spins, their syncs and fences); release:
    # publications (pushes, their syncs and drains), which order no later load;
    # launch: per-launch state read at entry and rewritten at exit; claim: a
    # claimed task loop's claim; poll: in-band mailbox reads and their vote,
    # which order only the reads of the mailbox they return; stamp: a
    # megakernel_timeline stamp, which orders nothing; cluster: a dsmem transport's
    # exchange (``cross_loop_dsmem``: shared memory and DSMEM only), which
    # orders no global memory either.
    kind: str
    # A wait's covered obligations: the allocations whose accesses, reads or
    # writes, it orders (``_covering``; None: every access; one no tensor
    # argument names makes it order every access too, ``gluon_ring._orders``).
    covers: frozenset[int] | None = None
    # A covering wait that also orders its root's barrier publication (whose
    # waiters rely on it transitively): the publishing partition keeps it.
    publication: bool = False
    # A zero-valued wait token feeding task PIDs.
    zero: bool = False
    # A CTA barrier's own proxy fence (``cta_barrier``): it orders the CTA's own
    # accesses around the barrier, no dependency on another root's writes.
    local: bool = False
    # The wait as a one-warp partition runs it, free of the body's tensor
    # layouts (None: as emitted).
    scalar: ast.stmt | None = None


@dataclasses.dataclass
class ScratchArg:
    """A scratch memory buffer allocated in device memory (e.g., VMEM on TPU).

    Pallas uses "vmem" (default) for vectors, "smem" for scalar loop
    state and "dma_semaphore" for transfers.
    """

    name: str
    shape: tuple[int | torch.SymInt, ...]
    dtype: torch.dtype | None  # None for semaphores
    scratch_type: str = "vmem"
    shape_sources: tuple[tuple[torch.Tensor, int] | None, ...] | None = None


def _is_literal_constexpr(arg: ConstExprArg) -> bool:
    """Check if a constexpr arg has a known literal value that can be inlined at module level."""
    host_str = arg.host_str()
    if host_str == arg.name:
        return False
    try:
        ast.literal_eval(host_str)
        return True
    except (ValueError, SyntaxError):
        return False


class PallasMemorySpace(enum.Enum):
    """TPU memory space for Pallas tensors."""

    HBM = "hbm"  # Pipeline body tensors (DMA)
    SMEM = "smem"  # Scalar-only access
    VMEM = "vmem"  # Vector/slice access (default)


def _selects_tma_access(config: Config) -> bool:
    """Whether the config may lower some global access through TMA (async proxy).

    Decided before codegen, since a handoff can be emitted before the access.
    Over-reports: fact slots do not always match codegen's memory-op slots.
    """
    # mxfp8 imports the language ops, which import this module.
    from .mxfp8 import native_packed_mxfp8_kernel

    env = CompileEnvironment.current()
    capability = env.config_spec.target_device_capability
    if (
        not env.backend.uses_triton_compiler
        or env.device.type != "cuda"
        or is_hip()
        or capability is None
        or capability < (9, 0)
    ):
        return False
    return (
        indexing_uses_tensor_descriptor(config.atomic_indexing)
        or (
            indexing_uses_tensor_descriptor(config.indexing)
            and any(2 <= fact.ndim <= 5 for fact in env.config_spec.memory_op_facts)
        )
        # The native packed MXFP8 lowering loads and stores through TMA
        # whatever ``indexing`` says (``triton/packed_mxfp8.py``).
        or native_packed_mxfp8_kernel(env, HostFunction.current().device_ir.graphs)
    )


def constexpr_condition(
    test: object, config: Config, *, tunables: bool = False
) -> bool | None:
    """Resolve a control-flow test to a concrete bool for ``config``.

    Block sizes are symbolic during the (single) frontend pass but become
    concrete integers per-config at codegen time.  A branch condition that
    depends only on block sizes (and other constants) is therefore a
    compile-time constant here, even though it could not be folded earlier.
    Substituting the config's block sizes lets us decide the branch and emit
    only the live side, which is what makes shape-divergent branches legal.

    With ``tunables``, a test reading the config's tunables
    (``hl.register_tunable``, a ``tl.constexpr`` of the generated code) is
    decided too, as Triton folds it.

    Returns the concrete bool, or ``None`` if the test is not a compile-time
    constant for this config (e.g. it depends on a runtime value).
    """
    if isinstance(test, (bool, int)):
        return bool(test)
    if not isinstance(test, torch.SymBool):
        return None
    # NB: a boolean expression (And/Or/Relational) is a sympy.Basic but not a
    # sympy.Expr, so we classify its free symbols directly rather than via
    # find_block_size_symbols (which only handles sympy.Expr).
    expr = test._sympy_()
    if not isinstance(expr, sympy.Basic):
        return None
    env = CompileEnvironment.current()
    hf = HostFunction.current()
    subs: dict[sympy.Basic, sympy.Basic] = {}
    if tunables:
        # A Boolean one has no value expression: ``Eq(u0, 1)`` stands for it.
        for (name, _), value in env.tunable_values.items():
            if isinstance(value, torch.SymBool):
                for symbol in value._sympy_().free_symbols & expr.free_symbols:
                    subs[symbol] = sympy.Integer(bool(config[name]))
    for symbol in expr.free_symbols - subs.keys():
        if tunables and symbol in env.config_value_expressions:
            subs[symbol] = sympy.Integer(
                env.config_value_expressions[symbol].evaluate(config)
            )
            continue
        origin_info = hf.expr_to_origin.get(symbol)
        if origin_info is None or not isinstance(origin_info.origin, BlockSizeOrigin):
            return None
        value = env.block_sizes[origin_info.origin.block_id].from_config(config)
        if not isinstance(value, int):
            return None
        subs[symbol] = sympy.Integer(value)
    resolved = expr.xreplace(subs)
    if resolved.free_symbols:
        return None
    return bool(resolved)


def constexpr_taken_graph_id(
    if_node: torch.fx.Node, config: Config, *, tunables: bool = False
) -> int | None:
    """The graph id of the side an ``_if`` node takes when its test is a
    constant for ``config`` (``constexpr_condition``), or ``None`` when the
    test is decided at runtime."""
    test, if_graph_id, else_graph_id, *_ = if_node.args
    taken = constexpr_condition(
        test.meta["val"] if isinstance(test, torch.fx.Node) else test,
        config,
        tunables=tunables,
    )
    if taken is None:
        return None
    return cast("int", if_graph_id if taken else else_graph_id)


class DeviceFunction:
    def __init__(
        self,
        name: str,
        config: Config,
        codegen: GenerateAST,
    ) -> None:
        super().__init__()
        self.name = name
        self.config = config
        self.codegen = codegen
        # A megakernel lowers its hl.barrier() calls to root barriers (its
        # 'barrier' pipeline sets this again for its grid barriers).
        graph = HostFunction.current().device_ir.tile_dependency_graph
        self.has_barrier = CompileEnvironment.current().has_barrier and not (
            graph is not None and graph.barrier_starts
        )
        self.uses_async_proxy_global = _selects_tma_access(config)
        # Set when the kernel's packed MXFP8 dot loads every operand and scale
        # word through a descriptor (``triton/packed_mxfp8.py``), with the
        # bytes of one stage of its operand ring.
        self.packed_mxfp8_whole_dot = False
        self.packed_mxfp8_stage_bytes = 0
        self._async_store_drained = False
        self._tma_store_warp_specialized = False
        # ``index_range``'s evaluator and the config's values of its symbols.
        self._index_evaluator: _Evaluator | None = None
        self._index_values: dict[sympy.Basic, sympy.Expr] = {}
        self.arguments: list[Argument] = []
        self.preamble: list[ast.AST] = []
        self.body: list[ast.AST] = []
        # The pre-wait loops' entry loop (``ForEachProgramID.codegen_pre_wait``):
        # it runs before the grid wait, ahead of the preamble.
        self.pre_wait: list[ast.stmt] = []
        # Its statements as emitted (with the preamble ones it reads), which
        # a ring lifts out of its partitions (``gluon_ring``).
        self.pre_wait_block: list[ast.stmt] = []
        self._grid_length_checks: set[str] = set()
        self._host_grid_operands: dict[sympy.Expr, str] = {}
        self.replayed_roundings: set[ast.AST] = set()
        # Filled on demand for integer casts in this render. Graph copies
        # and their traced originals can have different users.
        self.holds_bfloat16: bool | None = None
        self.bf16_ancestors: dict[torch.fx.Graph, set[torch.fx.Node]] = {}
        # What the lowering of a node read in place of an operand
        # (``Backend.exchanged_node_operands``).
        self.exchanged_operands: dict[torch.fx.Node, dict[torch.fx.Node, ast.AST]] = {}
        self._scale_values: dict[tuple[ScaleExpression, str | None], str] = {}
        self._scalar_doubles: dict[str, str] = {}
        self.quotient_arguments: dict[sympy.Basic, str] = {}
        self._scalar_failures: dict[str, str] = {}
        self._floating_reads: dict[sympy.Expr, NumericArgument] = {}
        self._host_arithmetic: dict[tuple[str, str | None], str] = {}
        self._arithmetic_names: dict[tuple[int, str | None], str] = {}
        self.signed_host_grid_bounds: set[sympy.Expr] = set()
        self.host_grid_size_exprs: set[sympy.Expr] = set()
        self._device_grid_products: dict[sympy.Expr, str] = {}
        self._tensor_args: dict[torch.Tensor, TensorArg] = {}
        # By (tensor, box, swizzle, host-built, gather_rows[, scope_id, bounds_key]).
        self._tensor_descriptor_args: dict[tuple[object, ...], TensorDescriptorArg] = {}
        # Retain statement-list containers keyed by ``id(target_stmts)`` so
        # transient lists (e.g. ``wrapped_body``) cannot be GC'd and have their
        # id reused by a later scope while ``DeviceFunction`` is alive.
        self._descriptor_scope_stmts: dict[int, list[ast.AST]] = {}
        self.prefetch_map_args: dict[tuple[torch.Tensor, tuple[int, ...]], str] = {}
        self._expr_args: dict[sympy.Expr, NumericArgument] = {}
        self._constexpr_exprs: set[sympy.Expr] = set()
        self._constexpr_args: dict[str, ConstExprArg] = {}
        self._constexpr_host_defs: set[str] = set()
        self._scratch_args: list[ScratchArg] = []
        self.wrapper_only_params: list[str] = []
        # Optional parameter annotations of wrapper-only params (e.g. TMA
        # descriptors passed as ``cutlass.GridConstant[...]``).
        self.wrapper_only_param_annotations: dict[str, str] = {}
        self._tensor_properties: dict[tuple[object, ...], TensorPropertyArg] = {}
        self._unique_counter: dict[str, itertools.count[int]] = defaultdict(
            itertools.count
        )
        self.pid: ProgramIDs | None = None
        self.namespace: _Namespace = _Namespace()
        self._inline_module_names: frozenset[str] | None = None
        self.inline_triton_sources: set[str] = set()
        self._has_raw_inline = False
        self._raw_inline_names: set[str] = set()
        # Whether a snippet of ``hl.inline_triton`` is more than arithmetic.
        self.has_snippet_beyond_arithmetic = False
        self._module_helper_markers: dict[str, _ModuleHelperName] = {}
        # The libdevice function each reserved helper name calls
        # (``compiler_libdevice_function``).
        self._libdevice_helpers: dict[str, str] = {}
        # The reserved helper names that only compute (``compiler_pure_helper``).
        self._pure_helpers: set[str] = set()
        self.namespace._used_names.update(reserved_names())
        self.namespace._used_names.update(
            CompileEnvironment.current().backend.reserved_device_names()
        )

        self.namespace._used_names.update(all_reserved_launch_param_names())
        self.namespace._used_names.update(
            x.removeprefix("_triton_config_")
            for x in config
            if x.startswith("_triton_config_")
        )
        self._variable_renames: dict[str, list[str]] = {}
        # The FX value of each merged variable (``merge_variable_names``).
        self.merged_values: dict[str, object] = {}
        self.dce_vars: list[str] = []
        # Arg names referenced only by fusion placeholder strings
        # (<STORE_OUTPUT_*>, <LOAD_INPUT_*>), not by the AST body.
        # DCE would incorrectly strip them without this exemption.
        self.placeholder_args: set[str] = set()
        # Sourceless prologue params (e.g. ones_like) that are fully inlined
        # by the prologue hook.  These should be DCE'd away and also removed
        # from the host function signature (populated by _codegen_prologue_fusion).
        self.sourceless_prologue_params: set[str] = set()
        self.block_size_var_cache: dict[tuple[int, ...], str] = {}
        self.expr_to_var_info: dict[sympy.Expr, VarInfo] = {}
        self.deferred_rdim_defs: list[tuple[str, sympy.Expr]] = []
        # The backend's per-device-function state (``Backend.new_device_state``);
        # ``cute_state`` is the CuTe backend's typed view of it.
        self.backend_state: object | None = (
            CompileEnvironment.current().backend.new_device_state(config)
        )
        # The lane loop of each block a per-thread tile strategy or a
        # vectorizable reduction strategy owns, keyed by block id
        # (``lane_loop_context.py``); the strategy that opens the loop
        # registers it (``register_lane``) and fills it in.
        self.lane_contexts: dict[int, LaneLoopContext] = {}

        from .helper_function import HelperFunctionManager

        self.helper_manager = HelperFunctionManager()
        self.reads_libdevice = False
        self.reads_fast_libdevice = False

        from .tile_dispatch import TileStrategyDispatch

        self.tile_strategy: TileStrategyDispatch = TileStrategyDispatch(self, config)

        # Store indexing config to lazily create strategies per load/store
        self._indexing_config = config.indexing
        self.indexing_strategies: list[IndexingStrategy] = []

        # Atomic indexing config (separate from load/store indexing)
        self._atomic_indexing_config = config.atomic_indexing
        self.atomic_indexing_strategies: list[IndexingStrategy] = []
        self.atomic_op_index = 0

        self.rng_seed_count = 0
        self.device_load_index = 0
        self.device_load_cache_modifier_index = 0
        self.device_store_index = 0
        self.device_store_cache_modifier_index = 0
        # Single counter for both loads and stores for indexing assignment
        self.device_memory_op_index = 0
        self.captured_load_slots: dict[torch.fx.Node, tuple[int, int, int]] = {}
        self.epilogue_subtile_store_indices: dict[str, int] = {}
        self.epilogue_subtile_atomic_indices: dict[str, int] = {}
        self.rng_seed_buffer_param_name = None
        self.requires_nvshmem = False
        self.requires_collective_id = False
        self.requires_remote_copy = False
        # Descriptor lifecycle operations may live in nested control-flow
        # graphs. Backends resolve them through this compiler-owned table.
        self.remote_copy_descriptors: dict[int, object] = {}
        # Triton/NVSHMEM receive completion is hidden from the frontend. The
        # lowering appends one compiler-managed signal-pad pointer to the kernel
        # signature and assigns one slot per receive-wait descriptor.
        self.triton_unbounded_uint64_axes: set[str] = set()
        self.triton_remote_copy_signal_arg: str | None = None
        self.triton_remote_copy_signal_dst: str | None = None
        self.triton_remote_copy_signal_slots = 0
        # Triton peer barriers use a separate compiler-owned symmetric signal
        # pad because they do not necessarily have a remote-copy destination.
        self.triton_remote_barrier_signal_arg: str | None = None
        self.triton_remote_barrier_signal_slots = 0
        # NVSHMEM takes pointer sources. Computed Triton tiles are materialized
        # into compiler-owned global scratch before the transfer starts.
        self.triton_remote_copy_scratch_args: list[str] = []
        self.triton_remote_copy_scratch_specs: list[tuple[str, str]] = []
        # Compiler-owned state that must persist across launches (for example,
        # epoch-scaled tile-dependency counters). The Triton launcher allocates it
        # once per kernel/device/stream and appends it to the kernel arguments.
        # A symmetric spec also appends the per-rank base pointer table.
        self.triton_persistent_state_args: list[str] = []
        self.triton_persistent_state_specs: list[tuple[str, str, str, bool]] = []
        # The megakernel_timeline stamps of a cross-loop schedule, and the names
        # whose statement returns once a scheduler spin is done (where its
        # ready stamps go).
        self.timeline: Timeline | None = None
        self.spin_ends: set[str] = set()
        # Cross-rank transport state (cross_loop_codegen.peer_state), the polls
        # awaiting their first use, the inband accesses emitted so far, and the
        # done-word asm of each root with inband scatter stores.
        self.peer_state: PeerState | None = None
        # The peer edges, done roots and keyed peer counters' relations of the
        # schedule (TileDependencyGraph.rank_digest).
        self.peer_counter_facts: tuple[object, ...] = ()
        self.inband_polls: list[InbandPoll] = []
        self.inband_access_ids: set[int] = set()
        self.inband_scatter_done: dict[int, str] = {}
        # The dependency graph under this config's transports
        # (``cross_loop_codegen.tagged_codegen_graph``).
        self.codegen_dependency_graph: TileDependencyGraph | None = None
        # The roots before which the megakernel codegen ran hl.prefetch_code()
        # (``CompileEnvironment.prefetch_code_sites``); the others run at entry.
        self.prefetch_code_placed: set[int] = set()
        # The transposes whose loads emit the tile transposed themselves, so
        # they pass it through (Triton's ``transposed_dot_loads``:
        # ``memory_ops._dot_operand_load_order``).
        self.load_folded_permutes: set[torch.fx.Node] = set()
        # Each TMA load site's tensor-descriptor argument and resolved eviction
        # policy ("" for none), in emission order (``tma_cache_policy_statement``).
        self.tma_load_sites: list[tuple[str, str]] = []
        # How the megakernel schedule dispatches its tasks (None: barrier phases
        # or no megakernel schedule): static and claimed dispatch run each
        # resident root's tasks as a block of their own on a resident persistent
        # grid; dynamic packet dispatch launches a program per task.
        self.cross_loop_dispatch: CrossLoopDispatchMode | None = None
        # The root graphs (``device_ir.root_ids``) of whose tasks a worker of the
        # megakernel schedule runs at most one a launch: resident roots of one
        # wave under static or claimed dispatch (a worker's first task is its
        # only one), in no claim group (a group's worker may run any of its
        # roots' tasks) and no cluster transport (replicated producers step by
        # the cluster size; other cluster roles are conservatively left out).
        # The ring sizes its accumulator rings by them (``gluon_ring._acc_depth``).
        self.single_task_roots: frozenset[int] = frozenset()
        # Cross-grid polling is safe in isolation only when the required worker
        # cohort can reside together. The launcher validates exact compiled
        # occupancy, but does not reserve capacity against concurrent streams.
        self.triton_minimum_resident_programs: str | None = None
        # Opaque tile bodies can be outlined behind Triton helper boundaries.
        # Most helpers are inlined; selected scheduling regions remain
        # ``noinline`` to bound register lifetimes in the fused kernel.
        self.triton_outlined_helpers: list[
            tuple[str, tuple[str, ...], tuple[ast.stmt, ...], bool]
        ] = []
        self.triton_outlined_helper_constexprs: dict[str, int] = {}
        # The scheduler's synchronization statements, by the names they assign.
        self.sync_roles: dict[str, SyncRole] = {}
        # The loads this config carries in launch clusters, by access id
        # (``cross_loop_dsmem.dsmem_transports``; None until first asked).
        self.dsmem: dict[int, DsmemTransport] | None = None
        # The scheduler's end-of-launch rewrites of the launch state it reads
        # (the "launch" sync roles), in program order.
        self.launch_writes: list[ast.stmt] = []
        # Whether the body runs the trigger ``hl.pdl_launch_dependents()``
        # placed between loops (``CompileEnvironment.pdl_trigger_root``) rather
        # than the exit.
        self.pdl_trigger_placed = False
        self.ring: RingLowering | None = None
        env = CompileEnvironment.current()
        if env.backend_name == "gluon" and "ring" not in env.ring_off:
            # Gluon requires Triton >= 3.8: import only on the gluon backend.
            from ..autotuner.config_spec import ring_depth
            from .triton.gluon_ring import RingLowering

            if ring_depth(config, env.backend_name):
                self.ring = RingLowering(self)
        # Per-backend codegen state for this function, keyed by backend name
        # (covered by helion.backend_api; see docs/api/backend_api.md).
        self.backend_codegen_state: dict[str, Any] = {}
        # Pallas: id(fake_tensor) → [DimensionTiling], recorded during `plan_tiling`
        self.pallas_tensor_dim_tilings: dict[int, list[DimensionTiling]] = {}
        # Pallas: tensor dimensions selected by scalar metadata indexed by one
        # outer grid axis. The launcher scalar-prefetches the metadata and uses
        # it directly in the selected tensor's BlockSpec index map.
        self.pallas_grid_scalar_indices: dict[int, dict[int, GridScalarIndex]] = {}
        # Track Pallas remote-copy operands by tensor and storage identity. The
        # storage key keeps views of the same allocation consistent across
        # nested control-flow graphs.
        self.pallas_remote_copy_tensor_ids: set[int] = set()
        self.pallas_remote_copy_storage_ids: set[int] = set()
        # Read-only inputs selected for explicit local HBM-to-VMEM DMA at
        # their load sites, rather than launcher-managed VMEM BlockSpecs.
        self.pallas_direct_hbm_load_tensor_ids: set[int] = set()
        self.pallas_hoisted_direct_dma_copy_names: set[str] = set()
        # Body-local ``torch.empty`` tensors that are read and written but do
        # not escape the kernel return can live entirely in compiler-managed
        # VMEM scratch instead of becoming hidden HBM in/out arguments.
        self.pallas_internal_scratch_storage_names: dict[int, str] = {}
        # Pallas: id(fake_tensor) → memory space, determined during
        # tracing (HBM for pipeline) and codegen (SMEM for scalar access).
        # NOTE: Currently each tensor can only have one memory space.
        # If a tensor needs both SMEM (scalar access) and VMEM (slice
        # access), it will need tensor duplication — passing the same
        # data as two separate args in different memory spaces. This
        # dict would then need to support multiple entries per tensor
        # or the tensor would get distinct arg IDs per memory space.
        self.pallas_memory_space: dict[int, PallasMemorySpace] = {}
        # Root-grid memory operations routed through explicit DMA resources.
        # Inner-loop schedulers keep iteration-specific bindings on loop state.
        self.pallas_grid_dma_bindings: dict[torch.fx.Node, DmaResources] = {}
        # Pallas: VMEM bytes of the largest emit_pipeline's own block buffers.
        # emit_pipeline allocates them inside the kernel, so the launcher's
        # VMEM estimate cannot see them unless codegen passes them along.
        self.pallas_pipeline_vmem_bytes: int = 0
        # Pallas: id(fake_tensor) → {dim: {block_id: extra_pad}} for dims
        # using pl.ds() that may need host-side padding.  A dim can be tiled
        # by several loops (e.g. a reduction loop then an elementwise loop),
        # each with its own block size, so every block_id is kept.
        self.pallas_pad_info: dict[int, dict[int, dict[int, int]]] = {}
        # Pallas: ref names of the tensors that a store or an atomic writes
        # with a new axis (``None``) in its subscript, and of those that two
        # nested loops each stage through a DMA scratch
        # (``pallas/codegen.note_new_axis_write``).
        self.pallas_new_axis_writes: set[str] = set()
        self.pallas_staged_twice: set[str] = set()
        # Pallas ordered carry: jagged row block_id -> CarryBoundaryTile.  Filled by
        # the inner-loop codegen when the tile is a legal map axis; read by
        # the store codegen to stitch the boundary across neighbouring groups.
        self.carry_tiles: dict[int, CarryBoundaryTile] = {}
        # Pallas: jagged tile block_id -> proven runtime-window alignment.
        self.aligned_tiles: dict[int, int] = {}
        # CarryScratchKey(row block_id, output name) -> carry scratch var name.
        # One scratch per output buffer (a tile may feed several stores),
        # allocated at the store.
        self.carry_scratch: dict[CarryScratchKey, str] = {}
        # Pallas: jagged row block_id -> whether loads may leave its unowned
        # rows unmasked (``ordered_carry.unowned_rows_never_stored``).
        self.unmasked_row_tiles: dict[int, bool] = {}

    def mark_pallas_remote_copy_operand(self, tensor: torch.Tensor) -> None:
        self.pallas_remote_copy_tensor_ids.add(id(tensor))
        self.pallas_remote_copy_storage_ids.add(id(tensor.untyped_storage()))

    def is_pallas_remote_copy_operand(self, tensor: torch.Tensor) -> bool:
        return (
            id(tensor) in self.pallas_remote_copy_tensor_ids
            or id(tensor.untyped_storage()) in self.pallas_remote_copy_storage_ids
        )

    def is_pallas_direct_hbm_load(self, tensor: torch.Tensor) -> bool:
        return id(tensor) in self.pallas_direct_hbm_load_tensor_ids

    def pallas_internal_scratch_name(self, tensor: torch.Tensor) -> str | None:
        return self.pallas_internal_scratch_storage_names.get(
            id(tensor.untyped_storage())
        )

    def pallas_tensor_ref_name(self, tensor: torch.Tensor) -> str:
        scratch = self.pallas_internal_scratch_name(tensor)
        return scratch if scratch is not None else self.tensor_arg(tensor).name

    def allocate_store_index(self) -> int:
        """Bump store counters and return the indexing strategy slot."""
        self.device_store_index += 1
        idx = self.device_memory_op_index
        self.device_memory_op_index += 1
        return idx

    def get_indexing_strategy(self, index: int) -> IndexingStrategy:
        from .indexing_strategy import IndexingStrategy
        from .indexing_strategy import PointerIndexingStrategy

        # Expand strategies list if needed
        while len(self.indexing_strategies) <= index:
            idx = len(self.indexing_strategies)

            if isinstance(self._indexing_config, str):
                # Single string: all loads/stores use the same strategy
                if not self.indexing_strategies:
                    strategy = IndexingStrategy.select(self._indexing_config)
                else:
                    strategy = self.indexing_strategies[0]
            elif isinstance(self._indexing_config, list) and self._indexing_config:
                # List: one strategy per load/store
                assert idx < len(self._indexing_config), (
                    f"Load/Store operation {idx} exceeds indexing config length "
                    f"{len(self._indexing_config)}. Please specify indexing for all loads and stores."
                )
                strategy = IndexingStrategy.select(self._indexing_config[idx])
            else:
                # Empty/default: use pointer
                strategy = PointerIndexingStrategy()

            self.indexing_strategies.append(strategy)

        return self.indexing_strategies[index]

    def get_atomic_indexing_strategy(self, index: int) -> IndexingStrategy:
        from .indexing_strategy import IndexingStrategy
        from .indexing_strategy import PointerIndexingStrategy

        while len(self.atomic_indexing_strategies) <= index:
            idx = len(self.atomic_indexing_strategies)

            if isinstance(self._atomic_indexing_config, str):
                if not self.atomic_indexing_strategies:
                    strategy = IndexingStrategy.select(self._atomic_indexing_config)
                else:
                    strategy = self.atomic_indexing_strategies[0]
            elif (
                isinstance(self._atomic_indexing_config, list)
                and self._atomic_indexing_config
            ):
                assert idx < len(self._atomic_indexing_config), (
                    f"Atomic operation {idx} exceeds atomic_indexing config length "
                    f"{len(self._atomic_indexing_config)}. Please specify atomic_indexing for all atomic ops."
                )
                strategy = IndexingStrategy.select(self._atomic_indexing_config[idx])
            else:
                strategy = PointerIndexingStrategy()

            self.atomic_indexing_strategies.append(strategy)

        return self.atomic_indexing_strategies[index]

    def prefetch_indexing(self, index: int) -> IndexingLiteral:
        """The form ``prefetch_indexing`` gives the prefetch in slot ``index``:
        a single string applies to every prefetch; omitted, "pointer"."""
        config = self.config.prefetch_indexing
        if isinstance(config, str):
            form = config
        elif not config:
            return "pointer"
        else:
            assert index < len(config), (
                f"Prefetch operation {index} exceeds prefetch_indexing config "
                f"length {len(config)}. Please specify prefetch_indexing for all "
                "prefetches."
            )
            form = config[index]
        if form not in ("pointer", "tensor_descriptor"):
            raise RuntimeError(
                f"Invalid prefetch_indexing: {form!r}, "
                "must be one of 'pointer', 'tensor_descriptor'"
            )
        return form

    def has_rng_ops(self) -> bool:
        """Check if this kernel uses any RNG operations."""
        return self.rng_seed_count > 0 and self.rng_seed_buffer_param_name is not None

    def reserve_rng_seed(self, seed_index: int) -> None:
        """Ensure the RNG seed buffer is available up to a specific index."""
        assert seed_index >= 0
        self.rng_seed_count = max(self.rng_seed_count, seed_index + 1)
        if self.rng_seed_buffer_param_name is None:
            # pyrefly: ignore [bad-assignment]
            self.rng_seed_buffer_param_name = self.new_var("rng_seed_buffer")

    def block_size_var(self, block_id: int) -> str | None:
        key = (block_id,)

        # Block size var could be used outside of a hl.tile loop, and at that point
        # no tile strategy has populated the cache yet, so we must lazily create
        # the constexpr argument here and lift it as device function argument;
        # later strategies will reuse the cached name or intentionally replace it
        # (e.g. flattened loops, reductions).
        if key not in self.block_size_var_cache:
            env = CompileEnvironment.current()
            block_value = env.block_sizes[block_id].from_config(self.config)

            if block_value is None:
                return None

            var_name = self.new_var(f"_BLOCK_SIZE_{block_id}")
            self.block_size_var_cache[key] = var_name
            self.constexpr_arg_with_host_def(var_name, block_value)

        return self.block_size_var_cache[key]

    def resolved_block_size(self, block_id: int) -> int | torch.SymInt | None:
        """Resolve a block_id to its concrete size for the current config."""
        env = CompileEnvironment.current()
        return env.block_sizes[block_id].from_config(self.config)

    def proven_sublane_alignment(self, block_id: int) -> int | None:
        """The sublane alignment that block_id's offsets are proven to satisfy.

        A bf16 window rounded down to 16 rows and stepped by a block of 32 is
        proven: every offset is 16, 48, 80, ... A block of 24 over the same
        window is not, since 40 and 64 are not multiples of 16. Neither is any
        dim without a recorded window, whose begin is an arbitrary runtime row.

        ``None`` means promise nothing.
        """
        sublane = self.aligned_tiles.get(block_id)
        if sublane is None:
            return None
        block = self.resolved_block_size(block_id)
        if not isinstance(block, int) or block % sublane != 0:
            return None
        return sublane

    def evaluate_constexpr_condition(
        self, test: object, *, tunables: bool = False
    ) -> bool | None:
        """``constexpr_condition`` for this function's config."""
        return constexpr_condition(test, self.config, tunables=tunables)

    def constexpr_taken_graph_id(
        self, if_node: torch.fx.Node, *, tunables: bool = False
    ) -> int | None:
        """The module's ``constexpr_taken_graph_id`` for this function's config."""
        return constexpr_taken_graph_id(if_node, self.config, tunables=tunables)

    def try_map_block_symbols_to_vars(self, expr: sympy.Expr) -> sympy.Expr | None:
        """Try to map all block size symbols in expression to their variable names.

        Returns:
            - The expression with symbols replaced if ALL symbols are block sizes and have variables
            - None if the expression contains non-block symbols or unmapped block symbols
        """
        block_mapping, non_block_symbols = find_block_size_symbols(expr)

        # Can't map if there are non-block symbols
        if non_block_symbols:
            return None

        # No symbols to map - return as-is
        if not block_mapping:
            return expr

        # Try to map all block symbols to their variables
        var_map = {}
        for symbol, block_id in block_mapping.items():
            block_var = self.block_size_var(block_id)
            if not block_var:
                # Can't map this block symbol - fail
                return None
            var_map[symbol] = sympy.Symbol(block_var, integer=True)

        # Successfully mapped all symbols
        # pyrefly: ignore [bad-return]
        return expr.xreplace(var_map)

    def merge_variable_names(self, a: str, b: str, value: object = None) -> None:
        """Give ``a`` and ``b`` one name in the end; ``value`` is the FX value
        of the merged variable."""
        name_group = [
            *self._variable_renames.get(a, [a]),
            *self._variable_renames.get(b, [b]),
        ]
        for n in name_group:
            self._variable_renames[n] = name_group
            self.merged_values[n] = value

    def variable_aliases(self, name: str) -> tuple[str, ...]:
        return tuple(self._variable_renames.get(name, [name]))

    def variable_renames(self) -> dict[str, str]:
        """Each merged variable name -> the name the final rename emits it as
        (the first of its group)."""
        return {name: aliases[0] for name, aliases in self._variable_renames.items()}

    @property
    def cute_state(self) -> CuteDeviceFunctionState:
        return cast("CuteDeviceFunctionState", self.backend_state)

    def register_lane(
        self, block_id: int, *, flat_multi: bool = False
    ) -> LaneLoopContext:
        """Open the lane-loop context of ``block_id`` for the strategy owning it."""
        context = LaneLoopContext(block_id, flat_multi=flat_multi)
        self.lane_contexts[block_id] = context
        return context

    def set_pid(self, pid: ProgramIDs) -> None:
        if self.pid is not None:
            raise exc.InvalidAPIUsage(
                "Multiple top-level grid loops are not supported with this config. "
                "Try using pid_type='persistent' or combining the loops into a single "
                "hl.tile/hl.grid call."
            )
        self.pid = pid

    def check_grid_length(self, length: str, live_siblings: list[str]) -> None:
        """An empty Cartesian product does not need its other coordinates."""
        backend = CompileEnvironment.current().backend
        ceiling = backend.uint64_expr(str(2**63 - 1))
        checks = [f"({length}) > {ceiling}", *live_siblings]
        self.check_grid_overflow(" and ".join(f"({check})" for check in checks))

    def has_host_grid_value(self, name: str) -> bool:
        return name in self._constexpr_host_defs

    def check_host_grid_count(
        self,
        count: str,
        message: str = "root grid count exceeds signed Int64",
    ) -> None:
        """Evaluate host-known products before native fixed-width arithmetic."""
        self.check_host_grid_error(f"({count}) > {2**63 - 1}", message)

    def check_host_grid_error(self, condition: str, message: str) -> None:
        if condition not in self._grid_length_checks:
            self._grid_length_checks.add(condition)
            error = (
                HostFunction.current()
                .import_from_module(vars(builtins), "OverflowError")
                .host_str()
            )
            self.codegen.host_statements.append(
                statement_from_string(
                    f"if {condition}:\n    raise {error}({message!r})"
                )
            )

    def check_grid_overflow(self, condition: str) -> None:
        self.check_grid_error(condition, "root grid count exceeds signed Int64")

    def check_grid_error(self, condition: str, message: str) -> None:
        backend = CompileEnvironment.current().backend
        if condition not in self._grid_length_checks:
            self._grid_length_checks.add(condition)
            self.preamble.append(
                statement_from_string(
                    f"if {condition}:\n    {backend.device_error_stmt(message)}"
                )
            )

    def host_grid_arg(self, prefix: str, host_expr: str) -> str:
        """Pass a Python range operand without repeating its arithmetic on the device."""
        name = self._host_var(prefix)
        self.host_constexpr_def(name, host_expr)
        self.arguments.append(SymbolArgument(name, name))
        return name

    def _host_var(self, prefix: str) -> str:
        """A temporary that cannot shadow a user name in the wrapper."""
        code = HostFunction.current().fn.__code__
        host_names = {
            *code.co_names,
            *code.co_varnames,
            *code.co_freevars,
            *code.co_cellvars,
        }
        name = self.new_var(prefix)
        while name in host_names:
            name = self.new_var(prefix)
        return name

    def root_grid_operand(self, expr: sympy.Expr, prefix: str) -> str:
        host_fn = HostFunction.current()
        host = host_fn.sympy_expr(expr, self.config)
        if isinstance(expr, sympy.Symbol) or not expr.free_symbols:
            return host
        origin = host_fn.expr_to_origin.get(expr)
        if origin is not None and origin.origin.is_host():
            # The original host scalar already carries the complete expression.
            # Keep its config specialization and ABI, including for derived grids.
            if expr not in self._host_grid_operands:
                self._host_grid_operands[expr] = self.sympy_expr(expr)
            return host
        if expr not in self._host_grid_operands:
            self._host_grid_operands[expr] = self.host_grid_arg(prefix, host)
        return self._host_grid_operands[expr]

    def grid_factor_product(self, left: str, right: str) -> str:
        backend = CompileEnvironment.current().backend
        return (
            f"({backend.cast_expr(left, backend.dtype_str(torch.int64))} * ({right}))"
        )

    def root_grid_product(self, left: sympy.Expr, right: sympy.Expr) -> sympy.Expr:
        product = sympy.Mul(left, right)
        # Render partial products before SymPy distributes a factor over a
        # captured compound bound. A zero product never needs a wide prefix.
        if (
            product not in (left, right)
            and CompileEnvironment.current().specialize_expr(product).free_symbols
        ):
            self._device_grid_products[product] = self.grid_factor_product(
                self.sympy_expr(left), self.sympy_expr(right)
            )
        return product

    def check_flat_grid_factors(self, factors: tuple[sympy.Expr | str, ...]) -> None:
        if all(
            not isinstance(axis, str) or self.has_host_grid_value(axis)
            for axis in factors
        ):
            host = HostFunction.current()
            sizes = [
                axis if isinstance(axis, str) else host.sympy_expr(axis, self.config)
                for axis in factors
            ]
            self.check_host_grid_count(
                " * ".join(f"({size})" for size in sizes), FLAT_GRID_ELEMENT_LIMIT
            )
            return
        backend = CompileEnvironment.current().backend
        sizes = [
            axis if isinstance(axis, str) else self.sympy_expr(axis) for axis in factors
        ]
        ceiling = backend.uint64_expr(str(2**63 - 1))
        live = [f"(({size}) != 0)" for size in sizes]
        prefix = sizes[0]
        for size in sizes[1:]:
            den = backend.uint64_expr(f"(({size}) + (({size}) == 0))")
            self.check_grid_error(
                " and ".join(
                    [f"({backend.uint64_expr(prefix)} > {ceiling} // {den})", *live]
                ),
                FLAT_GRID_ELEMENT_LIMIT,
            )
            prefix = self.grid_factor_product(prefix, size)

    def _resolve_for_config(
        self, expr: sympy.Expr
    ) -> tuple[sympy.Expr, sympy.Expr | int | float | bool]:
        """``expr`` simplified and specialized, and what this config makes of
        it: a number when the config's tunables settle it, else the
        expression with the config's constants in place."""
        env = CompileEnvironment.current()
        with contextlib.suppress(Exception):
            expr = env.shape_env.simplify(expr)
        expr = env.specialize_expr(expr)
        host = HostFunction.current()
        if env.tunable_symbols and expr.has(OrderedFloat):
            from .inductor_lowering_extra import reads_a_carried_value

            # In a nested loop the float is a fresh SSA copy. Only an
            # invariant copy still has the value selected ahead of the loop.
            state = host.compiler_state
            copies = {
                symbol: original
                for symbol in expr.free_symbols
                if isinstance(symbol, sympy.Symbol)
                and symbol in state.float_copies
                and (
                    env.is_tunable_expr(original := state.float_source_expr(symbol))
                    or env.backend.host_tunable_math
                    and host_tunable_operands(original)
                )
                and (
                    symbol in state.invariant_tunable_copies
                    or (info := self.expr_to_var_info.get(symbol)) is not None
                    and not reads_a_carried_value(info.fx_node, self.graph_infos())
                )
            }
            if copies:
                expr = expr.xreplace(copies)
            # An index such as m + ceil(h + 0.1 + 2.2) can still contain
            # a fully selected integer. Resolve that part before printing
            # the remaining runtime arithmetic.
            if not env.is_tunable_expr(expr):
                integers = {
                    part: sympy.Integer(value)
                    for part in expr.atoms(*FLOAT_ROUNDINGS)
                    if env.is_tunable_expr(part)
                    and isinstance(
                        value := host.resolve_tunable_expr(part, self.config), int
                    )
                }
                if integers:
                    expr = expr.xreplace(integers)
        resolved = host.resolve_tunable_expr(expr, self.config)
        if isinstance(resolved, (int, float, bool)):
            return expr, resolved
        return expr, env.config_constants(resolved, self.config)

    def _symbol_source(
        self, sym: sympy.Symbol
    ) -> int | float | bool | str | sympy.Symbol | None:
        """What stands for ``sym`` in generated code: the number that the
        config selects for it, the name of its device variable, the symbol
        itself when the host function has an origin for it (to be lifted),
        or None when nothing names it."""
        host = HostFunction.current()
        expr_to_origin = host.expr_to_origin
        selected = (
            host.resolve_tunable_expr(sym, self.config)
            if sym not in expr_to_origin
            else sym
        )
        if isinstance(selected, (int, float, bool)):
            return selected
        if sym in self.expr_to_var_info:
            return self.expr_to_var_info[sym].name
        if sym in expr_to_origin:
            return sym
        return None

    def sympy_expr(self, expr: sympy.Expr) -> str:
        if expr in self._device_grid_products:
            return self._device_grid_products[expr]
        if expr in self._host_grid_operands:
            return self._host_grid_operands[expr]
        env = CompileEnvironment.current()
        expr, constants = self._resolve_for_config(expr)
        if isinstance(constants, (int, float, bool)):
            return env.backend.scalar_literal_expr(constants)
        if not constants.free_symbols:
            return env.backend.sympy_printer_expr(constants)
        host = HostFunction.current()
        # A name for the whole expression passes its value in where the
        # config's values leave a symbol nothing names alone
        # (``HostFunction.sympy_expr``).
        if expr is not constants and expr in self.expr_to_var_info:
            return self.expr_to_var_info[expr].name
        if expr is not constants and host.reads_by_host_name(expr):
            return self._lift_sympy_arg(expr)
        expr = constants
        if expr in self.expr_to_var_info:
            return self.expr_to_var_info[expr].name
        if host.reads_by_host_name(expr):
            return self._lift_sympy_arg(expr)
        if env.backend.lowers_integer_powers:
            from .integer_power import prepare_integer_powers

            # Expressions already evaluated on the host or in a device local
            # need no new arithmetic. Prove integer powers only for the residual
            # expression that will actually be evaluated in this device scope.
            expr = prepare_integer_powers(expr, self)
        replacements: dict[sympy.Symbol, sympy.Symbol] = {}
        for sym in sorted(expr.free_symbols, key=lambda x: x.name):
            assert isinstance(sym, sympy.Symbol)
            source = self._symbol_source(sym)
            if (
                self.quotient_arguments
                and env.backend.uses_triton_compiler
                and (
                    not expr.is_Relational
                    or (mixed_tunable_float(expr) and env.backend.double_tunable_math)
                )
            ):
                # Do not widen only one operand of a comparison.
                # double_tunable_expr widens both operands together.
                # A tensor reader chooses its precision in config_float_operands.
                original = host.compiler_state.invariant_floats.get(sym, sym)
                if (
                    argument := self.quotient_arguments.get(original)
                ) is not None and device_supports_fp64(env.device):
                    source = self.scalar_double(argument)
            if (
                self._host_arithmetic
                and isinstance(source, str)
                and env.backend.codegen_name == "triton"
                and (info := host.expr_to_origin.get(sym)) is not None
                and integer_arithmetic(info.origin)
            ):
                # The launcher may have inferred int32 from this particular
                # integer, yet the next addition can overflow it.
                source = env.backend.cast_expr(
                    source, env.backend.dtype_str(torch.int64)
                )
            if isinstance(source, (int, float, bool)):
                # A selected constant cannot depend on an inner-loop alias:
                # lift_symnode may hoist this expression outside that loop.
                literal = f"({env.backend.scalar_literal_expr(source)})"
                replacements[sym] = (
                    FloatSymbol(literal)
                    if isinstance(source, float)
                    else named_symbol(sym, literal)
                )
            elif isinstance(source, str):
                replacements[sym] = named_symbol(sym, source)
            elif source is not None:
                replacements[sym] = named_symbol(sym, self._lift_sympy_arg(sym))
            elif (offset := self._input_offset_origin(sym)) is not None:
                replacements[sym] = named_symbol(sym, self.expr_arg(sym, offset).name)
            else:
                host.refuse_unnamed_root_loop_number(constants, sym, self.config)
                raise AssertionError(f"no origin found for {sym.name}")
        if (
            env.tunable_symbols
            and expr.has(OrderedFloat)
            and env.backend.host_tunable_math
        ):
            expr = self._host_tunable_expr(expr, replacements)
        render = env.backend.sympy_printer_expr
        if mixed_tunable_float(expr) and env.backend.double_tunable_math:
            render = double_tunable_expr
            if env.backend.uses_triton_compiler:
                # A quotient and a runtime float in the same ordered
                # expression need their original bits on both sides.
                for sym, value in replacements.items():
                    original = host.compiler_state.invariant_floats.get(sym, sym)
                    if (
                        isinstance(value, FloatSymbol)
                        and isinstance(original, sympy.Expr)
                        and (arg := self._expr_args.get(original)) is not None
                        and not isinstance(arg, ConstExprArg)
                    ):
                        replacements[sym] = FloatSymbol(
                            self.scalar_double(arg.host_str())
                        )
        # pyrefly: ignore [bad-argument-type]
        return render(expr.xreplace(replacements))

    def _ordered_host_arg(self, expr: sympy.Expr, text: str) -> str:
        if expr not in self._expr_args:
            # The launch can read the value more than once, e.g. to
            # choose the dtype of the scalar's one-element tensor.
            name = self._host_var("host_scalar")
            self.host_constexpr_def(name, text)
            arg = SymbolArgument(name, name)
            self._expr_args[expr] = arg
            self.arguments.append(arg)
        return self._expr_args[expr].name

    def _rounded_host_number(self, text: str, *, integer: bool) -> str:
        """A rounded value may outgrow the launch integer or even a double.

        Conversion happens ahead of device control flow. Don't raise on
        an unused conversion. Keep fitting integers exact across launch.
        """
        value = self.host_constexpr_def(self._host_var("rounded"), text)
        host = HostFunction.current()
        floating = host.import_from_module(vars(builtins), "float").host_str()
        inf = host.import_from_module(vars(math), "inf").host_str()
        # Halfway from the largest finite double to 2**1024. Python
        # rounds the tie up and raises on conversion to float.
        limit = "((1 << 1024) - (1 << 970))"
        cast_value = (
            f"({inf} if {value} >= {limit} else -{inf} if {value} <= -{limit} "
            f"else {floating}({value}))"
        )
        if integer:
            return f"({value} if -(1 << 63) <= {value} < (1 << 63) else {cast_value})"
        return cast_value

    def _ordered_host_text(self, expr: sympy.Basic) -> str:
        """Render arithmetic containing a rounding without narrowing it.

        Evaluate nested roundings before a comparison or sum. Keep each
        result in the wrapper until the whole expression is evaluated.
        A nonfinite operand in a skipped branch must not raise here.
        """
        host = HostFunction.current()
        if (
            isinstance(expr, sympy.Symbol)
            and (info := host.expr_to_origin.get(expr)) is not None
            and guarded_arithmetic(info.origin)
        ):
            # A conditional integer read can be skipped while the
            # expression that needs this number still runs. Use the
            # guarded Python value before either argument narrows it.
            number = self._host_arithmetic_value(info.origin, None)
            return f"({number} if {number} is not None else 0)"
        if not expr.has(*FLOAT_ROUNDINGS, ToFloat) and not any(
            (source := host.expr_to_origin.get(sym)) is not None
            and guarded_arithmetic(source.origin)
            for sym in expr.free_symbols
        ):
            # The host printer renders a square as multiplication.
            # Float ** can raise where the authored product gives inf.
            return host.sympy_expr(cast("sympy.Expr", expr), self.config)
        if (rounding := FLOAT_ROUNDINGS.get(type(expr))) is not None:
            value = self._host_var("round_operand")
            self.host_constexpr_def(value, self._ordered_host_text(expr.args[0]))
            module = builtins if rounding == "round" else math
            fn = host.import_from_module(vars(module), rounding).host_str()
            finite = host.import_from_module(vars(math), "isfinite").host_str()
            return f"({fn}({value}) if {finite}({value}) else {value})"
        if isinstance(expr, ToFloat):
            return self._rounded_host_number(
                self._ordered_host_text(expr.args[0]), integer=False
            )
        if isinstance(expr, sympy.Pow):
            # A guarded or converted operand cannot go through the
            # usual host printer. Evaluate the base once and retain its
            # multiplication semantics even when the product overflows.
            base = self._ordered_host_text(expr.base)
            value = self.host_constexpr_def(self._host_var("factor"), base)
            assert isinstance(expr.exp, sympy.Integer) and expr.exp >= 0
            # pyrefly: ignore [missing-attribute]
            if expr.base.is_integer is True:
                return f"({value} ** {expr.exp})"
            count = int(expr.exp)
            if count == 2:
                return f"({value} * {value})"
            prod = host.import_from_module(vars(math), "prod").host_str()
            repeat = host.import_from_module(vars(itertools), "repeat").host_str()
            return f"{prod}({repeat}({value}, {count}))"
        if isinstance(expr, (sympy.Add, sympy.Mul)):
            op = " + " if isinstance(expr, sympy.Add) else " * "
            return (
                "("
                + op.join(f"({self._ordered_host_text(item)})" for item in expr.args)
                + ")"
            )
        if isinstance(expr, OrderedFloat):
            op = expr.sign
        elif isinstance(
            expr, (sympy.Lt, sympy.Gt, sympy.Le, sympy.Ge, sympy.Eq, sympy.Ne)
        ):
            op = expr.rel_op
        else:
            return host.sympy_expr(cast("sympy.Expr", expr), self.config)
        a, b = expr.args
        return f"(({self._ordered_host_text(a)}) {op} ({self._ordered_host_text(b)}))"

    def _host_tunable_expr(
        self, expr: sympy.Expr, names: dict[sympy.Symbol, sympy.Symbol]
    ) -> sympy.Expr:
        """Compute uniform tunable arithmetic before the fp32 launch.

        Only hoist non-raising arithmetic. A grid coordinate, carry or
        division must stay on device. For those keep the former symbolic
        simplification, since executing each intermediate in fp32 can
        lose even an exactly representable input to (s + h) - h.
        """
        host = HostFunction.current()
        env = CompileEnvironment.current()
        replacements: dict[sympy.Basic, sympy.Basic] = {}
        parts = sympy.preorder_traversal(expr)
        for part in parts:
            # A comparison or rounding must observe the double too.
            # For example 1 + 2**-25 lands exactly on 1 in fp32.
            if (
                isinstance(
                    part, (sympy.Lt, sympy.Gt, sympy.Le, sympy.Ge, sympy.Eq, sympy.Ne)
                )
                and part.has(OrderedFloat)
                and all(map(host_tunable_operands, part.args))
            ):
                comparison = cast("sympy.Expr", part)
                test = self._ordered_host_text(comparison)
                name = self._ordered_host_arg(comparison, f"1 if {test} else 0")
                replacements[part] = sympy.Ne(sympy.Symbol(name, integer=True), 0)
                parts.skip()
                continue
            if (
                type(part) in FLOAT_ROUNDINGS
                and isinstance(part.args[0], OrderedFloat)
                or isinstance(part, (sympy.Add, sympy.Mul, sympy.Pow))
                and part.has(OrderedFloat)
                and part.has(*FLOAT_ROUNDINGS)
            ) and host_tunable_operands(part):
                # A rounding or integer expression over one can lose low
                # bits on an fp32 launch. Keep fitting integers exact.
                integer = not env.backend.host_tunable_roundings_as_float
                if part in self._expr_args:
                    name = self._expr_args[part].name
                else:
                    text = self._ordered_host_text(part)
                    name = self._ordered_host_arg(
                        part, self._rounded_host_number(text, integer=integer)
                    )
                # The fallback for a nonfinite or oversized value is a
                # float. Preserve an integer type for integer operations.
                # On Pallas a runtime rounding stays floating point, since
                # a TPU scalar can only hold 32 bits and a float consumer
                # can still use the larger values.
                if integer:
                    name = env.backend.cast_expr(
                        name, env.backend.dtype_str(torch.int64)
                    )
                    replacements[part] = sympy.Symbol(name, integer=True)
                else:
                    replacements[part] = OrderedFloatValue(name)
                parts.skip()
                continue
            if not isinstance(part, OrderedFloat):
                continue
            parts.skip()
            if part in replacements:
                continue
            if isinstance(
                number := host.resolve_tunable_expr(part, self.config), float
            ):
                text = env.backend.scalar_literal_expr(number)
            elif host_tunable_operands(part):
                text = self._ordered_host_arg(part, self._ordered_host_text(part))
            else:
                text = device_float_expr(part, names, self.config)
            replacements[part] = OrderedFloatValue(f"({text})")
        return cast("sympy.Expr", expr.xreplace(replacements))

    @staticmethod
    def _input_offset_origin(sym: sympy.Symbol) -> TensorStorageOffsetOrigin | None:
        # A device computation can take the current input offset as a scalar
        # argument. Do not publish the fake's symbol as a host constant:
        # a block size rewritten in terms of it still has no valid source.
        env = CompileEnvironment.current()
        sources = env.shape_env.var_to_sources.get(sym)
        if (
            sources
            and isinstance(prop := sources[0], TensorPropertySource)
            and prop.prop is TensorProperty.STORAGE_OFFSET
        ):
            host = HostFunction.current()
            for tensor, source in env.input_sources.items():
                if (
                    source == prop.base
                    and (origin := host.tensor_to_origin.get(tensor)) is not None
                    and origin.is_host()
                    and isinstance(value := tensor.storage_offset(), torch.SymInt)
                    and value.node.expr == sym
                ):
                    return TensorStorageOffsetOrigin(
                        host.compiler_state.input_layout_origins.get(tensor, origin)
                    )
        return None

    def unnamed_symbols(self, expr: sympy.Expr) -> list[sympy.Symbol]:
        """Symbols without a source for a block size. A runtime offset
        argument that ``sympy_expr`` can lift for a device computation
        cannot provide a compile-time block size."""
        if expr in self._device_grid_products or expr in self._host_grid_operands:
            # ``sympy_expr`` prints these by the name it recorded for them.
            return []
        expr, constants = self._resolve_for_config(expr)
        if isinstance(constants, (int, float, bool)):
            return []
        expr_to_origin = HostFunction.current().expr_to_origin
        if any(
            whole in self.expr_to_var_info or whole in expr_to_origin
            for whole in (expr, constants)
        ):
            return []
        unnamed: list[sympy.Symbol] = []
        for sym in sorted(constants.free_symbols, key=lambda x: x.name):
            assert isinstance(sym, sympy.Symbol)
            if self._symbol_source(sym) is None:
                unnamed.append(sym)
        return unnamed

    def _lift_sympy_arg(self, expr: sympy.Expr) -> str:
        env = CompileEnvironment.current()
        origin = HostFunction.current().expr_to_origin[expr]
        if isinstance(origin.origin, TensorSizeOrigin):
            if origin.origin.is_argument() and origin.origin.needs_rename():
                # A lifted cell may supply only a size. Do not pass its
                # tensor as a device argument just to read that scalar.
                return self.expr_arg(expr, origin.origin).name
            # A size the config fixes (``out.size(1)`` of ``torch.empty([m,
            # helion.next_power_of_2(foo)])``) is its value under the config:
            # a shape needs a constant, which the size argument is not.
            expression = env.config_value_expression(expr)
            if expression is not None:
                value = (
                    expression
                    if isinstance(expression, int)
                    else expression.evaluate(self.config)
                )
                return env.backend.sympy_printer_expr(sympy.Integer(value))
            assert origin.fake_value is not None
            arg = self.tensor_size(
                origin.fake_value,
                origin.origin.key,
            )
            return arg.name
        if (
            isinstance(origin.origin, TensorStrideOrigin)
            and origin.fake_value is not None
        ):
            return self.tensor_stride(origin.fake_value, origin.origin.key).name
        if isinstance(origin.origin, BlockSizeValueOrigin):
            return (
                self.block_size_var(env.canonical_block_id(origin.origin.block_id))
                or "1"
            )
        if isinstance(origin.origin, GridOrigin):
            # Only the tile's begin is the loop offset.  The other tile edges
            # render as compound expressions (``tile.end`` clamps to the loop
            # end, ``tile.count`` divides, ``tile.id`` shifts), so returning the
            # offset for them would silently substitute the begin.  This path is
            # reached whenever such a symbol survives into a sympy expression
            # rather than its own op -- e.g. ``min(n, tile.end)``, which
            # ``_builtin_min`` folds into ``sympy.Min`` at trace time.  The
            # result becomes a sympy Symbol name, so parenthesize it to keep
            # precedence intact inside the enclosing expression.
            resolved = env.resolve_codegen_block_id(
                origin.origin.block_id, self.codegen
            )
            if type(origin.origin) is GridOrigin:
                return self.codegen.offset_var(resolved)
            if type(origin.origin) is TileBeginOrigin:
                return self.codegen.tile_begin_var(resolved)
            if type(origin.origin) is TileExtentOrigin:
                return self.tile_extent_expr(resolved)
            # Render through the origin so each derived edge keeps its own
            # formula, but on the resolved live loop: host_str() reads
            # offset_var and active_device_loops by block_id, and an aliased
            # symbol's own block may have no active loop.
            derived = dataclasses.replace(origin.origin, block_id=resolved)
            return f"({derived.host_str()})"
        return self.lift_scalar_arg(expr, origin.origin)

    def lift_scalar_arg(
        self, expr: sympy.Expr, origin: Origin, *, floating_read: bool = False
    ) -> str:
        name = self.expr_arg(expr, origin, floating_read=floating_read).name
        if (check := self._scalar_failures.get(name)) is not None:
            # An argument can be shared by both arms of a branch. Each
            # use must test it in its own device scope.
            self.codegen.add_statement(statement_from_string(check))
        return name

    def tile_extent_expr(self, block_id: int) -> str:
        """The elements the current tile of ``block_id`` holds, as device code.

        The block size when the loop needs no mask (the block divides the
        dim), otherwise ``min(begin + block, end) - begin``: the last tile of
        a dim the block does not divide, or a block wider than the dim, holds
        fewer elements than the block, and the masked ones must not count
        in a mean.  Spelled as a parenthesized compound expression in that
        case, as the other derived tile edges are.

        A masked loop that carries no end variable has no per-dim extent to
        divide by: a flattened loop's dims share one flat bound, and some
        strategies keep a data-dependent end as a tensor.  No shipped
        strategy hosts a reduction in such a loop (a loop with a reduction
        is never flattened); should one, the mean is declined rather than
        divided by the block.
        """
        env = CompileEnvironment.current()
        block_size = self.block_size_var(env.canonical_block_id(block_id))
        if block_size is None:
            block_size = "1"
        if self.codegen.mask_var(block_id) is None:
            return block_size
        info = self.codegen.active_device_loops[block_id][-1].block_id_to_info[block_id]
        if info.end_var_name is None:
            raise exc.BackendUnsupported(
                env.backend.name,
                f"a mean over tile dim {block_id} in a masked loop without an end "
                "variable: the tile's extent is unknown there",
            )
        if unsigned := self.codegen.unsigned_tile_edge(block_id, extent=True):
            return unsigned
        begin = self.codegen.tile_begin_var(block_id)
        clamped = self.codegen.tile_end_expr(block_id)
        return f"(({clamped}) - {begin})"

    def user_sympy_expr(self, expr: sympy.Expr) -> str:
        """A sympy expression that flows into user computations."""
        expr_to_origin = HostFunction.current().expr_to_origin
        replacements = {}
        for sym in sorted(expr.free_symbols, key=lambda s: s.name):
            assert isinstance(sym, sympy.Symbol)
            origin_info = expr_to_origin.get(sym)
            if origin_info is None:
                continue
            origin = origin_info.origin
            if isinstance(origin, BlockSizeOrigin):
                replacements[sym] = self.tile_strategy.user_size(origin.block_id)
        if replacements:
            # pyrefly: ignore [bad-assignment]
            expr = expr.xreplace(replacements)
        return self.sympy_expr(expr)

    def float_rounding_expr(self, value: object, operand: object = None) -> str | None:
        """Device text for ``value`` as a float where it is one rounding of
        float scalars to an integer (``host_function.float_rounding``) and
        the backend rounds a float as a float
        (``Backend.rounds_floats_as_floats``); otherwise None.  For a consumer
        that is a float: it then needs no integer in between.  The float of
        a rounding that the host computed is the host's number."""
        rounded = float_rounding(value)
        backend = CompileEnvironment.current().backend
        if rounded is None or not backend.rounds_floats_as_floats:
            return None
        # A per-use replay already rounded in double, in source order.
        # Rebuilding the symbolic operand here could read its fp32 local.
        if isinstance(operand, ast.AST) and operand in self.replayed_roundings:
            return ast.unparse(operand)
        rounding, operand = rounded
        if rounding is None:
            # The float of a rounding that a host statement computed: the
            # host's number, which the consumer converts.
            return self.sympy_expr(operand)
        if operand.has(OrderedFloat):
            # Reprinting a selected double and rounding on device could
            # first narrow it to fp32. Use the integer the index reads.
            assert isinstance(value, (torch.SymInt, torch.SymFloat))
            expr = value._sympy_()
            assert isinstance(expr, sympy.Expr)
            _, number = self._resolve_for_config(expr)
            if isinstance(number, (int, float)):
                return backend.scalar_literal_expr(float(number))
            if backend.host_tunable_math:
                if isinstance(number, ToFloat):
                    number = cast("sympy.Expr", number.args[0])
                if number in self._expr_args:
                    return self._expr_args[number].name
        return backend.float_rounding_expr(rounding, self.user_sympy_expr(operand))

    def literal_expr(self, expr: object) -> str:
        if isinstance(expr, (torch.SymInt, torch.SymFloat, torch.SymBool)):
            # SymBool's `_sympy_()` is a boolean, not an Expr that sympy_expr wants.
            # pyrefly: ignore [bad-argument-type]
            return self.sympy_expr(expr._sympy_())
        if isinstance(expr, sympy.Expr):
            return self.sympy_expr(expr)
        if isinstance(expr, float) and not math.isfinite(expr):
            return f"float('{expr}')"
        return repr(expr)

    def unique_name(self, prefix: str, dce: bool = False) -> str:
        return self.new_var(f"{prefix}_{next(self._unique_counter[prefix])}", dce=dce)

    def new_var(self, name: str, *, dce: bool = False) -> str:
        name = self.namespace.create_name(name, None)
        if dce:
            self.dce_vars.append(name)
        return name

    def _thread_asm(self, prefix: str, asm: str, kind: str) -> ast.stmt:
        var = self.new_var(prefix, dce=False)
        statement = (
            f"{var} = tl.inline_asm_elementwise(asm='{asm} mov.u32 $0, $1;', "
            "constraints='=r,r', args=[VEHICLE], dtype=tl.uint32, is_pure=False, "
            "pack=1)"
        )
        scalar = statement.replace("VEHICLE", "tl.full([], 0, tl.int32)")
        self.sync_roles[var] = SyncRole(kind, scalar=statement_from_string(scalar))
        return statement_from_string(statement.replace("VEHICLE", "tl.arange(0, 32)"))

    def sync_names(self, *kinds: str) -> set[str]:
        return {name for name, role in self.sync_roles.items() if role.kind in kinds}

    def record_tma_load(self, descriptor: str, eviction_policy: object) -> None:
        """A TMA load site of ``descriptor`` and its resolved eviction policy (an
        ``ast.Constant``, a string or None)."""
        if isinstance(eviction_policy, ast.Constant):
            eviction_policy = eviction_policy.value
        policy = eviction_policy if isinstance(eviction_policy, str) else ""
        self.tma_load_sites.append((descriptor, policy))

    def tma_cache_policy_statement(self, signature: list[str]) -> ast.stmt | None:
        """A Gluon kernel's TMA cache-policy marker (``tma_cache_policy``) when
        one of its TMA load sites resolves to an eviction policy, else None:
        Triton 3.8 drops the policy from a TMA copy, the marker's stage pass
        restores it.  ``signature``: the kernel's parameter names, in order (its
        tensor descriptors' order is their tensor-map parameters')."""
        if CompileEnvironment.current().backend_name != "gluon" or not any(
            policy for _, policy in self.tma_load_sites
        ):
            return None
        from ..runtime.triton.tma_cache_policy import marker_asm

        tensor_descriptors = {
            arg.name for arg in self.arguments if isinstance(arg, TensorDescriptorArg)
        }
        descriptors = [name for name in signature if name in tensor_descriptors]
        place = {name: i for i, name in enumerate(descriptors)}
        sites = [
            (place.get(name, len(descriptors)), name, policy)
            for name, policy in self.tma_load_sites
        ]
        asm = marker_asm(len(descriptors), sites)
        return statement_from_string(f"helion_tma_cache_policy.mark({asm!r})")

    def prefetch_code_statement(self) -> ast.stmt:
        """An hl.prefetch_code() site's call: each CTA passes its rank in a count
        of the CTAs that selects and numbers the readers, who split the text
        (``prefetch_code``).  A persistent grid counts from its last worker,
        the one that idles longest at entry when the first root has fewer
        tasks than workers (the static plan fills it from the first worker);
        a site between roots uses the same count.  Any other launch counts
        from its first CTA (the later CTAs of a grid of waves, or of packet
        dispatch's program per task, launch after it)."""
        rank = "tl.program_id(0)"
        if (
            str(self.config.pid_type).startswith("persistent")
            and self.cross_loop_dispatch != "dynamic"
        ):
            rank = f"tl.num_programs(0) - 1 - {rank}"
        return statement_from_string(f"helion_prefetch_code.prefetch_code({rank})")

    def graph_infos(self) -> list[GraphInfo]:
        """This config's codegen graph copies, then the traced originals (a copy's
        ``placeholder_to_outer_arg`` returns nodes of the originals)."""
        return [*self.codegen.codegen_graphs, *HostFunction.current().device_ir.graphs]

    def graph_info(self, graph: torch.fx.Graph) -> GraphInfo:
        """The ``graph_infos`` entry of ``graph``."""
        return next(info for info in self.graph_infos() if info.graph is graph)

    def async_store_drain(self) -> list[ast.stmt]:
        """Complete this thread's TMA global writes before a cross-thread sync."""
        if not self.uses_async_proxy_global:
            return []
        self._async_store_drained = True
        self._check_async_store_drain()
        # wait_group.read (emitted per TMA store) only frees the smem source.
        drain = self._thread_asm(
            "async_store_drain",
            "cp.async.bulk.wait_group 0; fence.proxy.async.global;",
            "release",
        )
        return [drain]

    def async_load_fence(self, local: bool = False) -> list[ast.stmt]:
        """Order a completed acquire before later TMA global reads or writes
        (``local``: a CTA barrier's, ``SyncRole.local``)."""
        if not self.uses_async_proxy_global:
            return []
        fence = self._thread_asm(
            "async_load_fence", "fence.proxy.async.global;", "wait"
        )
        if local:
            name = cast("ast.Name", cast("ast.Assign", fence).targets[0]).id
            self.sync_roles[name].local = True
        return [fence]

    def cta_barrier(
        self, barrier: str = "tl.debug_barrier()", local: bool = True
    ) -> list[ast.stmt]:
        """A barrier that also orders TMA global accesses across threads; its
        fence ``local`` but for a grid barrier's (other CTAs' writes)."""
        return [
            *self.async_store_drain(),
            statement_from_string(barrier),
            *self.async_load_fence(local=local),
        ]

    def cta_read_barrier(self) -> list[ast.stmt]:
        """A barrier after which a thread may overwrite what the others
        loaded or stored with plain accesses: bar.sync completes those, and
        the proxy fence orders them before a later TMA write.  A TMA store
        among them needs ``async_store_drain`` first."""
        return [
            statement_from_string("tl.debug_barrier()"),
            *self.async_load_fence(local=True),
        ]

    def scope_proxy_fences(self, definition: ast.FunctionDef) -> None:
        """Drop ``fence.proxy.async.global`` from each drain or wait whose
        covers (``SyncRole.covers``) miss every allocation the async proxy
        orders: those this kernel both writes (``_launch_writes``) and reaches
        through a TMA descriptor.  Every other access is generic, or never
        conflicts with a write, so such a sync orders no cross-proxy pair.
        Unknown keeps every fence: a write that may reach any allocation, or a
        TMA-accessed tensor behind an ambiguous SSA join.  (Tensor arguments
        that overlap at run time are one allocation, ``_allocation``.)
        Descriptors exist only once every root is emitted, hence this late
        pass."""
        if not self.uses_async_proxy_global:
            return
        from .cross_loop_codegen import _allocation
        from .cross_loop_codegen import _launch_writes

        written_ids = _launch_writes()
        if written_ids is None:
            return  # a write may name any allocation
        state = HostFunction.current().compiler_state
        described = self.described_tensors()
        if any(state.ssa_source(t) is None for t in described):
            return  # an ambiguous SSA join: unknown allocation
        described_ids = {_allocation(t) for t in described}
        proxied = described_ids & written_ids
        scoped: set[str] = set()
        kept: set[str] = set()
        for name, role in self.sync_roles.items():
            free = role.covers is not None and role.covers.isdisjoint(proxied)
            (scoped if free else kept).update(self.variable_aliases(name))
        scoped -= kept  # a final rename may merge names
        fence = "fence.proxy.async.global; "
        roots = [
            definition,
            *(s for _, _, body, _ in self.triton_outlined_helpers for s in body),
            *(r.scalar for r in self.sync_roles.values() if r.scalar is not None),
        ]
        for node in (n for root in roots for n in ast.walk(root)):
            if isinstance(node, ast.Assign) and any(
                isinstance(t, ast.Name) and t.id in scoped for t in node.targets
            ):
                for const in ast.walk(node.value):
                    if isinstance(const, ast.Constant) and isinstance(const.value, str):
                        const.value = const.value.replace(fence, "")

    def note_tma_store(self, *, warp_specialized: bool) -> None:
        """Record a TMA global store or reduction for async_store_drain."""
        self._tma_store_warp_specialized |= warp_specialized
        self._check_async_store_drain()

    def _check_async_store_drain(self) -> None:
        # Bulk groups are per issuing thread; a warp-specialized worker's stores
        # are invisible to the default warps that drain and publish.
        if self._async_store_drained and self._tma_store_warp_specialized:
            raise exc.InvalidConfig(
                "TMA stores in a range_warp_specialize loop cannot be drained "
                "before a cross-thread sync"
            )

    def tensor_arg(
        self,
        fake_value: torch.Tensor,
        prefer_name: str | None = None,
        host_str: str | None = None,
    ) -> TensorArg:
        """The device argument of ``fake_value``, passed from the host expression that supplies it, or, ``host_str``,
        from a host variable the caller defines in the host statements before the launch."""
        if fake_value not in self._tensor_args:
            origin = HostFunction.current().tensor_argument_origin(fake_value)
            arg = TensorArg(
                self.new_var(prefer_name or origin.suggest_var_name()),
                fake_value,
                origin.host_str() if host_str is None else host_str,
            )
            self.arguments.append(arg)
            self._tensor_args[fake_value] = arg
        arg = self._tensor_args[fake_value]
        assert host_str is None or arg.host_str() == host_str, (
            "a device argument already passed from another host expression"
        )
        return arg

    def module_helper_name(self, name: str, alternate: str) -> str:
        """An imported helper must survive both the generated host and device
        definitions. Every device function of this host shares one module."""
        host = self.codegen.host_function
        code = host.definition.fn.__code__
        taken = {
            host.name,
            f"_helion_{host.name}",
            self.name,
            *code.co_varnames,
            *code.co_names,
            *code.co_cellvars,
            *code.co_freevars,
            *(item.alias for item in host.global_imports.values()),
        }
        if name not in taken:
            return name
        while alternate in taken:
            alternate += "_"
        return alternate

    def reserve_module_helper_name(
        self,
        preferred: str,
        alternate: str,
        key: object,
        *,
        source_names: frozenset[str] = frozenset(),
        libdevice: str | None = None,
        pure: bool = False,
    ) -> str:
        """Reserve a generated module helper against host and inline device
        names.  ``libdevice`` names the libdevice function the helper calls
        (``compiler_libdevice_function``), and ``pure`` says that it only
        computes (``compiler_pure_helper``); the first request of a
        reservation (``key``, ``preferred``) records them."""
        # A temporary callback DeviceFunction emits into the kernel's module.
        owner = self.codegen.device_function
        reservation = (key, preferred)
        if name := owner.namespace._obj_to_name.get(reservation):
            return owner._module_helper_markers.get(name, name)
        # FX can replace characters in a traced user's function name. Ask a
        # fresh namespace for the emitted spelling before checking collisions;
        # trying it on the real namespace would claim a later inline entry.
        candidate = _Namespace().create_name(
            owner.module_helper_name(preferred, alternate), None
        )
        while (
            candidate in source_names
            or candidate in owner.namespace._used_names
            or candidate in vars(builtins)
            or owner.module_helper_name(candidate, f"{candidate}_") != candidate
        ):
            candidate += "_"
        name = owner.namespace.create_name(candidate, reservation)
        if libdevice is not None:
            owner._libdevice_helpers[name] = libdevice
        if pure:
            assert preferred in _PURE_HELPERS, preferred
            owner._pure_helpers.add(name)
        if owner._has_raw_inline:
            marker = _ModuleHelperName(name)
            owner._module_helper_markers[name] = marker
            return marker
        return name

    def mark_generated_module_statement(self, statement: ast.stmt) -> ast.stmt:
        """Keep generated callee, definition and import alias names through AST
        cloning."""
        markers = self.codegen.device_function._module_helper_markers
        if markers:
            for node in ast.walk(statement):
                if isinstance(node, ast.FunctionDef) and node.name in markers:
                    node.name = markers[node.name]
                elif isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
                    if node.func.id in markers:
                        node.func.id = markers[node.func.id]
                elif isinstance(node, ast.alias) and node.asname in markers:
                    node.asname = markers[node.asname]
        return statement

    def finish_module_helper_names(self, module: ast.Module) -> None:
        """Resolve only marked AST fields against the *actual* formatted raw snippets."""
        if not self._module_helper_markers:
            return
        used = (
            self.namespace._used_names
            | self._raw_inline_names
            | (self._inline_module_names or frozenset())
        )
        final: dict[str, str] = {}
        for name in self._module_helper_markers:
            selected = name
            if name in self._raw_inline_names:
                selected += "_"
                while (
                    selected in used
                    or self.module_helper_name(selected, selected + "_") != selected
                ):
                    selected += "_"
                used.add(selected)
            final[name] = selected
        for node in ast.walk(module):
            # A user's raw identifier, even with identical spelling, is a
            # plain str. The Python compiler requires plain str fields too.
            if isinstance(node, ast.FunctionDef) and isinstance(
                node.name, _ModuleHelperName
            ):
                node.name = final[node.name]
            elif isinstance(node, ast.Name) and isinstance(node.id, _ModuleHelperName):
                node.id = final[node.id]
            elif isinstance(node, ast.alias) and isinstance(
                node.asname, _ModuleHelperName
            ):
                node.asname = final[node.asname]

    def described_tensors(self) -> list[torch.Tensor]:
        """The tensors a tensor descriptor reaches: host descriptor arguments'
        and those the device makes (``tl.make_tensor_descriptor``, no kernel
        argument), in the preamble or, for one whose shape folds a dynamic
        bound, in the body that holds the access. A tensor is listed once per
        descriptor, so one reached through several is listed several times."""
        return [arg.fake_value for arg in self._tensor_descriptor_args.values()]

    def tensor_descriptor_arg(
        self,
        fake_value: torch.Tensor,
        block_size: list[int | torch.SymInt],
        *,
        ring_swizzle: SlotLayout | None = None,
        force_host: bool = False,
        gather_rows: int = 0,
        dynamic_bounds: Mapping[int, ast.AST] | None = None,
    ) -> TensorDescriptorArg:
        """``ring_swizzle`` set: a Gluon host descriptor filling the ring's
        slots (``gluon_ring.ring_descriptor``) in that layout;
        ``gather_rows``: a TMA gather's, its one-row box laid out for that many
        rows (``indexing_strategy._row_gather``)."""
        host_function = HostFunction.current()
        block_size_expr = ", ".join(map(self.literal_expr, block_size))
        # A gluon plain descriptor is the ring's swizzled one: one per box (an
        # unswizzled or padded slot keeps its own).
        gluon = CompileEnvironment.current().backend_name == "gluon"
        layout = None if ring_swizzle is None else ring_swizzle.value
        swizzle = True if gluon and layout is None else layout
        use_host = (
            force_host
            or CompileEnvironment.current().backend.host_tensor_descriptors(self.config)
        )
        target_stmts = self.preamble
        key: tuple[object, ...] = (
            fake_value,
            block_size_expr,
            swizzle,
            use_host,
            gather_rows,
        )
        if dynamic_bounds:
            assert not use_host
            target_stmts = (
                self.codegen.statements_stack[-1]
                if self.codegen.statements_stack
                else self.preamble
            )
            scope_id = id(target_stmts)
            self._descriptor_scope_stmts[scope_id] = target_stmts
            bounds_key = tuple(
                (dim, ast.dump(bound_ast))
                for dim, bound_ast in sorted(dynamic_bounds.items())
            )
            key = (
                fake_value,
                block_size_expr,
                swizzle,
                use_host,
                gather_rows,
                scope_id,
                bounds_key,
            )
        if key not in self._tensor_descriptor_args:
            origin = host_function.tensor_argument_origin(fake_value)
            desc_name = self.new_var(
                origin.suggest_var_name()
                + ("_desc" if ring_swizzle is None else "_ring_desc")
                + ("_gather" if gather_rows else "")
            )
            env = CompileEnvironment.current()

            # Find which dimension has stride==1
            layout_signature = env.tensor_descriptor_layout_signature(fake_value)
            assert layout_signature is not None
            stride_one_dim = layout_signature[0]
            assert stride_one_dim is not None

            # Determine if we need permutation (stride==1 dimension is not last)
            permutation = None
            if stride_one_dim != fake_value.ndim - 1:
                # Create permutation to move stride==1 dimension to last position
                permutation = [*range(fake_value.ndim)]
                permutation.pop(stride_one_dim)
                permutation.append(stride_one_dim)

            # Apply permutation if needed
            if permutation is not None:
                block_size = [block_size[i] for i in permutation]
                # Update block_size_expr for the permuted order
                block_size_expr = ", ".join(map(self.literal_expr, block_size))

            descriptor_dims = (
                permutation if permutation is not None else [*range(fake_value.ndim)]
            )
            assert descriptor_dims[-1] == stride_one_dim
            if use_host:
                tensor_host = origin.host_str()
                tensor_base = env.backend.tensor_descriptor_host_base(
                    fake_value, tensor_host
                )
                sizes = [
                    f"{tensor_host}.size({dimension})" for dimension in descriptor_dims
                ]
                strides = [
                    f"{tensor_host}.stride({dimension})"
                    for dimension in descriptor_dims
                ]
                # The layout proof above establishes this exactly. Keeping it
                # literal avoids specializing a dynamic stride solely to build
                # a launch-time descriptor.
                strides[-1] = "1"
                host_block_size = ", ".join(
                    host_function.literal_expr(size, self.config) for size in block_size
                )
                if ring_swizzle is None:
                    name = "_helion_tensor_descriptor"
                    alias = self.module_helper_name(name, "_triton_tensor_descriptor")
                    if alias != name:
                        imported = env.backend.library_imports[name].rsplit(" as ", 1)[
                            0
                        ]
                        self.codegen.ensure_module_statements(f"{imported} as {alias}")
                    descriptor = f"{alias}("
                else:
                    descriptor = "_helion_ring.ring_descriptor("
                ring_layout = "" if layout is None else f", {layout!r}"
                if gather_rows:
                    ring_layout += f", gather_rows={gather_rows}"
                arg = TensorDescriptorArg(
                    desc_name,
                    fake_value,
                    f"{descriptor}{tensor_base}, [{', '.join(sizes)}], "
                    f"[{', '.join(strides)}], [{host_block_size}]{ring_layout})",
                    permutation,
                )
                self.arguments.append(arg)
            else:
                # Create the regular tensor arg and size/stride args used by
                # tl.make_tensor_descriptor in each device program.
                tensor_arg = self.tensor_arg(fake_value)
                shape_names: list[str] = []
                dynamic_bound_vars: dict[int, tuple[str, str]] = {}
                for dim in descriptor_dims:
                    size_name = self.tensor_size(fake_value, dim).name
                    if dynamic_bounds and dim in dynamic_bounds:
                        raw_bound_var = self.new_var("desc_raw_bound")
                        bound_var = self.new_var("desc_bound")
                        target_stmts.append(
                            statement_from_string(
                                f"{raw_bound_var} = tl.minimum(tl.cast({{val}}, tl.int64), {size_name})",
                                val=dynamic_bounds[dim],
                            )
                        )
                        target_stmts.append(
                            statement_from_string(
                                f"{bound_var} = tl.cast(tl.maximum({raw_bound_var}, 1), tl.int32)"
                            )
                        )
                        dynamic_bound_vars[dim] = (raw_bound_var, bound_var)
                        shape_names.append(bound_var)
                    else:
                        shape_names.append(size_name)
                stride_args = [
                    self.tensor_stride(fake_value, dim) for dim in descriptor_dims
                ]
                # The descriptor permutation above makes the last descriptor
                # dimension the proven stride-one dimension. Triton checks this
                # predicate at JIT time, so emit it as a literal even when other
                # dynamic strides are runtime scalars.
                stride_args[-1] = StaticShape(1)
                sizes = ", ".join(shape_names)
                strides = ", ".join(arg.name for arg in stride_args)
                tensor_descriptor_fn_name = get_tensor_descriptor_fn_name()
                target_stmts.append(
                    statement_from_string(
                        f"{desc_name} = {tensor_descriptor_fn_name}({tensor_arg.name}, [{sizes}], [{strides}], [{block_size_expr}])"
                    )
                )
                arg = TensorDescriptorArg(
                    desc_name,
                    fake_value,
                    None,  # No host_str since this is device-only
                    permutation,
                    dynamic_bound_vars,
                )
            self._tensor_descriptor_args[key] = arg
        return self._tensor_descriptor_args[key]

    def _host_arithmetic_value(self, origin: Origin, reach: str | None) -> str:
        """Evaluate each operation once, retaining Python's integer division
        and float divmod semantics. A loop or branch can skip this operation,
        so a bad divisor must not raise when preparing launch arguments.
        """
        if not isinstance(origin, (ScalarArithmeticOrigin, ScalarRoundingOrigin)):
            return origin.host_str()
        # A shared operand (e.g. repeated q + q) must be visited only
        # once. Origins remain live throughout generation.
        identity = (id(origin), reach)
        if identity in self._arithmetic_names:
            return self._arithmetic_names[identity]
        need = []

        def operand(value: Origin) -> Origin:
            if not isinstance(value, (ScalarArithmeticOrigin, ScalarRoundingOrigin)):
                return value
            name = self._host_arithmetic_value(value, reach)
            need.append(f"{name} is not None")
            return NameOrigin(name)

        if isinstance(origin, ScalarRoundingOrigin):
            expr = dataclasses.replace(origin, operand=operand(origin.operand))
        else:
            args = tuple(
                operand(v) if isinstance(v, Origin) else v for v in origin.operands
            )
            expr = dataclasses.replace(origin, operands=args)
        text = expr.host_str()
        key = text, reach
        if key not in self._host_arithmetic:
            name = self._host_arithmetic[key] = self._host_var("scalar_value")
            if reach is None and need:
                text = f"{text} if {' and '.join(need)} else None"
            self._emit_host_arithmetic([f"    {name} = {text}"], name, reach)
        self._arithmetic_names[identity] = self._host_arithmetic[key]
        return self._host_arithmetic[key]

    def _scalar_argument(
        self, expr: sympy.Expr, origin: Origin, arg_name: str, *, floating_read: bool
    ) -> str:
        if not guarded_arithmetic(origin):
            return origin.host_str()
        host = HostFunction.current()
        ir = host.device_ir
        needs_integer = not floating_read and (
            expr in ir.integer_scalar_extents or expr not in ir.scalar_extents
        )
        extents = (
            ir.integer_scalar_extents if needs_integer else ir.scalar_extents
        ).get(expr)
        reach = None if extents is None else self._scalar_reach(extents)
        backend = CompileEnvironment.current().backend
        # Reuse the outer computation for a conditional signed read. Only
        # the signed argument and its range check depend on the branch.
        compute_reach = reach
        if needs_integer and (outer := ir.scalar_extents.get(expr)) is not None:
            outer_reach = self._scalar_reach(outer)
            if not outer_reach or (
                extents is not None and extents[: len(outer)] == outer
            ):
                compute_reach = outer_reach
        name = self._host_arithmetic_value(origin, compute_reach)
        if reach and reach != compute_reach:
            value = name
            name = self._host_var("scalar_value")
            self._emit_host_arithmetic([f"    {name} = {value}"], name, reach)
        failure = f"{name} is None"
        argument = name
        zero = "False" if expr.is_Relational else "0.0"
        if integer_arithmetic(origin):
            # Only floating consumers can take an out-of-range whole float.
            # An index, bound or integer operand needs every integer bit.
            zero = "0"
            lower, upper = backend._scalar_integer_range
            # A launcher may accept a uint64, but a signed operand would
            # wrap it. Keep the full launcher range for floating uses.
            if needs_integer:
                upper = min(upper, 2**63)
            valid = f"{lower} <= {name} < {upper}"
            if needs_integer:
                if reach is None:
                    failure += f" or not ({valid})"
                else:
                    exception = host.import_from_module(
                        vars(builtins), "OverflowError"
                    ).host_str()
                    self.codegen.host_statements.append(
                        statement_from_string(
                            f"if not ({valid}):\n    raise {exception}('scalar integer out of range for {backend.name}')"
                        )
                    )
            else:
                convert = host.import_from_module(vars(builtins), "float").host_str()
                argument = f"{name} if {valid} else {convert}({name})"
                if upper < 2**63 and isinstance(origin, ScalarArithmeticOrigin):
                    # Above 2**53, low bits from the final addition can
                    # decide which side of an fp32 midpoint the integer
                    # lies on. Going through a Python double loses them.
                    # Box once, only for these large integer operands.
                    dtype = f"torch.int64 if {name} < (1 << 63) else torch.uint64"
                    argument = self._host_var("scalar_operand")
                    text = (
                        f"{name} if {valid} else "
                        f"{convert}({name}) if -(1 << 53) <= {name} <= (1 << 53) "
                        f"or not -(1 << 63) <= {name} < (1 << 64) else "
                        f"torch.tensor({name}, dtype={dtype}, device='cpu').float().item()"
                    )
                    # A product too large even for float() can be skipped.
                    if reach is None:
                        text = f"None if {failure} else {text}"
                    self._emit_host_arithmetic(
                        [f"    {argument} = {text}"],
                        argument,
                        None if reach is None else "",
                    )
                    failure = f"{argument} is None"
        if reach is None:
            # No host check can distinguish a skipped expression from a
            # failed one here. Trap at the read where the backend can
            # (KNOWN_GAPS.md, conditional-scalar-errors-without-a-device-trap).
            if (check := backend._scalar_error_check(self, failure)) is not None:
                self._scalar_failures[arg_name] = check
            return f"{zero} if {failure} else {argument}"
        return argument

    def expr_arg(
        self, sym: sympy.Expr, origin: Origin, *, floating_read: bool = False
    ) -> NumericArgument:
        arguments = self._floating_reads if floating_read else self._expr_args
        if sym not in arguments:
            env = CompileEnvironment.current()
            # An expression over tunables, and over the values a host helper
            # computes from them (config_value_expressions), is constant for
            # each compiled config.
            arg_type = (
                ConstExprArg
                if sym in self._constexpr_exprs
                or (
                    sym.free_symbols
                    and all(
                        symbol in env.tunable_symbols
                        or symbol in env.config_value_expressions
                        for symbol in sym.free_symbols
                    )
                )
                else SymbolArgument
            )
            name = self.new_var(origin.suggest_var_name())
            arg = arg_type(
                name,
                self._scalar_argument(sym, origin, name, floating_read=floating_read),
            )
            self.arguments.append(arg)
            arguments[sym] = arg
            if (
                isinstance(origin, ScalarArithmeticOrigin)
                and origin.guarded
                and not origin.integer
                and not sym.is_Relational
            ):
                self.quotient_arguments[sym] = arg.host_str()
        return arguments[sym]

    def promote_expr_arg_to_constexpr(self, expr: object) -> None:
        """Bake a runtime scalar into the CuTe launcher specialization key.

        This is intended for fail-closed structural lowerings whose generated
        schedule depends on an exact scalar value.  The CuTe launcher keys and
        recompiles ``cutlass.Constexpr`` parameters by value, so a later call
        with a different scalar cannot reuse value-specialized device code.
        """

        if isinstance(expr, (torch.SymInt, torch.SymFloat, torch.SymBool)):
            sym = expr._sympy_()
            if not isinstance(sym, sympy.Expr):
                return
        elif isinstance(expr, sympy.Expr):
            sym = expr
        else:
            return
        self._constexpr_exprs.add(sym)
        previous = self._expr_args.get(sym)
        if previous is None or isinstance(previous, ConstExprArg):
            return
        replacement = ConstExprArg(previous.name, previous.host_str())
        self.arguments[self.arguments.index(previous)] = replacement
        self._expr_args[sym] = replacement

    def constexpr_arg(self, name: str, value: object | None = None) -> bool:
        """Create a constexpr argument, returns True if created, False if already exists."""
        if name in self._constexpr_args:
            return False
        host_str = name if value is None else self._format_constexpr_value(value)
        self._constexpr_args[name] = rv = ConstExprArg(name, host_str)
        self.arguments.append(rv)
        return True

    def resolved_int_constexpr(self, name: str) -> int | None:
        """Return a registered constexpr's value as an int, if it is a static literal."""
        arg = self._constexpr_args.get(name)
        if arg is None:
            return None
        host_str = arg.host_str()
        return int(host_str) if host_str.isdigit() else None

    def constexpr_literals(self) -> dict[str, object]:
        """The value of each name that Triton may read as a constant: a constexpr,
        or a number passed to the kernel, which it takes for one where it is 1.
        ``None`` where the config does not settle it."""
        values: dict[str, object] = {**self.triton_outlined_helper_constexprs}
        for arg in self.arguments:
            if isinstance(arg, ConstExprArg) and _is_literal_constexpr(arg):
                values[arg.name] = ast.literal_eval(arg.host_str())
            elif not isinstance(arg, TensorArg):
                values[arg.name] = None
        tunables = CompileEnvironment.current().tunable_values
        for (name, _site), value in tunables.items():
            argument = self._expr_args.get(cast("sympy.Expr", value._sympy_()))
            if isinstance(argument, ConstExprArg):
                values[argument.name] = self.config[name]
        return values

    def constexpr_arg_with_host_def(self, name: str, value: object) -> None:
        """Create a constexpr argument and add its host-side definition if needed."""
        created = self.constexpr_arg(name, value)
        host_expr = self._constexpr_args[name].host_str()
        if created or name not in self._constexpr_host_defs:
            self.codegen.host_statements.append(
                statement_from_string(f"{name} = {host_expr}")
            )
        self._constexpr_host_defs.add(name)

    def host_constexpr_def(self, name: str, host_expr: str) -> str:
        """Define a host-only value once: a launch-grid input, or an object a
        kernel argument reads (it stays bound until the launch is submitted).

        Returns ``name``; the definition is appended to the host statements
        the first time it is requested for this function.
        """
        if name not in self._constexpr_host_defs:
            self._constexpr_host_defs.add(name)
            self.codegen.host_statements.append(
                statement_from_string(f"{name} = {host_expr}")
            )
        return name

    def _scale_value(self, scalar: ScaleExpression, reach: str | None) -> str:
        """Evaluate a scale in source order, once per shared subexpression.

        Guard the computation itself, e.g. for 1 / scale in an empty loop.
        With device-only control flow, an arithmetic error must likewise be
        reported only if the operation runs. None signals it at that use.
        """

        if (key := (scalar, reach)) in self._scale_values:
            return self._scale_values[key]
        host = HostFunction.current()
        lines: list[str] = []
        names: dict[ScaleExpression, str] = {}

        def render(arg: ScaleExpression | sympy.Expr | float) -> str:
            if isinstance(arg, (int, float)):
                return host.constexpr_literal_expr(arg)
            if isinstance(arg, sympy.Expr):
                return self._host_scalar_text(arg)
            if arg not in names:
                if arg.operation in ("abs", "round", "ceil", "floor", "trunc"):
                    module = builtins if arg.operation in ("abs", "round") else math
                    name = host.import_from_module(
                        vars(module), arg.operation
                    ).host_str()
                    text = f"{name}({', '.join(map(render, arg.operands))})"
                else:
                    text = arg.operation.format(*map(render, arg.operands))
                name = names[arg] = self._host_var("scale_value")
                lines.append(f"    {name} = {text}")
            return names[arg]

        name = self._scale_values[key] = render(scalar)
        self._emit_host_arithmetic(lines, name, reach)
        return name

    def _emit_host_arithmetic(
        self, lines: list[str], name: str, reach: str | None
    ) -> None:
        if reach is None:
            host = HostFunction.current()
            # floor, ceil and trunc raise ValueError on NaN. A skipped
            # branch must not fail while evaluating its launch arguments.
            errors = ", ".join(
                host.import_from_module(vars(builtins), error).host_str()
                for error in ("ArithmeticError", "ValueError")
            )
            lines = ["try:", *lines, f"except ({errors}):", f"    {name} = None"]
        elif reach:
            lines = [f"if {reach}:", *lines, "else:", f"    {name} = 0"]
        else:
            for line in lines:
                self.codegen.host_statements.append(
                    statement_from_string(line.lstrip())
                )
            return
        self.codegen.host_statements.append(statement_from_string("\n".join(lines)))

    def _host_scalar_text(
        self, scalar: sympy.Expr | ScaleExpression, reach: str | None = ""
    ) -> str:
        """A checked scalar in the generated host function."""
        from .device_ir import _host_text
        from .inductor_lowering_extra import ScaleExpression

        host = HostFunction.current()
        if isinstance(scalar, ScaleExpression):
            return self._scale_value(scalar, reach)
        # The scalar as the trace has it, before the shape environment
        # replaced a symbol of it by its value at the first call, so that the
        # check reads each call's value: by the host variable that holds it,
        # else by its symbols' host names; a tunable without a host name
        # takes the config's value.
        # A scale can be tile.block_size. The host needs the width of
        # this config, even when its name exists only in device code.
        scalar = substitute_configured_block_sizes(scalar, self.config)
        origin = host.expr_to_origin.get(scalar)
        if origin is not None and origin.origin.is_host():
            return origin.origin.host_str()
        return _host_text(scalar) or host.sympy_expr(scalar, self.config)

    def _scalar_reach(self, reached: tuple[sympy.Expr, ...]) -> str:
        sizes = []
        for size in reached:
            if not size.is_number:
                sizes.append(f"({self._host_scalar_text(size)}) > 0")
            elif int(size) <= 0:
                return "False"
        return " and ".join(sizes)

    def scale_failure(self, check: HostScalarCheck) -> str:
        """The host boolean passed to an operation under device control."""
        from .inductor_lowering_extra import ScaleExpression

        if (
            isinstance(check.scalar, sympy.Expr)
            and (info := HostFunction.current().expr_to_origin.get(check.scalar))
            is not None
            and guarded_arithmetic(info.origin)
        ):
            text = self._host_arithmetic_value(info.origin, None)
            return f"{text} is None or {check.failure.format(scalar=text)}"
        text = self._host_scalar_text(check.scalar, None)
        failure = check.failure.format(scalar=text)
        if isinstance(check.scalar, ScaleExpression):
            return f"{text} is None or {failure}"
        return failure

    def scalar_double(self, text: str) -> str:
        """Keep a host operand of a scale or rounding in double precision.

        The usual float argument is fp32. A finite 1e39 would already
        arrive as infinity and pass the device's scale overflow check.
        """
        if text not in self._scalar_doubles:
            host = HostFunction.current()
            pack = host.import_from_module(vars(struct), "pack").host_str()
            unpack = host.import_from_module(vars(struct), "unpack").host_str()
            bits = self.new_var("scalar_bits")
            self.arguments.append(
                SymbolArgument(bits, f"{unpack}('q', {pack}('d', {text}))[0]")
            )
            self._scalar_doubles[text] = (
                CompileEnvironment.current().backend.double_from_bits(bits)
            )
        return self._scalar_doubles[text]

    def checked_scale(self, check: HostScalarCheck, *, on_device: bool) -> ast.AST:
        """Pass the number checked by the wrapper. Recomputing it on the
        device can reassociate or round its operands. Truncate integer
        scales before launch rounds a Python float to fp32. A skipped
        operation can still reach the launcher with an invalid scale."""
        from .inductor_lowering_extra import ScaleExpression

        host = HostFunction.current()
        assert check.scale_dtype is not None
        # Let the device convert an integer directly to fp32. Going
        # through a Python float can round it twice near 2**63.
        floating = (
            check.scale_dtype.is_floating_point
            and isinstance(check.scalar, ScaleExpression)
            and check.scalar.floating
        )
        convert = host.import_from_module(
            vars(builtins), "float" if floating else "int"
        ).host_str()
        reach = None if on_device else self._scalar_reach(check.reached)
        text = self._host_scalar_text(check.scalar, reach)
        converted = f"{convert}({text})"
        zero = "0.0" if floating else "0"
        if on_device:
            converted = f"{zero} if {self.scale_failure(check)} else {converted}"
        elif reach:
            converted = f"{converted} if {reach} else {zero}"
        if floating and check.scale_dtype is torch.float64:
            return expr_from_string(self.scalar_double(converted))
        name = self.new_var("float_scale" if floating else "integer_scale")
        env = CompileEnvironment.current()
        if check.scalar.free_symbols <= env.tunable_symbols and not reach:
            self.constexpr_arg(name, converted)
        else:
            self.arguments.append(SymbolArgument(name, converted))
        return expr_from_string(name)

    def host_scalar_check(
        self,
        scalar: sympy.Expr | ScaleExpression,
        failure: str,
        message: str,
        reached: tuple[sympy.Expr, ...] = (),
    ) -> None:
        """Raise a RuntimeError of ``message`` from the host function, before
        the launch, when ``failure`` holds: a Python condition on ``{scalar}``,
        the host scalar ``scalar`` as the host function names it.  It is a
        check that eager makes when an op is called and device code cannot.
        Eager reaches the op when the loops around it have an iteration: the
        check is made when every size of ``reached`` is positive, and not at
        all when one of them is known not to be.  Each check is made once."""
        host = HostFunction.current()
        reach = self._scalar_reach(reached)
        if reach == "False":
            return
        condition = failure.format(scalar=self._host_scalar_text(scalar, reach))
        if reach:
            condition = f"{reach} and ({condition})"
        # The builtin is named through the generated module's import of
        # ``builtins`` (``import_from_module``, under an alias that no variable
        # of the kernel has), as the root grid's checks name ``ValueError`` and
        # ``OverflowError``: no name is reserved, so an argument or a local of
        # the kernel may be called ``RuntimeError``, ``_RuntimeError`` or
        # ``_global_source0``.  The import needs nothing of Helion, so
        # Helion-free output raises too.
        error = host.import_from_module(vars(builtins), "RuntimeError").host_str()
        check = statement_from_string(
            f"if {condition}:\n    raise {error}({message!r})"
        )
        statements = self.codegen.host_statements
        if all(
            ast.unparse(made) != ast.unparse(check)
            for made in statements
            if isinstance(made, ast.If)
        ):
            statements.append(check)

    def _format_constexpr_value(self, value: object) -> str:
        if isinstance(value, str):
            return value
        if isinstance(value, (int, float, bool)):
            return repr(value)

        # Extract sympy expression from torch symbolic types
        if isinstance(value, (torch.SymInt, torch.SymFloat, torch.SymBool)):
            value = value._sympy_()

        # Handle sympy expressions
        if isinstance(value, sympy.Expr):
            return HostFunction.current().sympy_expr(value, self.config)

        return HostFunction.current().literal_expr(value, self.config)

    def _tensor_property(
        self,
        prop_cls: type[_P],
        fake_value: torch.Tensor,
        dim: int,
        prefix: str,
    ) -> _P:
        key: tuple[object, ...] = (prop_cls, fake_value, dim)
        if prop_cls is TensorSizeArg:
            size = fake_value.size(dim)
            assert isinstance(size, torch.SymInt)
            key = (
                prop_cls,
                CompileEnvironment.current().shape_env.replace(size._sympy_()),
            )
        if key not in self._tensor_properties:
            arg = self.tensor_arg(fake_value)
            prop = prop_cls(f"{arg.name}_{prefix}_{dim}", arg, dim)
            self.arguments.append(prop)
            self._tensor_properties[key] = prop
        return cast("_P", self._tensor_properties[key])

    def tensor_size(self, fake_value: torch.Tensor, dim: int) -> Argument:
        if isinstance(v := fake_value.size(dim), int) or isinstance(
            v._sympy_(), sympy.Integer
        ):
            return StaticShape(int(v))
        return self._tensor_property(TensorSizeArg, fake_value, dim, "size")

    def tensor_stride(self, fake_value: torch.Tensor, dim: int) -> Argument:
        known = CompileEnvironment.current().known_stride(fake_value, dim)
        if known is not None:
            return StaticShape(known)
        return self._tensor_property(TensorStrideArg, fake_value, dim, "stride")

    def sorted_args(self) -> list[Argument]:
        self.arguments.sort(key=lambda arg: arg.sort_key())
        return [
            arg
            for arg in self.arguments
            if not (
                isinstance(arg, TensorArg)
                and self.pallas_internal_scratch_name(arg.fake_value) is not None
            )
        ]

    def codegen_function_def(
        self, *, bounded_cache_request: BoundedCacheRequest | None = None
    ) -> list[ast.stmt]:
        prefix = []
        if self._tensor_descriptor_args:
            prefix.append(
                statement_from_string("helion.runtime.set_triton_allocator()")
            )

        backend = CompileEnvironment.current().backend
        sorted_arguments = self.sorted_args()

        # Separate constexpr args: inline those with known literal values at
        # module level, keep dynamic ones as function parameters
        constexpr_to_inline = [
            arg
            for arg in sorted_arguments
            if isinstance(arg, ConstExprArg) and _is_literal_constexpr(arg)
        ]
        inlined_names = {arg.name for arg in constexpr_to_inline}
        param_args = [
            arg
            for arg in sorted_arguments
            if not isinstance(arg, ConstExprArg) or arg.name not in inlined_names
        ]

        args = [arg.arg_def_node() for arg in param_args]
        # Ordering invariant:
        # [param_args, extra_params, rng_seed, scratch_args, wrapper_only_params].
        # codegen_function_call must match this order — it builds positional args
        # from param_args, extends with extra_params, then build_launcher_args
        # appends rng_seed_buffer.
        args.extend(create_arg(name) for name in self.codegen._extra_params)
        if self.has_rng_ops():
            # Add the seed buffer as a pointer parameter to kernel signature
            assert self.rng_seed_buffer_param_name is not None
            args.append(create_arg(self.rng_seed_buffer_param_name))

        # Add scratch memory parameters (for emit_pipeline on Pallas/TPU)
        for scratch_arg in self._scratch_args:
            args.append(create_arg(scratch_arg.name))
        # Remote-copy arguments are supplied by the Triton launcher rather than
        # the generated host wrapper. Keep their signature order aligned with
        # the launcher's canonical signal-then-scratch append order, independent
        # of which descriptor kind the kernel encounters first.
        remote_copy_params = set(self.triton_remote_copy_scratch_args)
        remote_copy_params.update(self.triton_persistent_state_args)
        if self.triton_remote_copy_signal_arg is not None:
            remote_copy_params.add(self.triton_remote_copy_signal_arg)
        if self.triton_remote_barrier_signal_arg is not None:
            remote_copy_params.add(self.triton_remote_barrier_signal_arg)
        wrapper_only_params = [
            name for name in self.wrapper_only_params if name not in remote_copy_params
        ]
        if self.triton_remote_copy_signal_arg is not None:
            wrapper_only_params.append(self.triton_remote_copy_signal_arg)
        if self.triton_remote_barrier_signal_arg is not None:
            wrapper_only_params.append(self.triton_remote_barrier_signal_arg)
        wrapper_only_params.extend(self.triton_remote_copy_scratch_args)
        wrapper_only_params.extend(self.triton_persistent_state_args)
        args.extend(
            create_arg(name, self.wrapper_only_param_annotations.get(name))
            for name in wrapper_only_params
        )

        # Generate inlined constexpr assignments at module level
        # (e.g., _BLOCK_SIZE_0 = tl.constexpr(256))
        # Use SyntheticLocation to suppress source origin comments on these statements
        with SyntheticLocation():
            for arg in constexpr_to_inline:
                self.codegen.module_statements.append(
                    statement_from_string(
                        backend.inline_constexpr(arg.name, arg.host_str())
                    )
                )

        # Generate preamble to dereference scalar refs (e.g., Pallas 0-dim tensors)
        scalar_preamble: list[ast.AST] = []
        for arg in param_args:
            scalar_preamble.extend(backend.scalar_arg_preamble(arg))

        function_decorator = backend.function_decorator_for_args(param_args)
        decorators = (
            [expr_from_string("requires_nvshmem")] if self.requires_nvshmem else []
        )
        if function_decorator:
            decorators.append(expr_from_string(function_decorator))
        env = CompileEnvironment.current()
        if (
            self.triton_persistent_state_specs
            and env.pdl_exit + env.pdl_entry
            and "wait" not in env.pdl_entry
        ):
            raise exc.PdlStateWithoutWait
        unplaced = [
            root
            for root in env.prefetch_code_sites
            if root is not None and root not in self.prefetch_code_placed
        ]
        for root in unplaced:
            log.info(
                "hl.prefetch_code() before root %d runs at entry: %s",
                root,
                # A static or claimed schedule gives each resident root a block.
                "its tasks continue an earlier root's, in that root's block"
                if self.cross_loop_dispatch in ("static", "claimed")
                else "the launch runs no root's tasks as a block of its own (a "
                "static or claimed persistent schedule does)",
            )
        entry_ops = [
            statement_from_string(backend.pdl_instruction(op)) for op in env.pdl_entry
        ]
        # The pre-wait loops run between the entry ops before the wait and the
        # wait (source order), ahead of the preamble.
        pre_wait = self._pre_wait_statements()
        self.pre_wait_block = pre_wait
        at = env.pdl_pre_wait_at if pre_wait else len(entry_ops)
        entry = [
            *(
                [self.prefetch_code_statement()]
                if None in env.prefetch_code_sites or unplaced
                else []
            ),
            *entry_ops[:at],
        ]
        entry_after = entry_ops[at:]
        exit_ops = list(env.pdl_exit)
        if self.pdl_trigger_placed:
            exit_ops.remove("launch_dependents")
        exit_ = [statement_from_string(backend.pdl_instruction(op)) for op in exit_ops]
        # A backend that places the markers itself takes them in the body.
        in_body = backend.places_pdl_markers
        # Outside the body, the entry ops after the pre-wait loops go where
        # this marker is.
        marker = create(ast.Pass) if pre_wait and not in_body else None
        kernel_body: list[ast.stmt] = cast(
            "list[ast.stmt]",
            [
                *(entry if in_body else []),
                *pre_wait,
                *(entry_after if in_body else []),
                *([marker] if marker is not None else []),
                *scalar_preamble,
                *self.preamble,
                *self.body,
                *(exit_ if in_body else []),
            ],
        )
        body_context = DeviceBodyContext(
            device_function=self,
            args=tuple(args),
            param_args=param_args,
            sorted_arguments=sorted_arguments,
            constexpr_to_inline=constexpr_to_inline,
            wrapper_only_params=wrapper_only_params,
            bounded_cache_request=bounded_cache_request,
            body_start=(len(entry) + len(entry_after) if in_body else 0)
            + len(pre_wait)
            + (marker is not None)
            + len(scalar_preamble)
            + len(self.preamble),
        )
        kernel_body, extra_args = backend.finalize_device_body(
            kernel_body, body_context
        )
        args.extend(extra_args)
        # After the body and the signature are final: every TMA load site and
        # descriptor parameter is known.
        tma_marker = self.tma_cache_policy_statement([a.arg for a in args])
        if tma_marker is not None:
            kernel_body = [tma_marker, *kernel_body]
        definition = ast_rename(
            create(
                ast.FunctionDef,
                name=self.name,
                args=create_arguments(args),
                body=kernel_body,
                decorator_list=decorators,
                type_params=[],
            ),
            self.variable_renames(),
        )
        self.scope_proxy_fences(definition)
        trailing = backend.finalize_kernel_def(definition, prefix, body_context)
        definition.body = backend.pipeline_loops(definition.body, self)
        if not in_body:
            # Explicit entry/exit markers surround the final body: backend
            # schedule rewrites must neither move the wait past memory nor
            # release earlier than an explicit exit trigger.
            body = definition.body
            at = 0
            if marker is not None:
                at = next(i for i, statement in enumerate(body) if statement is marker)
                body = [*body[:at], *body[at + 1 :]]
            definition.body = [*entry, *body[:at], *entry_after, *body[at:], *exit_]
        return [*prefix, definition, *trailing]

    def proven_disjoint_tensor_pairs(self) -> set[frozenset[str]]:
        """Return tensor argument pairs with a cache-safe non-aliasing proof.

        Different user/global tensor arguments are not a non-aliasing proof:
        callers may pass the same tensor, or overlapping views, under multiple
        names. Positively identified wrapper allocations cannot overlap an
        external input or another allocation. Synthetic host-join storage
        instead represents every branch's possible storage, all of which must
        prove disjointness. Two external inputs are disjoint only when their
        current runtime storage spans do not overlap, or they are views that
        share no element of one storage, and that predicate is part of the
        bound kernel cache key. The storage spans also cover host-side views
        (``x.view(...)``) through the input whose storage they share. The
        elements do not, as ``x.as_strided(...)`` reaches past ``x``: beside
        such a view ``x`` counts by its storage alone.  Origin type alone is
        insufficient: host-local ``torch.empty``-family outputs commonly carry
        ``NameOrigin`` too.
        """
        return tensor_pairs_with_proven_disjoint_storage(
            CompileEnvironment.current(),
            {
                arg.name: arg.fake_value
                for arg in self.arguments
                if isinstance(arg, TensorArg)
            },
            views_of=HostFunction.current().device_ir,
        )

    def proven_tensor_stride_values(self) -> dict[tuple[str, int], int]:
        """Return tensor strides whose exact value is cache-safe.

        ``static_shapes`` keys the bound kernel on every input tensor's exact
        sizes and strides (see ``_tensor_key``), so under that setting every
        input stride is already a cache-safe fact; otherwise a stride is
        cache-safe only when the ``input_tensor_metadata`` compiler fact or an
        explicit ``hl.specialize`` guard covers it.  The binding then decides
        the value (``CompileEnvironment.keyed_hint``), and only while
        its dispatch guards are enforced.
        """
        env = CompileEnvironment.current()
        input_metadata_specialized = env.dispatch_guards_enforced and (
            env.settings.static_shapes
            or "input_tensor_metadata" in env.compiler_fact_specialization_facts
        )
        result: dict[tuple[str, int], int] = {}
        for arg in self.arguments:
            if not isinstance(arg, TensorArg):
                continue
            source = env.tensor_input_source(arg.fake_value)
            if source is None:
                if not input_metadata_specialized:
                    continue
                # A tensor the host function allocates (``torch.empty_like``)
                # has no runtime value at compile time; its layout is what
                # the traced allocation computed from the specialized input
                # metadata, so a literal traced stride is the stride of every
                # call this bound kernel serves.
                for dim, fake_stride in enumerate(arg.fake_value.stride()):
                    if type(fake_stride) is int:
                        result[arg.name, dim] = fake_stride
                continue
            for dim, fake_stride in enumerate(arg.fake_value.stride()):
                cache_safe = (
                    input_metadata_specialized
                    or TensorPropertySource(source, TensorProperty.STRIDE, dim)
                    in env.specialized_strides
                )
                if not cache_safe:
                    continue
                stride = env.keyed_hint(fake_stride)
                if stride is not None:
                    result[arg.name, dim] = stride
        return result

    def proven_tensor_size_values(
        self,
    ) -> dict[tuple[str, int], tuple[str, int]]:
        """Return cache-safe exact runtime sizes and their generated argument names.

        The ``input_tensor_metadata`` compiler fact keys the bound kernel on
        every input tensor's exact sizes, so an input's traced size hint is
        its size in every call this bound kernel serves, while its dispatch
        guards are enforced (``CompileEnvironment.keyed_hint``).
        """
        env = CompileEnvironment.current()
        if not env.exact_input_metadata_holds():
            return {}
        result: dict[tuple[str, int], tuple[str, int]] = {}
        for tensor_arg in self.arguments:
            if not isinstance(tensor_arg, TensorArg) or isinstance(
                tensor_arg, TensorDescriptorArg
            ):
                continue
            fake_tensor = tensor_arg.fake_value
            if env.tensor_input_source(fake_tensor) is None:
                continue
            for dim, size in enumerate(fake_tensor.shape):
                if isinstance(size, int) or isinstance(size._sympy_(), sympy.Integer):
                    continue
                expression = env.shape_env.replace(size._sympy_())
                property_arg = self._tensor_properties.get((TensorSizeArg, expression))
                if (
                    not isinstance(property_arg, TensorSizeArg)
                    or env.tensor_input_source(property_arg.tensor_arg.fake_value)
                    is None
                ):
                    continue
                # The launch passes the anchor's size in place of this one, so
                # the key must fix both.
                anchor = property_arg.tensor_arg.fake_value
                value = env.keyed_hint(size)
                if value is None or value != env.keyed_hint(
                    anchor.size(property_arg.dim)
                ):
                    continue
                result[tensor_arg.name, dim] = (property_arg.name, value)
        return result

    def index_range(self, value: object) -> Range | None:
        """The values the integer ``value`` (a node of the codegen graphs, or
        a constant) takes in one iteration of the kernel's loops under this
        config: the kernel's index evaluator (``tile_dependency.kernel_evaluator``)
        with each tunable block size and config value at the config's; None
        for a value the rules do not model (a loaded one, say)."""
        from .tile_dependency import Unsupported

        try:
            item = self._config_evaluator().value(value)
        except Unsupported:
            return None
        if item.kind == "data" or item.wraps:
            return None
        return item.xreplace(self._index_values)

    def memory_op_ranges(self, node: torch.fx.Node) -> tuple[Range | None, ...]:
        """Per dimension of the tensor of the memory op ``node`` (of the
        codegen graphs), the indices one task takes along it under this
        config (``tile_dependency.memory_op_ranges``); None where the
        evaluator has none, or a broadcast index tensor moves the dimension
        with another."""
        from .tile_dependency import _coupled
        from .tile_dependency import memory_op_ranges

        # pyrefly: ignore [missing-attribute]
        fake = node.args[0].meta["val"]
        assert isinstance(fake, torch.Tensor)
        index, ranges = memory_op_ranges(
            self._config_evaluator(), node, [_to_sympy(size) for size in fake.size()]
        )
        coupled = _coupled(index, ranges)
        return tuple(
            None
            if item is None or dim in coupled
            else item.xreplace(self._index_values)
            for dim, item in enumerate(ranges)
        )

    def _config_evaluator(self) -> _Evaluator:
        """The kernel's index evaluator (``tile_dependency.kernel_evaluator``)
        over the codegen graphs with each tunable block size at the config's,
        and the config's values of its config value symbols."""
        from .tile_dependency import kernel_evaluator

        env = CompileEnvironment.current()
        if self._index_evaluator is None:
            sizes = {
                info.block_id: size
                for info in env.block_sizes
                if type(size := info.from_config(self.config)) is int
            }
            self._index_evaluator = kernel_evaluator(
                self.codegen.codegen_graphs, sizes=sizes
            )
            for symbol in env.config_value_expressions:
                if (size := env.config_value(symbol, self.config)) is not None:
                    self._index_values[symbol] = sympy.Integer(size)
        return self._index_evaluator

    def _check_marshaled_grid_bounds(self) -> None:
        """Check the grid values the native ABI actually receives, after DCE."""
        candidates = {
            **{
                expr: arg.name
                for expr, arg in self._expr_args.items()
                if expr in self.signed_host_grid_bounds
            },
            **self._host_grid_operands,
        }
        if not candidates:
            return
        surviving = {arg.name: arg.host_str() for arg in self.arguments}
        for expr, name in candidates.items():
            if name not in surviving or not expr.free_symbols:
                continue
            value = surviving[name]
            if value.lstrip("-").isdigit() and -(2**63) <= int(value) < 2**63:
                continue
            if expr in self.host_grid_size_exprs:
                continue
            if expr.free_symbols <= self.host_grid_size_exprs:
                # Tensor dimensions have a signed ABI already. Preserve the
                # fast path for any arithmetic proved safe over their domain.
                try:
                    bounds = bound_sympy(
                        expr,
                        {
                            cast("sympy.Symbol", symbol): ValueRanges(0, 2**63 - 1)
                            for symbol in expr.free_symbols
                        },
                    )
                    if bounds.lower >= -(2**63) and bounds.upper < 2**63:
                        continue
                except (KeyError, AttributeError, NotImplementedError):
                    pass
            self.check_host_grid_error(
                f"(not {-(2**63)} <= ({value}) < {2**63})",
                "runtime root grid argument does not fit signed Int64",
            )

    def _check_block_size_indices(self) -> None:
        env = CompileEnvironment.current()
        for block, extent, reached in env.block_size_indices:
            width = self.resolved_block_size(env.canonical_block_id(block))
            if width is None:
                width = 1
            fixed = type(width) is int and extent.is_number
            if fixed and int(width) < int(extent):
                continue
            # Substitute the configured widths in the loop sizes. Keep
            # live extents as traced so the check reads each call's sizes.
            widths = {
                symbol: sympy.Integer(value)
                for size in reached
                for symbol in size.free_symbols
                if (value := env.config_value(symbol, self.config)) is not None
            }
            reached = tuple(size.xreplace(widths) for size in reached)
            if any(size.is_number and int(size) <= 0 for size in reached):
                continue
            if fixed and all(size.is_number for size in reached):
                raise exc.InvalidConfig(
                    f"tile.block_size index {width} is outside dimension of size {extent}"
                )
            self.host_scalar_check(
                extent,
                f"({self._format_constexpr_value(width)}) >= ({{scalar}})",
                "tile.block_size index out of bounds",
                reached,
            )

    def codegen_function_call(self) -> ast.AST:
        self._check_marshaled_grid_bounds()
        self._check_block_size_indices()
        backend = CompileEnvironment.current().backend

        args: list[str] = []
        tensor_host_args: list[str] = []
        arg_objects: list[Argument] = []
        for arg in self.sorted_args():
            # Skip constexpr args that are inlined at module level
            if isinstance(arg, ConstExprArg) and _is_literal_constexpr(arg):
                continue
            if isinstance(arg, ConstExprArg) and arg.name in self._constexpr_host_defs:
                host_arg = arg.name
            else:
                host_arg = arg.host_str()
            if isinstance(arg, TensorArg):
                tensor_host_args.append(host_arg)
            host_arg = backend.transform_host_arg(arg, host_arg, tensor_host_args)
            args.append(host_arg)
            arg_objects.append(arg)

        pid = self.pid
        assert pid is not None

        call_grid_expr = backend.transform_launch_grid(self, pid.codegen_grid())
        # Extra params are positional and must come before any keyword args that
        # build_launcher_args appends (e.g. num_warps=, num_stages=).
        args.extend(self.codegen._extra_params)
        call_args = backend.build_launcher_args(
            args,
            tensor_host_args=tensor_host_args,
            has_rng_ops=self.has_rng_ops(),
            config=self.config,
            has_barrier=self.has_barrier,
            sorted_args=arg_objects,
        )
        # The launcher's return values for output-only tensors, if any.
        output_only_names = backend.output_only_names()
        launcher_call = (
            f"_launcher({self.name}, {{call_grid_expr}}, {', '.join(call_args)})"
        )
        if output_only_names:
            if len(output_only_names) == 1:
                assign_target = output_only_names[0]
            else:
                assign_target = ", ".join(output_only_names)
            call_statement = statement_from_string(
                f"{assign_target} = {launcher_call}",
                call_grid_expr=call_grid_expr,
            )
        else:
            call_statement = statement_from_string(
                launcher_call,
                call_grid_expr=call_grid_expr,
            )
        assert isinstance(call_statement, ExtendedAST)
        # Mark the kernel call so we can find it in codegen_precompile_def
        call_statement._is_kernel_call = True
        return call_statement

    def set_pre_wait(self, statements: list[ast.stmt]) -> None:
        self.pre_wait = statements

    def _pre_wait_statements(self) -> list[ast.stmt]:
        """The entry loop with the preamble statements it reads (copies, in
        order), all of which run before the grid wait: none may load."""
        if not self.pre_wait:
            return []
        rw = ReadWrites.from_list(self.pre_wait)
        needed = set(rw.reads) - set(rw.writes)
        taken: list[ast.stmt] = []
        for statement in reversed(cast("list[ast.stmt]", self.preamble)):
            statement_rw = ReadWrites.from_list([statement])
            if needed.isdisjoint(statement_rw.writes):
                continue
            for node in ast.walk(statement):
                if (
                    isinstance(node, ast.Call)
                    and isinstance(node.func, ast.Attribute)
                    and (
                        "load" in node.func.attr
                        or "store" in node.func.attr
                        or node.func.attr.startswith("atomic")
                    )
                ):
                    raise exc.PdlPreWaitLoop("its indices read a loaded value")
            taken.append(cast("ast.stmt", clone_ast(statement)))
            needed |= set(statement_rw.reads)
        return [*reversed(taken), *self.pre_wait]

    def dead_code_elimination(self) -> None:
        """
        Remove variables that are not used in the function body.
        """

        rename_groups = self.variable_renames()
        rw = ReadWrites.from_list([*self.pre_wait, *self.preamble, *self.body])
        while True:
            # An unchanged body reads and writes exactly what ``rw`` recorded,
            # so the fixed point is reached without recounting it.
            changed = dead_assignment_elimination(self.body, self.dce_vars, 1, rw)
            changed |= dead_assignment_elimination(self.preamble, self.dce_vars, 1, rw)
            changed |= dead_lane_loop_elimination(self.body, rename_groups)
            changed |= dead_lane_loop_elimination(self.preamble, rename_groups)
            if self.pre_wait:
                changed |= dead_assignment_elimination(
                    cast("list[ast.AST]", self.pre_wait), self.dce_vars, 1, rw
                )
            if not changed:
                break
            rw = ReadWrites.from_list([*self.pre_wait, *self.preamble, *self.body])

        # Even a plain tl_math.sin can lower to a CUDA libdevice
        # function, with its denormal handling chosen at link time.
        self.reads_libdevice = "libdevice" in rw.reads or "tl_math" in rw.reads
        # Drop unused args, but keep placeholder_args (fusion-injected tensor
        # pointers referenced only by placeholder strings, not the AST body).
        # sourceless_prologue_params are intentionally NOT exempted — they are
        # fully inlined by the prologue hook and should be removed by DCE.
        self.drop_arguments(
            {
                arg.name
                for arg in self.arguments
                # pyrefly: ignore [unbound-name]
                if arg.name not in rw.reads and arg.name not in self.placeholder_args
            }
        )

    def drop_arguments(self, names: set[str]) -> None:
        """Remove the arguments named ``names`` and their cache entries."""
        if not names:
            return
        self.arguments = [arg for arg in self.arguments if arg.name not in names]
        for cache in cast(
            "list[dict[object, Argument]]",
            [
                self._tensor_args,
                self._tensor_descriptor_args,
                self._expr_args,
                self._floating_reads,
                self._tensor_properties,
            ],
        ):
            for k, v in [*cache.items()]:
                if v.name in names:
                    del cache[k]

    def register_helper_function(
        self, helper_graph_info: HelperFunctionGraphInfo, source_names: frozenset[str]
    ) -> None:
        """Register a helper function to be generated at global scope."""
        preferred = helper_graph_info.name
        name = self.reserve_module_helper_name(
            preferred,
            f"_helion_{preferred}",
            ("traced", preferred),
            source_names=source_names,
        )
        self.helper_manager.register_helper_function(helper_graph_info, name)

    def register_triton_outlined_helper(
        self,
        name_hint: str,
        body: list[ast.stmt],
        *,
        extra_argument_names: tuple[str, ...] = (),
        noinline: bool = False,
    ) -> tuple[str, tuple[str, ...]]:
        """Outline an opaque body without changing its computation AST."""
        if not CompileEnvironment.current().backend.uses_triton_compiler:
            raise AssertionError("outlined Triton helpers require the Triton backend")
        cloned_body = cast("list[ast.stmt]", clone_ast(body))
        if tuple(
            ast.dump(statement, include_attributes=False) for statement in cloned_body
        ) != tuple(ast.dump(statement, include_attributes=False) for statement in body):
            raise AssertionError("outlining changed an opaque tile body")
        # Case extraction can carry common, compiler-generated index definitions
        # into more than one branch. Standalone kernels eliminate those too; do
        # the same before choosing helper parameters so dead definitions cannot
        # accidentally turn a module constexpr into a host-wrapper local.
        dead_assignment_elimination(cast("list[ast.AST]", cloned_body), self.dce_vars)
        dead_expression_elimination(cast("list[ast.AST]", cloned_body))
        if not cloned_body:
            cloned_body.append(ast.Pass())
        reads = set(ReadWrites.from_list(cloned_body).reads)
        local_names = {
            node.id
            for statement in cloned_body
            for node in ast.walk(statement)
            if isinstance(node, ast.Name) and isinstance(node.ctx, ast.Store)
        }
        helper_names = {name for name, _, _, _ in self.triton_outlined_helpers}
        environment = CompileEnvironment.current()
        # Sorted: the module declares these constexprs in insertion order, and
        # a set's order follows the string hash seed.
        for name in sorted(reads):
            if not name.startswith("_BLOCK_SIZE_"):
                continue
            suffix = name.removeprefix("_BLOCK_SIZE_")
            if not suffix.isdigit():
                continue
            block_id = int(suffix)
            self.triton_outlined_helper_constexprs[name] = environment.block_sizes[
                block_id
            ].from_config_int(self.config)
        argument_names = [
            argument.name
            for argument in self.arguments
            if argument.name in reads
            and not (
                isinstance(argument, ConstExprArg) and _is_literal_constexpr(argument)
            )
        ]
        argument_names.extend(
            name
            for name in self.wrapper_only_params
            if name in reads and name not in argument_names
        )
        # Outlined roots may read values synthesized by compiler preamble code
        # rather than kernel arguments.  Tensor descriptors are the common
        # example: the preamble constructs ``*_desc`` from the underlying
        # pointer/shape/stride arguments, and the opaque root calls methods on
        # that descriptor.  Treat every such live preamble definition as part
        # of the generated helper ABI instead of leaving a free name that only
        # exists in the parent kernel scope.
        preamble_writes = ReadWrites.from_list(self.preamble).writes
        argument_names.extend(
            name
            for name in preamble_writes
            if name in reads and name not in local_names and name not in argument_names
        )
        argument_names.extend(
            name
            for name in extra_argument_names
            if name in reads and name not in argument_names
        )
        # Ready actions can create an outlined child before their enclosing
        # scheduled helper exists. Capture those compiler-owned parent locals
        # by namespace; ordinary source names must still enter through the
        # kernel, preamble, or explicit generated ABI above.
        argument_names.extend(
            name
            for name in sorted(reads)
            if name.startswith("tile_dependency_")
            and name not in local_names
            and name not in helper_names
            and name not in argument_names
        )
        helper_name = self.namespace.create_name(name_hint, None)
        self.triton_outlined_helpers.append(
            (helper_name, tuple(argument_names), tuple(cloned_body), noinline)
        )
        return helper_name, tuple(argument_names)

    _combine_helpers: list[ast.stmt] | None = None

    def combine_helpers(self) -> list[ast.stmt]:
        """Lower reduction and scan combines once, including their imports."""
        if self._combine_helpers is None:
            self._combine_helpers = self.helper_manager.codegen_helper_functions()
        return self._combine_helpers

    def codegen_helper_functions(self) -> list[ast.stmt]:
        """Generate helper function definitions at global scope."""
        existing_module_assignments = {
            target.id
            for statement in self.codegen.module_statements
            if isinstance(statement, ast.Assign)
            for target in statement.targets
            if isinstance(target, ast.Name)
        }
        helpers = [
            statement_from_string(f"{name} = tl.constexpr({value})")
            for name, value in self.triton_outlined_helper_constexprs.items()
            if name not in existing_module_assignments
        ]
        helpers.extend(self.combine_helpers())
        renames = self.variable_renames()
        argument_by_name = {argument.name: argument for argument in self.arguments}
        decorator = CompileEnvironment.current().backend.helper_decorator
        for name, argument_names, body, noinline in self.triton_outlined_helpers:
            arguments: list[ast.arg] = []
            for argument_name in argument_names:
                argument = argument_by_name.get(argument_name)
                if argument is None:
                    argument_node = create_arg(argument_name)
                else:
                    argument_node = argument.arg_def_node()
                argument_node.arg = renames.get(argument_node.arg, argument_node.arg)
                arguments.append(argument_node)
            helper_module = ast.Module(
                body=cast("list[ast.stmt]", clone_ast(list(body))),
                type_ignores=[],
            )
            ast_rename(helper_module, renames)
            helpers.append(
                create(
                    ast.FunctionDef,
                    name=name,
                    args=create_arguments(arguments),
                    body=CompileEnvironment.current().backend.pipeline_loops(
                        helper_module.body, self
                    ),
                    decorator_list=[
                        expr_from_string(
                            f"{decorator}(noinline=True)" if noinline else decorator
                        )
                    ],
                    type_params=[],
                )
            )
        return helpers

    def flush_deferred_rdim_defs(self, codegen: GenerateAST) -> None:
        """Add all deferred RDIM definitions to host statements.

        The loop of a tile makes the size of its block a constant of the kernel and
        defines it. A root that one emitter lowers as a whole, as CuTe's computed
        fragments, has no such loop: the sizes that only these definitions read are
        defined ahead of them here.
        """
        backend = CompileEnvironment.current().backend
        for var_name, expr in self.deferred_rdim_defs:
            for block_id in find_block_size_symbols(expr)[0].values():
                size_var = self.block_size_var(block_id)
                size = self.resolved_block_size(block_id)
                if not size_var or size is None or size_var in self._constexpr_args:
                    continue
                self.host_constexpr_def(size_var, self._format_constexpr_value(size))
            expr_str = HostFunction.current().sympy_expr(expr, self.config)
            stmt = statement_from_string(
                f"{var_name} = {backend.dynamic_rdim_size_expr(expr_str)}"
            )
            codegen.host_statements.append(stmt)
        self.deferred_rdim_defs.clear()

    def register_scratch(
        self,
        shape: tuple[int | torch.SymInt, ...],
        dtype: torch.dtype | None,
        name_hint: str = "scratch",
        scratch_type: str = "vmem",
        shape_sources: tuple[tuple[torch.Tensor, int] | None, ...] | None = None,
    ) -> str:
        """Register a scratch memory buffer and return its variable name."""
        if CompileEnvironment.current().backend_name != "pallas":
            raise NotImplementedError(
                "register_scratch is only supported by the Pallas backend"
            )
        name = self.new_var(name_hint)
        if shape_sources is not None and len(shape_sources) != len(shape):
            raise ValueError("scratch shape sources must match the scratch rank")
        self._scratch_args.append(
            ScratchArg(name, shape, dtype, scratch_type, shape_sources)
        )
        return name

    def scratch_read_slice(self, name: str) -> str | None:
        """Return the index expression for reading logical data from a padded scratch.

        Returns None if no padding was applied.
        """
        return None

    def register_dma_semaphore(
        self, name_hint: str = "sem", shape: tuple[int, ...] = ()
    ) -> str:
        """Register a DMA semaphore scratch buffer and return its variable name."""
        return self.register_scratch(
            shape, None, name_hint=name_hint, scratch_type="dma_semaphore"
        )

    def get_tensor_read_write_names(self) -> tuple[set[str], set[str]]:
        """Returns AST names of read and written tensors"""
        from helion.language import distributed_ops
        from helion.language import memory_ops
        from helion.language import tile_index
        from helion.language.atomic_ops import ATOMIC_OPS

        read_names: set[str] = set()
        write_names: set[str] = set()
        for graph in self.codegen.codegen_graphs:
            for node in graph.graph.nodes:
                if node.op != "call_function":
                    continue

                def _get_tensor_name(node: torch.fx.Node) -> str | None:
                    tensor_arg = node.args[0]
                    assert isinstance(tensor_arg, torch.fx.Node)
                    # tile.index loads operate on a synthesized FakeTensor
                    # that is not registered in ``tensor_to_origin``; they
                    # are materialized inline by the load codegen rather
                    # than referencing a kernel-arg tensor.
                    if (
                        tensor_arg.op == "call_function"
                        and tensor_arg.target == tile_index
                    ):
                        return None
                    tensor_val = tensor_arg.meta.get("val")
                    assert isinstance(tensor_val, torch.Tensor)
                    try:
                        return self.tensor_arg(tensor_val).name
                    except KeyError:
                        # Device-created tensors are compiler-managed scratch,
                        # not host arguments that need BlockSpec read/write
                        # classification.
                        return None

                if node.target is memory_ops.load:
                    name = _get_tensor_name(node)
                    if name is not None:
                        read_names.add(name)
                elif node.target is memory_ops.store:
                    name = _get_tensor_name(node)
                    if name is not None:
                        write_names.add(name)
                elif node.target in ATOMIC_OPS:
                    name = _get_tensor_name(node)
                    if name is not None:
                        read_names.add(name)
                        write_names.add(name)
                elif node.target is distributed_ops.make_async_remote_copy:
                    if len(node.args) != 5:
                        raise exc.InternalError(
                            RuntimeError(
                                "remote copy was not normalized to "
                                "its five-argument form"
                            )
                        )
                    src_name = _get_tensor_name(node)
                    if src_name is not None:
                        read_names.add(src_name)
                    dst_arg = node.args[3]
                    if isinstance(dst_arg, torch.fx.Node):
                        dst_value = dst_arg.meta.get("val")
                        if isinstance(dst_value, torch.Tensor):
                            with contextlib.suppress(KeyError):
                                write_names.add(self.tensor_arg(dst_value).name)
        return read_names, write_names

    def __enter__(self) -> None:
        try:
            tls.functions.append(self)
        except AttributeError:
            tls.functions = [self]

    def __exit__(self, *args: object) -> None:
        tls.functions.pop()

    @staticmethod
    def has_current() -> bool:
        return bool(getattr(tls, "functions", None))

    @staticmethod
    def current() -> DeviceFunction:
        try:
            return tls.functions[-1]
        except (AttributeError, IndexError):
            raise NoCurrentFunction from None
