from __future__ import annotations

import ast
import builtins
import collections
import contextlib
import contextvars
import dataclasses
import itertools
import logging
import math
import os
import sys
import threading
import traceback
import types
import typing
from typing import TYPE_CHECKING
import warnings
import weakref

import sympy
from sympy.core.relational import Relational
import torch
from torch import SymInt
from torch._dynamo.source import AttrSource
from torch._dynamo.source import EphemeralSource
from torch._dynamo.source import GetItemSource
from torch._dynamo.source import GlobalSource
from torch._dynamo.source import LocalSource
from torch._dynamo.source import TensorProperty
from torch._dynamo.source import TensorPropertySource
from torch._inductor.runtime.runtime_utils import next_power_of_2
from torch._subclasses import FakeTensor
import torch.distributed as dist
from torch.fx.experimental.symbolic_shapes import DimDynamic
from torch.fx.experimental.symbolic_shapes import RuntimeAssert
from torch.fx.experimental.symbolic_shapes import ShapeEnv
from torch.fx.experimental.symbolic_shapes import StatefulSymbolicContext
from torch.fx.experimental.symbolic_shapes import free_unbacked_symbols
from torch.fx.experimental.symbolic_shapes import guard_int
from torch.fx.experimental.symbolic_shapes import statically_known_true
from torch.utils import _pytree as pytree
from torch.utils._sympy.functions import FloorDiv
from torch.utils._sympy.functions import Max
from torch.utils._sympy.numbers import int_oo
from torch.utils._sympy.value_ranges import ValueRanges
from torch.utils._sympy.value_ranges import bound_sympy

from .. import exc
from .._compat import is_hip
from .._compat import shape_env_size_hint
from .._compat import target_device_capability
from .._compat import tensor_descriptor_supports_dtype
from .._utils import triton_is_available
from ..language._decorators import is_api_func_itself
from ..language.constexpr import ConstExpr
from .backend import BackendState
from .backend_registry import get_backend
from .backend_registry import warn_backend_recommendations
from .fake_tensor import create_fake_tensor_mode
from .source_location import SourceLocation
from .source_location import current_location
from .variable_origin import AttributeOrigin
from .variable_origin import BlockSizeOrigin
from .variable_origin import GetItemOrigin
from .variable_origin import GridOrigin
from .variable_origin import Origin
from .variable_origin import TensorSizeOrigin

log = logging.getLogger(__name__)

TensorDescriptorLayoutSignature = tuple[int | None, tuple[bool, ...]]
# (source projections, expected classifier result) -> predicate over call args
PreparedGuardFactory = typing.Callable[
    [
        typing.Sequence[typing.Callable[[typing.Sequence[object]], typing.Hashable]],
        typing.Hashable,
    ],
    typing.Callable[[typing.Sequence[object]], bool],
]
# (source projections, expected classifier result, another specialization's
# source projections and expected result) -> predicate over call args
GivenPreparedGuardFactory = typing.Callable[
    [
        typing.Sequence[typing.Callable[[typing.Sequence[object]], typing.Hashable]],
        typing.Hashable,
        typing.Sequence[typing.Callable[[typing.Sequence[object]], typing.Hashable]],
        typing.Hashable,
    ],
    typing.Callable[[typing.Sequence[object]], bool],
]
# CUDA TMA limits each box dimension to 256 elements. Other descriptor
# backends have their own legality checks and must not inherit this cap.
CUDA_TENSOR_DESCRIPTOR_MAX_BLOCK_SIZE = 256
# Set while Inductor lowering (``lower_helion_kernel``) binds example inputs
# whose storage offsets reflect Inductor's coarse unaligned-buffer tracking
# rather than Dynamo capture's outer FakeTensor offsets.
_IN_INDUCTOR_LOWERING: contextvars.ContextVar[bool] = contextvars.ContextVar(
    "helion_in_inductor_lowering", default=False
)


@dataclasses.dataclass(eq=False)
class _ContainerIdentity:
    # Only the frontend owns the original. TypeInfo retains the emptied token.
    value: object = dataclasses.field(repr=False)
    opaque_result: bool = False


def _supports_container_identity(value: object) -> bool:
    return (
        type(value) in (tuple, list, dict)
        or (dataclasses.is_dataclass(value) and not isinstance(value, type))
        or (isinstance(value, tuple) and hasattr(type(value), "__match_args__"))
    )


@dataclasses.dataclass(frozen=True)
class ConfigValueExpression:
    """Small integer expression whose leaves are emitted config values."""

    operation: str
    arguments: tuple[int | str | ConfigValueExpression, ...]

    def evaluate(self, config: Config) -> int:
        def value(arg: int | str | ConfigValueExpression) -> int:
            if isinstance(arg, ConfigValueExpression):
                return arg.evaluate(config)
            if isinstance(arg, str):
                result = config[arg]
                if not isinstance(result, int):
                    raise TypeError(f"config value {arg!r} is not an integer")
                return result
            return arg

        args = tuple(value(arg) for arg in self.arguments)
        if self.operation == "config":
            assert len(self.arguments) == 1 and isinstance(self.arguments[0], str)
            return value(self.arguments[0])
        if self.operation == "cdiv":
            assert len(args) == 2
            return (args[0] + args[1] - 1) // args[1]
        if self.operation == "next_power_of_2":
            assert len(args) == 1
            return next_power_of_2(args[0])
        if self.operation == "min":
            return min(args)
        if self.operation == "max":
            return max(args)
        if self.operation == "add":
            return sum(args)
        if self.operation == "mul":
            return math.prod(args)
        if self.operation == "floordiv":
            assert len(args) == 2
            return args[0] // args[1]
        raise ValueError(f"unknown config expression operation {self.operation!r}")

    def __str__(self) -> str:
        """The expression as kernel code spells it (``next_power_of_2(foo)``,
        ``(foo + 1)``)."""
        args = [str(arg) for arg in self.arguments]
        if self.operation == "config":
            return args[0]
        infix = {"add": " + ", "mul": " * ", "floordiv": " // "}.get(self.operation)
        if infix is not None:
            return f"({infix.join(args)})"
        return f"{self.operation}({', '.join(args)})"

    def config_keys(self) -> list[str]:
        """The config keys the expression reads, in order: the tunables
        under a value a helper computes from them."""
        keys = []
        for arg in self.arguments:
            if isinstance(arg, ConfigValueExpression):
                keys.extend(arg.config_keys())
            elif isinstance(arg, str):
                keys.append(arg)
        return keys


@dataclasses.dataclass
class TensorDescriptorLayoutGuard:
    ndim: int
    element_size: int
    memory_op_indices: set[int] = dataclasses.field(default_factory=set)
    atomic_op_indices: set[int] = dataclasses.field(default_factory=set)
    has_derived_block_extent: bool = False
    # The native packed MXFP8 lowering loads the input through a host
    # descriptor whatever ``indexing`` says, reading only whether each extent
    # is empty, one or more (``register_native_packed_mxfp8_guard``).
    native_packed_mxfp8: bool = False


@dataclasses.dataclass
class TensorDescriptorAlignmentGuard:
    memory_op_indices: set[int] = dataclasses.field(default_factory=set)
    atomic_op_indices: set[int] = dataclasses.field(default_factory=set)
    # A prefetch's box form (``prefetch_indexing`` "tensor_descriptor") can
    # read the input: it needs only an aligned base.
    prefetch: bool = False
    # The native packed MXFP8 lowering loads the input through a host
    # descriptor whatever ``indexing`` says.
    native_packed_mxfp8: bool = False


@dataclasses.dataclass(frozen=True)
class RuntimeInputSpecialization:
    """Internal runtime-input projection used to extend a kernel cache key.

    ``classifier_identity`` distinguishes classifier semantics when compiler
    discovery registers the same named projection more than once.
    ``reusable_tensor_properties`` is an optional promise that the classifier's
    result depends only on the named storage properties (plus tensor metadata
    already covered by eager dispatch guards), never on tensor contents; or,
    for ``int`` argument sources, only on the argument's value (``int_value``).
    It lets code generation consume the result recorded in the bound kernel key.
    ``export_metadata_properties`` names metadata that an importable classifier
    can reread in structural dispatch. Its bind-time result goes into the
    export snapshot independently of eager cache compatibility.
    ``prepared_guard_factory`` optionally builds, from the source projections
    and an expected classifier result, a cheaper predicate over the raw call
    arguments that holds exactly when the classifier would produce that result
    again. Fast/prepared dispatch evaluates it only after pinning every
    argument's type, dtype, shape, stride and device, so the predicate needs to
    read just the facts those pins leave open, such as pointers, storage spans
    or tensor layout. Factories must also prove that their source paths are
    covered by those pins; an arbitrary attribute is not covered.
    Runtime cache state is deliberately excluded from descriptor equality.
    """

    sources: tuple[Source, ...]
    classifier_identity: typing.Hashable
    classifier: typing.Callable[[typing.Sequence[object]], typing.Hashable] = (
        dataclasses.field(compare=False, repr=False)
    )
    reusable_tensor_properties: frozenset[
        typing.Literal["data_ptr", "storage_span", "int_value"]
    ] = frozenset()
    prepared_guard_factory: PreparedGuardFactory | None = dataclasses.field(
        default=None, compare=False, repr=False
    )
    # The key of another specialization of the kernel, and a factory of this
    # one's prepared guard that may assume that one holds: a prepared call
    # checks every specialization of its key on each call, so this guard
    # need only read the facts that one's expected result leaves open.  It
    # gets that one's source projections and expected result after its own,
    # and raises ValueError where it does not apply.  Where the call has no
    # specialization of the key, or that one assumes another in turn (whose
    # check would then not be whole), ``prepared_guard_factory`` builds the
    # guard.
    prepared_guard_given: tuple[str, GivenPreparedGuardFactory] | None = (
        dataclasses.field(default=None, compare=False, repr=False)
    )
    # Captured objects distinguish otherwise identical classifiers between
    # bindings. Retain them, compare only identity, and never serialize them.
    binding_anchors: tuple[object, ...] = dataclasses.field(
        default=(), compare=False, repr=False
    )
    # Classifier results may retain explicit input owners. This cache-lifetime
    # requirement also applies to later traces inheriting the published guard.
    retains_input_identity: bool = dataclasses.field(default=False, compare=False)
    # Whether a binding whose trace does not register this specialization can
    # share a signature's schema that holds it
    # (``Kernel._runtime_specialization_extensions``): its key then holds the
    # published result, which its code does not read, and its snapshot of the
    # reusable results leaves that out.  Otherwise every binding of a schema
    # registers each of its specializations that has
    # ``reusable_tensor_properties``; one without them is always optional.
    optional_in_schema: bool = dataclasses.field(default=False, compare=False)

    # Properties a standalone dispatcher can recompute, independently of
    # whether eagerly compiled code can reuse a snapshot of the result.
    export_metadata_properties: frozenset[typing.Literal["device"]] = frozenset()

    def same_binding_semantics(self, other: RuntimeInputSpecialization) -> bool:
        return (
            self == other
            and len(self.binding_anchors) == len(other.binding_anchors)
            and all(
                left is right
                for left, right in zip(
                    self.binding_anchors, other.binding_anchors, strict=True
                )
            )
        )


def _is_closure_cell_source(source: Source) -> bool:
    """ClosureOrigin's source: ``function.__closure__[index].cell_contents``."""
    return (
        isinstance(source, AttrSource)
        and source.member == "cell_contents"
        and isinstance(source.base, GetItemSource)
        and isinstance(source.base.base, AttrSource)
        and source.base.base.member == "__closure__"
    )


def _is_captured_tensor_input_source(source: Source) -> bool:
    """A closure cell of a callable that an input source reaches (an epilogue
    function passed as an argument, say).

    ``lift_closures`` reads the cell on every call, so the generated code
    takes the tensor as an input, but it is no input source
    (``_is_supported_tensor_input_source``): the callable's key pins the
    cell's type, dtype, shape and strides for ordinary functions. Guards
    that depend on a cell can read it explicitly. A specialization may name the
    cell to key a fact those pins leave open (the pointer residue of a
    TensorMap operand): its extractor reads the cell from the call's
    arguments, as the generated host code does.
    """
    if not _is_closure_cell_source(source):
        return False
    assert isinstance(source, AttrSource)
    cell = source.base
    assert isinstance(cell, GetItemSource) and isinstance(cell.base, AttrSource)
    return type(cell.index) is int and _is_supported_tensor_input_source(cell.base.base)


def _is_supported_tensor_input_source(
    source: Source, *, allow_closures: bool = False
) -> bool:
    if isinstance(source, LocalSource):
        return True
    if isinstance(source, AttrSource):
        # A guard on zero or on a helper's concrete stride can replay
        # the cell on the original arguments. Other proofs exclude it.
        if not allow_closures and _is_closure_cell_source(source):
            return False
        return _is_supported_tensor_input_source(
            source.base, allow_closures=allow_closures
        )
    if isinstance(source, GetItemSource):
        return (
            isinstance(source.index, (int, str))
            and not source.index_is_slice
            and _is_supported_tensor_input_source(
                source.base, allow_closures=allow_closures
            )
        )
    return False


# Set by the torch.compile HOP lowering on its example inputs: the dims
# and non-unit strides Dynamo's graph keeps static, which the captured
# trace bound as literals.
HELION_STATIC_DIMS_ATTR = "_helion_static_dims"
HELION_STATIC_STRIDES_ATTR = "_helion_static_strides"


def _static_dims_symbolic_context(
    tensor: torch.Tensor, source: Source, shape_env: ShapeEnv
) -> StatefulSymbolicContext | None:
    """A dynamic-shape fakeification of ``tensor`` that keeps its
    ``HELION_STATIC_DIMS_ATTR`` dims and ``HELION_STATIC_STRIDES_ATTR``
    strides static (None: the default context)."""
    static_dims = getattr(tensor, HELION_STATIC_DIMS_ATTR, None) or ()
    static_strides = getattr(tensor, HELION_STATIC_STRIDES_ATTR, None) or ()
    if not static_dims and not static_strides:
        return None
    ndim = tensor.dim()
    return StatefulSymbolicContext(
        dynamic_sizes=[
            DimDynamic.STATIC if i in static_dims else DimDynamic.DUCK
            for i in range(ndim)
        ],
        dynamic_strides=[
            DimDynamic.DYNAMIC if i in static_strides else DimDynamic.INFER_STRIDE
            for i in range(ndim)
        ],
        tensor_source=source,
        shape_env_to_source_to_symbol_cache={
            id(shape_env): {
                TensorPropertySource(
                    source, TensorProperty.STRIDE, i
                ).name: sympy.Integer(tensor.stride(i))
                for i in static_strides
            }
        },
    )


def tensor_descriptor_runtime_alignment_signature(
    value: object,
) -> tuple[bool, bool]:
    """Return the runtime alignment predicates used by descriptor codegen."""
    if not isinstance(value, torch.Tensor) or type(value).__name__ in (
        "FakeTensor",
        "FunctionalTensor",
    ):
        return False, False
    offset = value.storage_offset()
    return value.data_ptr() % 16 == 0, isinstance(offset, int) and offset == 0


# The mode of an alignment guard on an input's storage base
# (``CompileEnvironment.tensor_descriptor_alignment_keys``), beside False (the
# input's base) and True (its base, at a zero storage offset).
STORAGE_BASE_ALIGNMENT = "storage_base"
# An alignment guard's bytes (the key's last item): a TMA map's base, unless a
# descriptor needs a wider one (``register_tensor_descriptor_layout_guard``).
DESCRIPTOR_BASE_ALIGNMENT = 16


def _concrete_tensor_satisfies_alignment_guard(
    value: object, mode: bool | str, alignment: int = DESCRIPTOR_BASE_ALIGNMENT
) -> bool:
    if mode == STORAGE_BASE_ALIGNMENT:
        return (
            isinstance(value, torch.Tensor)
            and type(value).__name__ not in ("FakeTensor", "FunctionalTensor")
            and value.untyped_storage().data_ptr() % alignment == 0
        )
    aligned, zero_storage_offset = tensor_descriptor_runtime_alignment_signature(value)
    return (
        aligned
        and typing.cast("torch.Tensor", value).data_ptr() % alignment == 0
        and (not mode or zero_storage_offset)
    )


# Wrapper factories whose result is a fresh allocation (new storage starting
# at an allocator-aligned base) unless ``out=`` or an aliasing argument says
# otherwise; ``register_tensor_factory_layout`` records that provenance.  The
# ``Tensor.new_*`` methods are registered with the receiver as the first
# argument.
_FRESH_ALLOCATION_FACTORIES: tuple[object, ...] = (
    torch.empty,
    torch.empty_like,
    torch.empty_strided,
    torch.zeros,
    torch.zeros_like,
    torch.ones,
    torch.ones_like,
    torch.full,
    torch.full_like,
    # Clones allocate storage without proving zero contents or exact layout.
    torch.clone,
    torch.Tensor.clone,
    # Constant padding copies even when every pad is zero or negative.
    # Its contents are not uniformly zero and its layout is proved separately.
    torch.constant_pad_nd,
    torch.Tensor.new_empty,
    torch.Tensor.new_empty_strided,
    torch.Tensor.new_zeros,
    torch.Tensor.new_ones,
    torch.Tensor.new_full,
)
# Factories whose fresh storage starts as positive zeros, and the ``full``
# family with the positional slot of its fill value (``fill_value=`` otherwise).
_ZERO_FILLED_FACTORIES: tuple[object, ...] = (
    torch.zeros,
    torch.zeros_like,
    torch.Tensor.new_zeros,
)
_FILL_VALUE_FACTORIES: dict[object, int] = {
    torch.full: 1,
    torch.full_like: 1,
    torch.Tensor.new_full: 2,
}


def _factory_fills_positive_zero(
    factory: object,
    args: typing.Sequence[object],
    kwargs: typing.Mapping[str, object],
) -> bool:
    """Whether the wrapper factory call fills its allocation with ``+0``.

    Only a literal Python zero counts: ``-0.0`` is a different value for the
    sign-of-zero reasoning this feeds, and a traced scalar is unknown.
    """
    if factory in _ZERO_FILLED_FACTORIES:
        return True
    position = _FILL_VALUE_FACTORIES.get(factory)
    if position is None:
        return False
    fill = kwargs.get("fill_value", args[position] if len(args) > position else None)
    if isinstance(fill, bool) or not isinstance(fill, (int, float)):
        return False
    return fill == 0 and math.copysign(1.0, float(fill)) > 0


def _replay_tensor_input_source(
    source: Source,
    root_values: typing.Mapping[str, object],
    module: object | None = None,
) -> object:
    if isinstance(source, LocalSource):
        return root_values.get(source.local_name)
    if isinstance(source, AttrSource):
        base = _replay_tensor_input_source(source.base, root_values, module)
        return getattr(base, source.member, None) if base is not None else None
    if isinstance(source, GetItemSource):
        if not isinstance(source.index, (int, str)) or source.index_is_slice:
            return None
        base = _replay_tensor_input_source(source.base, root_values, module)
        if (
            isinstance(source.index, int)
            and isinstance(base, (list, tuple))
            and 0 <= source.index < len(base)
        ):
            return base[source.index]
        if isinstance(base, dict) and source.index in base:
            return base[source.index]
    if isinstance(source, GlobalSource):
        return module
    return None


def _find_tensor_input_source(
    target: torch.Tensor,
    value: object,
    source: Source,
) -> Source | None:
    if value is target:
        return source
    attributes = False
    if isinstance(value, dict):
        items = value.items()
    elif dataclasses.is_dataclass(value) and not isinstance(value, type):
        attributes = True
        items = (
            (field.name, getattr(value, field.name))
            for field in dataclasses.fields(value)
        )
    elif isinstance(value, tuple) and hasattr(value, "_fields"):
        attributes = True
        items = ((name, getattr(value, name)) for name in value._fields)
    elif isinstance(value, (list, tuple)):
        items = enumerate(value)
    else:
        return None
    for index, item in items:
        if isinstance(index, (int, str)):
            result = _find_tensor_input_source(
                target,
                item,
                AttrSource(source, typing.cast("str", index))
                if attributes
                else GetItemSource(source, index),
            )
            if result is not None:
                return result
    return None


def _search_tensor_input_source(
    tensor: torch.Tensor, arguments: typing.Mapping[str, object]
) -> Source | None:
    """The first source in ``arguments``, the kernel's arguments by parameter
    name, that replays to ``tensor``."""
    for name, value in arguments.items():
        source = _find_tensor_input_source(
            tensor, value, LocalSource(name, is_input=True)
        )
        if source is not None:
            return source
    return None


def tensor_input_sources(
    arguments: typing.Mapping[str, object], tensors: typing.Collection[torch.Tensor]
) -> frozenset[Source]:
    """The sources ``CompileEnvironment.tensor_input_source`` gives ``tensors``
    in a binding of ``arguments``, the kernel's arguments by parameter name."""
    return frozenset(
        source
        for tensor in tensors
        if (source := _search_tensor_input_source(tensor, arguments)) is not None
    )


def rows_overlap(sizes: typing.Sequence[int], strides: typing.Sequence[int]) -> bool:
    """Whether two indices of a tensor of ``sizes`` and ``strides`` may name one
    element: with its dims of more than one element ordered by stride, one's stride
    does not pass the offsets that the ones below it reach."""
    reach = 0
    for stride, size in sorted(zip(strides, sizes, strict=True)):
        if size > 1:
            if stride <= reach:
                return True
            reach += stride * (size - 1)
    return False


def tensor_descriptor_layout_signature_from_strides(
    strides: typing.Sequence[int | torch.SymInt | sympy.Integer],
    element_size: int,
    size_hint: typing.Callable[[int | torch.SymInt], int] | None = None,
) -> TensorDescriptorLayoutSignature:
    """Return the stride layout facts tensor descriptors depend on.

    The signature intentionally records predicates rather than exact strides so
    dynamic-shape kernels can share code across sizes that have the same tensor
    descriptor eligibility.
    """
    stride_one_dim: int | None = None
    has_multiple_stride_one_dims = False
    aligned_dims = []
    for dim, raw_stride in enumerate(strides):
        if isinstance(raw_stride, sympy.Integer):
            stride = int(raw_stride)
        elif isinstance(raw_stride, int):
            stride = raw_stride
        else:
            if size_hint is None:
                raise TypeError(
                    "symbolic tensor descriptor strides require an explicit size_hint"
                )
            stride = size_hint(raw_stride)
        if stride == 1:
            if stride_one_dim is None:
                stride_one_dim = dim
            else:
                has_multiple_stride_one_dims = True
        aligned_dims.append((stride * element_size) % 16 == 0)
    if has_multiple_stride_one_dims:
        stride_one_dim = None
    return stride_one_dim, tuple(aligned_dims)


def _make_numel_check(
    symbols: list[sympy.Basic], expr: sympy.Basic
) -> typing.Callable[..., bool]:
    """Evaluate a sympy constraint with concrete block-size values."""

    def check(*args: int) -> bool:
        return bool(expr.subs(list(zip(symbols, args, strict=True))))

    return check


if TYPE_CHECKING:
    from collections.abc import Sequence
    from collections.abc import Set as AbstractSet
    from types import TracebackType
    from typing_extensions import Self

    from torch._guards import Source
    from torch.fx.experimental.symbolic_shapes import DimConstraint
    from torch.fx.experimental.symbolic_shapes import ShapeGuard
    from torch.fx.experimental.symbolic_shapes import SymbolicContext

    from .. import Config
    from ..autotuner.config_fragment import ConfigSpecFragment
    from ..runtime.settings import Settings
    from .ast_extension import ExtendedAST
    from .autotuner_heuristics.registry import CompilerHeuristicSpecializationFact
    from .backend import Backend
    from .pallas.compact_worklist import CompactWorklistPlan
    from .pallas.compact_worklist import ResidentCacheDecision
    from .pallas.compact_worklist import ResidentPrepHoist


def namedtuple_fields(record: tuple[object, ...]) -> dict[str, object]:
    """The fields of the namedtuple ``record`` by name, read off the tuple's
    items.  Refuses a record that iterating does not yield as those items,
    all of them, in their order.

    A kernel's host records are rebuilt from this mapping
    (``CompileEnvironment.to_fake``) and keyed by it
    (``Kernel._specialization_key``, for every binding, also one it reuses).
    The class's ``_asdict()`` is not asked: it pairs the names with what the
    record iterates, and a subclass can override it.  The refusal is for the
    copies that are made by iteration all the same (the autotuner's, and the
    host's own unpacking): a class whose ``__iter__`` yields anything else
    than the items would hand the kernel other values than it was typed for.
    """
    fields = list(tuple.__iter__(record))
    items = list(itertools.islice(iter(record), len(fields) + 1))
    if len(items) != len(fields) or any(
        a is not b for a, b in zip(items, fields, strict=False)
    ):
        raise exc.TypeInferenceError(
            f"Namedtuple {type(record).__name__} cannot be used in a kernel: "
            "its class iterates other values than its fields in their order, "
            "and copies of a kernel's host records are made by iterating "
            "them. Read its fields by name and pass those instead."
        )
    # pyrefly: ignore [missing-attribute]
    return dict(zip(record._fields, fields, strict=True))


class _TLS(threading.local):
    env: CompileEnvironment | None = None
    # The environments left by ``CompileEnvironment.suspend``, innermost first.
    suspended: tuple[CompileEnvironment, ...] = ()


tls = _TLS()


class HelionKernelSource(EphemeralSource):
    """Ephemeral source that formats as a kernel file location."""

    class _CompatSourceName(str):
        """String that is also callable (for torch<=2.9 which calls `source.name()`)."""

        __slots__ = ()

        def __call__(self) -> str:
            return self

    def __init__(self, location: SourceLocation) -> None:
        super().__init__()
        self.location = location

    @property
    def name(self) -> str:  # type: ignore[override]
        formatted = self.location.format().rstrip("\n")
        if not formatted:
            return ""
        return self._CompatSourceName("\nHelion kernel stack:\n" + formatted)


def _current_symbol_source() -> EphemeralSource | None:
    location = current_location()
    if not location:
        return None
    return HelionKernelSource(location)


# The compound sizes that Helion guarded to a value in a caller's ShapeEnv
# (``pin_foreign_size``), which a ShapeEnv cannot turn into a constant:
# ``s0 // 2 == 4`` does not give ``s0``. PyTorch before 2.16 does not even
# report such a guard through ``statically_known_true``.
_PINNED_FOREIGN_SIZES: weakref.WeakKeyDictionary[ShapeEnv, dict[sympy.Basic, int]] = (
    weakref.WeakKeyDictionary()
)


def foreign_literal(size: int | torch.SymInt) -> int | None:
    """The literal that a bind gives ``size`` of a foreign FakeTensor, or None
    where it gets a symbol (``CompileEnvironment._maybe_recreate_symint``).

    A literal is an int, and a SymInt that ``pin_foreign_size`` fixed: a size
    that the capture specialized, also where the guard leaves it an
    expression in the caller's ShapeEnv.
    """
    if isinstance(size, int):
        return size
    expr = size.node.expr
    if isinstance(expr, sympy.Integer):
        return int(expr)
    shape_env = size.node.shape_env
    assert shape_env is not None
    return _PINNED_FOREIGN_SIZES.get(shape_env, {}).get(expr)


def pin_foreign_size(size: torch.SymInt) -> int:
    """Guard ``size`` to its value in the caller's ShapeEnv, so that every
    later bind takes it as that literal (``foreign_literal``)."""
    value = guard_int(size)
    expr = size.node.expr
    if not isinstance(expr, sympy.Integer):
        shape_env = size.node.shape_env
        assert shape_env is not None
        _PINNED_FOREIGN_SIZES.setdefault(shape_env, {})[expr] = value
    return value


def shape_env_var_hints(shape_env: ShapeEnv) -> dict[sympy.Symbol, sympy.Integer]:
    # torch renamed ShapeEnv.var_to_val -> ShapeEnv.backed_var_to_val.
    if (backed_var_to_val := getattr(shape_env, "backed_var_to_val", None)) is not None:
        return typing.cast("dict[sympy.Symbol, sympy.Integer]", backed_var_to_val)
    return shape_env.var_to_val  # pyrefly: ignore [deprecated]


# The configs a test of config values is tried under, one by one, where the
# ranges of the values do not decide it; past them it counts as failing.
_CONFIGS_TRIED = 4096


def _holds_for_sizes(
    expr: sympy.Basic, ranges: dict[sympy.Expr, ValueRanges] | None = None
) -> bool:
    """Whether ``expr`` holds whenever each of its symbols in ``ranges`` lies
    in its range and each other one is an integer of at least 2, as Helion
    takes a symbolic size to be (its hint keeps ``x == 1`` checks false)."""
    ranges = ranges or {}
    shifted = expr.xreplace(
        {
            symbol: sympy.Add(
                sympy.Dummy(integer=True, nonnegative=True), sympy.Integer(2)
            )
            for symbol in expr.free_symbols
            if symbol not in ranges
        }
    )
    if shifted is sympy.true:
        return True

    def proved(relation: sympy.Basic) -> bool:
        try:
            bound = bound_sympy(
                typing.cast("sympy.Expr", relation),
                {
                    typing.cast("sympy.Symbol", symbol): ranges.get(
                        typing.cast("sympy.Expr", symbol), ValueRanges(0, int_oo)
                    )
                    for symbol in relation.free_symbols
                },
            )
        except (KeyError, AttributeError, NotImplementedError, TypeError):
            # What bound_sympy has no rule for proves nothing.
            return False
        return bound.is_singleton() and bound.lower is sympy.true

    if proved(shifted):
        return True
    # What torch records about the strides of ``row[tile, :][None, None]``,
    # ``Ne(u3, u2*u3)`` and ``u2*u3 >= u3``: the ranges of the two sides overlap, and the
    # one of their difference has no zero.  (``Ne(u2 > 64, u2 > 16)`` has none.)
    if not isinstance(shifted, sympy.core.relational.Relational) or not all(
        isinstance(side, sympy.Expr) for side in (shifted.lhs, shifted.rhs)
    ):
        return False
    difference = sympy.Add(shifted.lhs, sympy.Mul(sympy.Integer(-1), shifted.rhs))
    return proved(shifted.func(sympy.expand(difference), 0))


# Where torch and Helion live: the guards their code records take a symbolic
# size to be at least 2, as Helion does throughout.
_TORCH_DIRS = tuple(os.path.join(path, "") for path in torch.__path__)
_COMPILER_DIRS = (
    *_TORCH_DIRS,
    os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), ""),
)


def _in_builtin_call(location: object) -> bool:
    """Whether ``location``, a guard's frame, is where Helion calls a
    function the kernel's code calls (``_CheckForIndexCalls.retry_call``): a
    builtin such as ``max`` compares there, in no frame of its own."""
    return (
        isinstance(location, traceback.FrameSummary)
        and location.name == "retry_call"
        and location.filename.endswith(os.path.join("language", "tile_proxy.py"))
    )


def _recorded_by_compiler(guard: ShapeGuard) -> bool:
    """Whether torch's shape machinery or Helion's compiler recorded
    ``guard`` (``Ne(u0, 1)`` when broadcasting a dim, a contiguity test, a
    tile packing's ``extent != 1``), as opposed to a comparison the kernel's
    own code makes: that records its frame (a helper defined outside the
    kernel, say), or Helion's call of a builtin the kernel calls
    (``max(foo, 2)``)."""
    location = guard.sloc.framework_loc
    return (
        location is not None
        and not isinstance(location, str)
        and location.filename.startswith(_COMPILER_DIRS)
        and not _in_builtin_call(location)
    )


def _recorded_by_torch(guard: ShapeGuard) -> bool:
    """Whether torch's shape machinery recorded ``guard``, in a frame of its
    own (``infer_size``, ``is_contiguous``)."""
    location = guard.sloc.framework_loc
    return isinstance(
        location, traceback.FrameSummary
    ) and location.filename.startswith(_TORCH_DIRS)


# Legacy ShapeEnv unifier retained for Helion.
def _constrain_unify(shape_env: ShapeEnv, a: SymInt, b: SymInt) -> None:
    """
    Given two SymInts, constrain them so that they must be equal.  NB:
    this will not work with SymInts that represent nontrivial expressions
    (yet!)
    """
    if not isinstance(a, SymInt):
        if not isinstance(b, SymInt):
            if a != b:
                raise AssertionError(f"Expected {a} == {b}")
        else:
            if not isinstance(b.node.expr, sympy.Symbol):
                raise AssertionError("constraining non-Symbols NYI")
            if b.node.shape_env is not shape_env:
                raise AssertionError("b.node.shape_env must be shape_env")
            shape_env.replacements[b.node.expr] = sympy.Integer(a)
    else:
        # NB: We can't actually do "unification" as our operators are not
        # injective
        if not isinstance(a.node.expr, sympy.Symbol):
            raise AssertionError("constraining non-Symbols NYI")
        if a.node.shape_env is not shape_env:
            raise AssertionError("a.node.shape_env must be shape_env")
        if not isinstance(b, SymInt):
            shape_env.replacements[a.node.expr] = sympy.Integer(b)
        else:
            if a.node.shape_env is not b.node.shape_env:
                raise AssertionError("a.node.shape_env must be b.node.shape_env")
            if not isinstance(b.node.expr, sympy.Symbol):
                raise AssertionError("constraining non-Symbols NYI")
            new_var = shape_env._find(a.node.expr)
            shape_env.replacements[b.node.expr] = new_var


class _GuardAxioms(dict):
    """The axioms of a ``_GuardedShapeEnv``: an update that adds axioms (a
    new guard's, in ``ShapeEnv._evaluate_expr``) advances the ShapeEnv's
    version counter."""

    def __init__(self, shape_env: ShapeEnv) -> None:
        super().__init__()
        self._shape_env = shape_env

    def update(self, *args: typing.Any, **kwargs: typing.Any) -> None:  # noqa: ANN401
        axioms = len(self)
        super().update(*args, **kwargs)
        if len(self) != axioms:
            # TODO(jansel): drop this once PyTorch's ShapeEnv advances the
            # counter itself: ``_get_key`` leaves out the guards and their
            # axioms, and ``evaluate_expr`` appends a guard without calling
            # ``_update_version_counter``.
            self._shape_env._version_counter += 1


@dataclasses.dataclass(frozen=True)
class _GuardState:
    """What a ``_GuardedShapeEnv``'s guards have taught it, as of one moment
    (``_GuardedShapeEnv.guard_state``): the symbols' replacements and
    ranges, the axioms, divisibility facts and deferred runtime asserts, the
    guards' per-symbol counts, and how many guards there are."""

    replacements: dict[sympy.Symbol, sympy.Expr]
    var_to_range: dict[sympy.Symbol, ValueRanges]
    axioms: dict[sympy.Expr, sympy.Expr]
    divisible: frozenset[sympy.Expr]
    deferred_runtime_asserts: dict[sympy.Symbol | None, tuple[RuntimeAssert, ...]]
    num_deferred_runtime_asserts: int
    symbol_guard_counter: dict[sympy.Symbol, int]
    guards: int
    #: The symbols known to be sizes (``ShapeEnv.size_like``, before torch
    #: 2.16), to which an equality adds the symbol it equates.
    size_like: frozenset[sympy.Symbol]
    #: The replacements' version counter (torch 2.12 on), which the symbolic
    #: op memo's keys hold on some torch versions (``restore_guard_state``).
    replacements_version: int = dataclasses.field(compare=False)
    #: The symbolic op memo (``ShapeEnv._symop_cache``, torch 2.15 on), whose
    #: results name the fresh symbols of float arithmetic: an operation must
    #: keep giving the symbol Helion recorded for it (``tunable_symbols``).
    symop_cache: dict[tuple[object, ...], object] = dataclasses.field(compare=False)


@dataclasses.dataclass(frozen=True)
class CodegenFacts:
    """The shape facts a bound kernel's code generation starts from
    (``CompileEnvironment.codegen_facts``): its ShapeEnv's guard state and
    the sizes and strides the binding keys on."""

    guards: _GuardState
    specialized_vars: frozenset[sympy.Symbol]
    singleton_vars: frozenset[sympy.Symbol]
    keyed_size_equalities: frozenset[tuple[sympy.Symbol, sympy.Expr]]
    specialized_strides: frozenset[TensorPropertySource]


class _GuardedShapeEnv(ShapeEnv):
    """A ShapeEnv whose cached evaluations are decided by every guard added
    before them.

    ``ShapeEnv`` caches ``_maybe_evaluate_static``, the ``simplify`` it starts
    from (which decides ``Max(0, a - b)`` from the guards), ``get_axioms`` and
    its other evaluations keyed on a version counter that a new guard does not
    advance, although the guard's axioms can decide them: ``Eq(u1, u2)``,
    cached as undecided, stays undecided after the guards that imply it, and
    ``get_axioms`` leaves the guard out.  So adding axioms advances the
    counter (``_GuardAxioms``), which drops every such cache.  It happens in
    the axioms' update, after torch records the guard: a guard records as its
    location the first frame outside torch, which is the code that compared,
    not a frame of this class.
    """

    def __init__(self, *args: typing.Any, **kwargs: typing.Any) -> None:  # noqa: ANN401
        super().__init__(*args, **kwargs)
        self.axioms = _GuardAxioms(self)

    def guard_state(self) -> _GuardState:
        """What the guards have taught so far (``restore_guard_state``)."""
        return _GuardState(
            replacements=dict(self.replacements),
            var_to_range=dict(self.var_to_range),
            axioms=dict(self.axioms),
            divisible=frozenset(self.divisible),
            deferred_runtime_asserts={
                symbol: tuple(asserts)
                for symbol, asserts in self.deferred_runtime_asserts.items()
            },
            num_deferred_runtime_asserts=self.num_deferred_runtime_asserts,
            symbol_guard_counter=dict(self.symbol_guard_counter),
            guards=len(self.guards),
            size_like=frozenset(getattr(self, "size_like", ())),
            replacements_version=getattr(self, "_replacements_version_counter", 0),
            symop_cache=dict(getattr(self, "_symop_cache", {})),
        )

    def learned_since(self, state: _GuardState) -> bool:
        """Whether a guard since ``state`` taught something: a replacement or
        range of a symbol ``state`` knew, an axiom, divisibility fact,
        runtime assert or guard.  Symbols created since, and the caches,
        don't count."""
        known = state.var_to_range.keys() | state.replacements.keys()
        return (
            len(self.guards) != state.guards
            or {s: e for s, e in self.replacements.items() if s in known}
            != state.replacements
            or {s: self.var_to_range.get(s) for s in state.var_to_range}
            != state.var_to_range
            or dict(self.axioms) != state.axioms
            or self.divisible != state.divisible
            or self.num_deferred_runtime_asserts != state.num_deferred_runtime_asserts
            or dict(self.symbol_guard_counter) != state.symbol_guard_counter
            or {s for s in getattr(self, "size_like", ()) if s in known}
            != state.size_like
        )

    def restore_guard_state(self, state: _GuardState) -> None:
        """Forget what the guards since ``state`` taught: the replacements and
        ranges they gave the symbols ``state`` knew, and every axiom,
        divisibility fact, runtime assert and guard added since.  A symbol
        created since keeps its own entries, which objects made with it may
        still read, and its name, which no later symbol takes.

        Every result derived since may rest on what is forgotten, so each
        cache of them starts over: the version counters advance past every
        value they have had (a SymNode keeps its resolved expression under
        the counters it saw), the fake tensors' dispatch cache is emptied,
        and so are ShapeEnv's method caches.  The symbolic op memo goes back
        to its entries of ``state``, which hold under its replacements: an
        operation keeps giving the result it gave then."""
        known = state.var_to_range.keys() | state.replacements.keys()
        created = {
            symbol: expr
            for symbol, expr in self.replacements.items()
            if symbol not in known
        }
        self.replacements.clear()
        self.replacements.update(state.replacements)
        self.replacements.update(created)
        for symbol in [
            s for s in self.replacements_slocs if s not in self.replacements
        ]:
            del self.replacements_slocs[symbol]
        ranges = {
            symbol: bound
            for symbol, bound in self.var_to_range.items()
            if symbol not in known
        }
        self.var_to_range.clear()
        self.var_to_range.update(state.var_to_range)
        self.var_to_range.update(ranges)
        dict.clear(self.axioms)
        dict.update(self.axioms, state.axioms)
        self.divisible.clear()
        self.divisible.update(state.divisible)
        self.deferred_runtime_asserts.clear()
        self.deferred_runtime_asserts.update(
            {
                symbol: list(asserts)
                for symbol, asserts in state.deferred_runtime_asserts.items()
            }
        )
        self.num_deferred_runtime_asserts = state.num_deferred_runtime_asserts
        self.symbol_guard_counter.clear()
        self.symbol_guard_counter.update(state.symbol_guard_counter)
        del self.guards[state.guards :]
        self.fake_tensor_cache.clear()
        self._resimplify_floor_div_axioms = True
        # The attributes below differ between the torch versions Helion
        # supports (2.9 on): the size-like symbols (before 2.16), the
        # replacements' counter (2.12 on), the ranges' (2.16 on), canonical
        # forms of unbacked expressions rebuilt from None (2.12 on), and the
        # symbolic op memo (2.15 on), keyed on the operands and emptied when
        # the replacements' counter moves, or keyed on that counter too.
        if hasattr(self, "size_like"):
            size_like = state.size_like | {
                symbol for symbol in self.size_like if symbol not in known
            }
            self.size_like.clear()
            self.size_like.update(size_like)
        if hasattr(self, "_replacements_version_counter"):
            self._replacements_version_counter += 1
        if hasattr(self, "_var_to_range_version_counter"):
            self._var_to_range_version_counter += 1
        if hasattr(self, "_unbacked_replacements"):
            self._equality_graph = None
            self._unbacked_replacements = None
        self._version_counter += 1
        self._prev_cache_key = self._get_key()
        if hasattr(self, "_symop_cache_version"):
            self._symop_cache = dict(state.symop_cache)
            self._symop_cache_version = self._replacements_version_counter
        elif hasattr(self, "_symop_cache"):
            self._symop_cache = {
                (*key[:-1], self._replacements_version_counter): value
                for key, value in state.symop_cache.items()
                if key[-1] == state.replacements_version
            }
        # Some of ShapeEnv's method caches keep a decision for good, keyed on
        # no version (``_cached_evaluate_expr``, ``_maybe_guard_rel``): one
        # that a forgotten guard made would skip making the guard again.  The
        # caches are shared by every ShapeEnv, which recompute what they held.
        for member in vars(ShapeEnv).values():
            clear = getattr(member, "cache_clear", None)
            if callable(clear):
                clear()

    def create_symbol(
        self,
        val: SymInt | float | torch.SymFloat,
        source: Source,
        dynamic_dim: DimDynamic = DimDynamic.DUCK,
        constraint_dim: DimConstraint = None,
        positive: bool | None = True,
        do_not_specialize_zero_one: bool = False,
        symbolic_context: SymbolicContext | None = None,
    ) -> sympy.Expr:
        if (
            not self.specialize_zero_one
            and symbolic_context is not None
            and isinstance(source, TensorPropertySource)
        ):
            if source.prop is TensorProperty.STORAGE_OFFSET:
                # The converter compares the offset with zero to decide
                # whether to reuse a fresh storage. Give it the real offset.
                # _to_fake_tensor installs the symbol after that decision.
                dynamic_dim = DimDynamic.STATIC
            elif isinstance(val, int) and val == 0:
                # Even with specialize_zero_one=False torch would give
                # this symbol SymPy's positive=True, so e.g. a reshape
                # could divide by a product it took for nonzero.
                positive = None
        symbol = super().create_symbol(
            val,
            source,
            dynamic_dim,
            constraint_dim,
            positive,
            do_not_specialize_zero_one,
            symbolic_context,
        )
        if (
            positive is None
            and isinstance(source, TensorPropertySource)
            and (
                symbolic_context is not None
                or source.prop is TensorProperty.STORAGE_OFFSET
            )
        ):
            self._constrain_range(symbol, 0, int_oo)
        return symbol


class CompileEnvironment:
    """
    Global state for the duration of a compilation.
    There is a 1:1 mapping between this and a BoundKernel,
    and a single CompileEnvironment will be used for multiple Configs.
    No config or codegen specific state should be stored here.
    """

    def __init__(
        self,
        device: torch.device,
        settings: Settings,
        *,
        index_dtype: torch.dtype | None = None,
        wide_empty_grid: bool = False,
        is_distributed: bool = False,
        symbolic_storage_offsets: bool = False,
    ) -> None:
        from ..autotuner.config_spec import ConfigSpec

        super().__init__()
        # pyrefly: ignore [read-only]
        self.device = device
        self.settings = settings
        # Trace each tensor argument that would be traced at a concrete storage
        # offset (every one with static shapes, and with dynamic shapes
        # a non-scalar with every dimension marked static) at a symbolic storage offset
        # instead, its sizes and strides the argument's: a proof then holds at
        # every offset a call's tensor may start at, which the binding does not
        # key (``_at_symbolic_storage_offset``).  A probe binding sets it,
        # never a binding that compiles.
        self.symbolic_storage_offsets = symbolic_storage_offsets
        self.index_dtype: torch.dtype = (
            index_dtype or settings.index_dtype or torch.int32
        )
        self.wide_empty_grid = wide_empty_grid
        self._is_distributed = is_distributed
        self.process_group_name = None
        self._backend = get_backend(settings.backend)
        self._backend.validate_environment()
        rng_streams = self._backend.rng_streams()
        if settings.cute_rng_stream not in rng_streams:
            raise ValueError(
                f"cute_rng_stream={settings.cute_rng_stream!r} is not supported by "
                f"the {settings.backend} backend; expected one of "
                f"{', '.join(rng_streams)}"
            )
        # The backend's per-compile state (``Backend.new_env_state``); read
        # through the backend's typed accessor, never by name from core.
        self.backend_state: object | None = self._backend.new_env_state()
        if (
            settings.debug_dtype_asserts
            and not self._backend.supports_debug_dtype_asserts
        ):
            raise exc.BackendUnsupported(
                self._backend.name,
                "debug_dtype_asserts=True (it emits Triton tl.cast / "
                "tl.static_assert checks)",
            )
        if not settings.fp_contraction and not self._backend.controls_fp_contraction:
            raise exc.BackendUnsupported(
                self._backend.name,
                "fp_contraction=False (no FMA contraction of float multiply-adds)",
            )
        if self._backend.state is BackendState.EXPERIMENTAL:
            from torch._dynamo.utils import warn_once

            warn_once(self._backend.experimental_warning)
        warn_backend_recommendations(self._backend, device)
        # Keep 0/1 tensor dimensions symbolic. Scalar expressions can
        # distinguish zero without specializing one (key_scalar_zero).
        self.shape_env = _GuardedShapeEnv(
            specialize_zero_one=settings.static_shapes,
            duck_shape=False,
            assume_static_by_default=settings.static_shapes,
        )
        # TODO(jansel): check for guards in the shapeenv
        self.fake_mode = create_fake_tensor_mode(shape_env=self.shape_env)
        self.input_sources: dict[torch.Tensor, Source] = {}
        self._ambiguous_tensor_input_source_ids: set[int] = set()
        self._unguarded_input_aliases: dict[torch.Tensor, set[Source]] = {}
        # Positive provenance for host allocations whose layout is fixed by the
        # generated wrapper.  Track storage rather than tensor identity so a
        # deterministic view of such an allocation retains the proof, while a
        # view of a user input cannot acquire it merely because it has no direct
        # replayable input source.
        self._symbolically_exact_layout_storages: set[torch.UntypedStorage] = set()
        # Storage of every fresh wrapper allocation, whatever its layout proof:
        # its base is allocator-aligned, so a static storage offset decides the
        # base alignment of any view of it.
        self._fresh_allocation_storages: set[torch.UntypedStorage] = set()
        self._zero_filled_allocation_storages: set[torch.UntypedStorage] = set()
        # A host control-flow join has synthetic fake storage, not a runtime
        # allocation. Retain original storage separately from watched Tensor
        # owners: a view keeps its storage when its former owner calls set_.
        self._joined_tensor_storage_origins: dict[
            torch.UntypedStorage, tuple[torch.UntypedStorage, ...]
        ] = {}
        self._joined_tensor_storage_owners: dict[
            torch.UntypedStorage,
            tuple[tuple[torch.Tensor, torch.UntypedStorage], ...],
        ] = {}
        # Metadata belongs to Tensor objects, not their shared storage. A
        # selected Tensor aliases an owner; a view of it has independent shape
        # and stride metadata even though its storage origins are identical.
        self._joined_tensor_metadata_owners: dict[
            torch.Tensor, tuple[torch.Tensor, ...]
        ] = {}
        # Branches and zero-trip loop bodies share representative tensors.
        # A storage replacement makes both old and new storage ambiguous even
        # before a join is registered, including for ordinary tensor pairs.
        self._invalidated_storage_provenance: set[torch.UntypedStorage] = set()
        # The opaque host call that invalidated each storage's provenance
        # (``track_runtime_layout_mutations``) with the facts it voided, and
        # the tensors whose descriptor that refused, per call
        # (``note_descriptor_refusal``).
        self._opaque_call_sites: dict[
            torch.UntypedStorage,
            tuple[SourceLocation, tuple[set[torch.UntypedStorage], ...]],
        ] = {}
        self._descriptor_refusals: dict[SourceLocation, dict[str, None]] = {}
        self._reported_descriptor_refusals: set[tuple[SourceLocation, str]] = set()
        # Every tensor that the host code holds: an input, and each tensor
        # that it makes (``TensorType`` of a host origin). A call of the host
        # code reaches tensors beyond its arguments: one that an earlier call
        # kept, or one held by a callable that it is given (a bound method,
        # ``functools.partial``).
        # The value distinguishes the allocating tensor itself from views
        # of its storage (including views that happen to trace at offset 0).
        self._host_tensors: dict[torch.Tensor, bool] = {}
        self._unplaced_host_tensors: set[torch.Tensor] = set()
        # A wrapper selection can reuse the selected arm's fake tensor
        # instead of creating a synthetic join. Its views share the same
        # uncertainty. None means that the alternatives are not enumerable.
        self._host_storage_choices: dict[
            torch.UntypedStorage, set[torch.UntypedStorage] | None
        ] = {}
        self._host_storage_witnesses: dict[torch.UntypedStorage, None] = {}
        # Indirect native calls with owners tracked by type propagation.
        self.tracked_host_calls: set[ast.Call] = set()
        # Whether the trace holds a selection: a tensor that is one of
        # several tensors at a launch (``register_tensor_storage_join``).
        self._host_selected_tensor = False
        # Whether the host code pointed a tensor at another storage
        # (``Tensor.set_``, ``torch.utils.swap_tensors``), or can have where
        # the trace does not see it. The tensors of the trace then do not say
        # which storage a tensor has at a launch: a statement that the trace
        # ran may not run, a view keeps the storage that its tensor had when
        # it was taken, and a selection is one of the tensors merged into it.
        # ``track_runtime_layout_mutations`` sets it in two cases. A call
        # left a tensor of the host code another storage than it had: the
        # storages are compared at the call's two ends, also where the call
        # raises. And the host code makes, once the trace holds a selection,
        # a call that the trace runs as one opaque call: such a call can
        # change a storage, take a view and put the storage back, which the
        # comparison does not see, and without a selection the view has in
        # the trace the storage that it has at a launch. What a call does at
        # a launch and did not do in the trace sets nothing: a function that
        # changes a storage by a state of its own, or by the value of a
        # number that it is given. A schedule that depends on it asks the
        # launch: the CuTe backend's grouped schedules do, by the alias guard
        # of an output that is not proved fresh (``grouped_sink_alias_plan``,
        # ``_Rank3RhsGroupedProof.sink_guarded_at_launch``).
        self.host_changed_tensor_storage = False
        self.host_written_tensors: set[torch.Tensor] = set()
        # The storages of the tensors that the host code gives strides of its own
        # (``rows_lie_apart``).
        self.restrided_storages: set[torch.UntypedStorage] = set()
        # Whether the host code calls what the trace cannot see into
        # (``possibly_written_arg_indices``).
        self.host_calls_opaque_code = False
        # What the host code stores to with x[...] = y (likewise).
        self.host_subscript_stores: set[torch.Tensor] = set()
        # A wrapper tensor's sizes, strides and storage offset may all
        # supply another tensor's reduction extent after binding.
        # These expressions describe the sample only, never an equality.
        self.host_layout_samples: dict[sympy.Symbol, sympy.Expr | None] = {}
        # An observed subscript or reshape can only alias its receiver or
        # make a fresh copy. A factory always has its own fresh storage.
        # This excludes unrelated allocations, without proving alignment,
        # strides, or a definite alias with the receiver.
        self.host_layout_bases: dict[torch.UntypedStorage, torch.Tensor] = {}
        # Fresh allocations whose layout torch builds itself (every fresh
        # factory but the ``*_strided`` ones), with their layout at allocation
        # (``allocation_is_non_overlapping``).
        self._torch_laid_out_allocations: dict[
            torch.Tensor,
            tuple[tuple[int | torch.SymInt, ...], tuple[int | torch.SymInt, ...]],
        ] = {}
        # A host-selected tensor can change layout without changing the input
        # signature. Derived host results must not inherit a representative
        # layout, even when input shapes and strides are otherwise static.
        self._runtime_layout_storages: set[torch.UntypedStorage] = set()
        # Possible bases for computed subscripts, runtime-selected shapes
        # and conditional copies of a selected tensor.
        # Only for tracking effects. A runtime copy can have independent
        # storage, so these edges must never establish layout or alias facts.
        self.host_subscript_bases: dict[
            torch.UntypedStorage, set[torch.UntypedStorage]
        ] = {}
        self._runtime_layout_stride_symbols: dict[
            torch.UntypedStorage, set[sympy.Symbol]
        ] = {}
        # Each ``torch.empty_like(x)`` allocation whose layout stays a
        # runtime property: ``x`` and the allocation, then the strides its
        # host tensor takes (``runtime_layout_tensor``); read by
        # ``empty_like_template``.
        self._empty_like_templates: dict[
            torch.UntypedStorage, tuple[torch.Tensor, torch.Tensor]
        ] = {}
        self._empty_like_strides: dict[
            torch.UntypedStorage, tuple[sympy.Expr | None, ...]
        ] = {}
        self._runtime_arg_values_by_name: contextvars.ContextVar[
            dict[str, object] | None
        ] = contextvars.ContextVar(
            f"helion_runtime_arg_values_{id(self)}",
            default=None,
        )
        self._runtime_args: contextvars.ContextVar[tuple[object, ...] | None] = (
            contextvars.ContextVar(f"helion_runtime_args_{id(self)}", default=None)
        )
        # Set while ``generate_ast`` regenerates a kernel without what its gluon
        # ring lowering rejected (``RingFallback``): each such feature's reason
        # (``gluon_ring.RING_FEATURES``: "ring", "fills", "shares", "lanes",
        # "releases").
        self.ring_off: dict[str, str] = {}
        # Set while ``generate_ast`` regenerates a kernel whose accumulator rings
        # overfilled tensor memory (``AccRingsShort``): whether the dots a step
        # issues keep a ring each (no step groups), each ring's merged ring, and
        # whether per-step dots issue from the body.
        self.acc_groups_disabled = False
        self.acc_merged: dict[object, tuple[object, str, str]] | None = None
        self.acc_steps_body = False
        # Set while ``generate_ast`` regenerates a kernel whose mirrors' tagged
        # words, the compiler's pick (no ``cross_loop_transport``), a rule only
        # codegen checks refused (``TaggedRefusal``): the refusal; the mirrors
        # take keyed peer counters (``ConfigSpec.transport_picks``).
        self.tagged_mirrors_refused: str | None = None
        # The warnings ``warn_dropped`` printed for this kernel.
        self.dropped_requests: set[str] = set()
        # Whether ``warn_oversized_thread_tensor`` warned for this kernel.
        self.thread_tensor_warned = False
        self._dispatch_guards_enforced: contextvars.ContextVar[bool] = (
            contextvars.ContextVar(
                f"helion_dispatch_guards_enforced_{id(self)}",
                default=True,
            )
        )
        # The storages of the inputs that a graph copies for each call of the
        # code being generated (``graph_buffer_inputs``); None for the
        # binding's own launches.
        self._graph_cloned_inputs: contextvars.ContextVar[
            frozenset[torch.UntypedStorage] | None
        ] = contextvars.ContextVar(
            f"helion_graph_cloned_inputs_{id(self)}",
            default=None,
        )
        # Whether every call that this binding's code serves passed the
        # binding's guard facts on input sizes (``keyed_size_equalities`` and
        # the other relations that ``BoundKernel._guarded_input_facts`` keys).
        # True for a bound kernel's own launches.  An AOT cache turns it off
        # for good in a dynamic-shape binding that it takes
        # (``AOTAutotuneCache._hold_to_exported_code``): the dispatcher of
        # such a binding's export keys none of those facts, so the code is
        # launched for inputs on either side of each, and the cache times
        # the code that it exports.  The switch is for a lowering that would
        # rest on such a fact: it reads the switch and does without.  It
        # does not undo what the trace made of a fact: a size that a guard
        # fixed is a constant in every shape computed after it, and the code
        # keeps what was generated from those (KNOWN_GAPS.md,
        # aot-export-serves-other-input-classes).
        self.guard_facts_enforced: bool = True
        # Whether a call in the kernel takes an input that holds a
        # namedtuple or dataclass whose fields the fast key reads, so that
        # ``fragment_call.guard_fragment_call_input`` registers no per-call
        # guard for it.  That guard was a specialization extra, which also
        # sent the direct calls of the kernel's bindings through its cache;
        # they keep going there (``Kernel._has_keyed_call_records``,
        # ``BoundKernel._binding_of_call``, ``_prepare_direct_call``).
        self.call_input_records_keyed: bool = False
        # Whether every call that this binding's code serves has the dtypes
        # of the binding's tensor inputs, so that host code may name what
        # they fix (``generate_ast._name_promoted_dtypes``).  True for a
        # bound kernel's own launches: every specialization key holds the
        # dtypes.  An AOT cache turns it off for good in a dynamic-shape
        # binding that it takes (``AOTAutotuneCache._hold_to_exported_code``):
        # without a structural policy the dispatcher of such a binding's
        # export checks no dtype (KNOWN_GAPS.md,
        # aot-export-serves-other-input-classes), and the cache times the
        # code that it exports.  A static-shape binding that the cache takes
        # keeps it (the dispatcher of its export keys every variant by
        # dtype, shape and stride), so it is no case of
        # ``per_call_facts_released`` below, which the cache sets for both.
        self.input_dtypes_enforced: bool = True
        # Whether an AOT cache has taken this binding
        # (``AOTAutotuneCache._hold_to_exported_code``): the cache exports
        # its code into a module that is launched without the binding's
        # dispatch, and times the code that it exports, so from then on the
        # binding generates all its code as such a module's
        # (``per_call_facts_enforced`` is False for good, in every thread
        # and context that compiles for the binding).
        self.per_call_facts_released: bool = False
        self._call_fact_context: contextvars.ContextVar[
            typing.Literal["bound", "static_aot", "unbound"]
        ] = contextvars.ContextVar(
            f"helion_call_fact_context_{id(self)}", default="bound"
        )
        self._input_alignment_limit: contextvars.ContextVar[int | None] = (
            contextvars.ContextVar(
                f"helion_input_alignment_limit_{id(self)}",
                default=None,
            )
        )
        self._symbolic_stride_sources: contextvars.ContextVar[frozenset[Source]] = (
            contextvars.ContextVar(
                f"helion_symbolic_stride_sources_{id(self)}",
                default=frozenset(),
            )
        )
        self._storage_facts_enforced: contextvars.ContextVar[bool] = (
            contextvars.ContextVar(
                f"helion_storage_facts_enforced_{id(self)}",
                default=True,
            )
        )
        # Set when an input is an outer trace's FakeTensor (``_to_fake_tensor``):
        # its hints are the ones that trace chose, recorded here so that code
        # generation refuses them whether or not the FakeTensor is still alive.
        self._binds_outer_trace_inputs = False
        # Set when bound inside Inductor lowering (``inductor_lowering_context``)
        # so runtime-only pointer-alignment rewrites stay consistent with Dynamo
        # capture's host semantic fingerprint.
        self._binds_inductor_lowering = _IN_INDUCTOR_LOWERING.get()
        # With ``Backend.orders_overlapping_inputs``: the fake storage id of
        # each tensor argument that overlaps an earlier one at runtime, mapped
        # to that one's, for the barrier walks (``_storage_ids``) and the tile
        # dependencies (one allocation, ``DeviceIRAnalysis.tile_accesses``).
        self.input_storage_aliases: dict[int, int] = {}
        # Host integer helpers such as cdiv/next_power_of_2 deliberately return
        # unbacked SymInts during tracing. Preserve the config expression beside
        # that symbol so a fixed block size derived from a user tunable can still
        # be resolved for each candidate configuration.
        self.config_value_expressions: dict[sympy.Expr, ConfigValueExpression] = {}
        # The host helper call (``cdiv``, ``next_power_of_2``) behind each
        # unbacked symbol such a helper returned over other symbols, such as
        # block sizes, that are no config values: the operation and its
        # arguments, an integer or a SymInt's expression each
        # (``record_host_helper_call``).  A backend that must know what an
        # allocation's extent counts reads it here; the symbol's own origin is
        # only the tensor size it became.
        self.host_helper_calls: dict[
            sympy.Expr, tuple[str, tuple[int | sympy.Expr, ...]]
        ] = {}
        self.block_sizes: list[BlockSizeInfo] = []
        # Keep the reach of each use. A guarded and an unguarded access can
        # select the same width in tensors of the same size.
        self.block_size_indices: dict[
            tuple[int, sympy.Expr, tuple[sympy.Expr, ...]], None
        ] = {}
        # The reduction dims a subscript's static extent allocated
        # (``new_index_result``) and, for each one a reduction was lowered
        # over, the number of block sizes when the first such reduction was
        # (``record_reduction_over``).  Older versions padded such a subscript
        # to the power of two its extent rounds up to, unless a full slice of
        # the extent had a dim of its own, so that reduction allocated a
        # reduction dim of the power of two then, and the configs they saved
        # have reduction_loops entries for those dims
        # (``DeviceIR._record_legacy_reduction_loops``).
        self.subscript_extent_block_ids: set[int] = set()
        self.subscript_extent_reductions: dict[int, int] = {}
        # The static extents whose factory tensors device IR types on the dim
        # of the full slices of that extent
        # (``renew_factory_pinned_extents``).
        self.factory_joined_extents: set[int] = set()
        # During type propagation there are no FX value edges to follow yet.
        # Keep the original sizes for source-level reads of a padded tensor.
        self.logical_factory_shapes: dict[torch.Tensor, torch.Size] = {}
        # A selected length can size a second factory on the same lanes.
        self.logical_widths: dict[sympy.Basic, int | sympy.Expr] = {}
        # A selected factory size or a broadcast of index tensors can
        # need more lanes than its tile. Round the backing after resolving
        # the config and keep the block supplying its mask, if any.
        self.widened_block_ids: dict[sympy.Basic, int | None] = {}
        # When a selected factory's bound becomes the block itself, an
        # older config can still have a slot at the reduction's position.
        self.factory_reduction_positions: dict[int, int] = {}
        # A branch between literals only needs those two scan traces.
        self.logical_choices: dict[sympy.Basic, tuple[int, int]] = {}
        # On entering the body the tracer has not seen its updates yet.
        # Typing identifies only the carries that can change logical size.
        self.loop_length_axes: dict[ast.AST, dict[str, set[int]]] = {}
        self.has_padded_factories = False
        # A reduction can capture a scan or gather from another device graph.
        self.has_scan_or_gather = False
        # The root device loop type propagation is typing
        # (``TypePropagation.visit_For``); for each subscript extent's dim, the
        # root loops whose subscripts typed it while its size was literal; the
        # dims a full slice of their extent joined; and those a full slice
        # joined in one of those loops.  Typed before a full slice of its
        # extent in the same loop, such a subscript kept its padded size in
        # older versions, and so did the reductions over it, also where the
        # slice is inside a branch or an inner loop
        # (``DeviceIR._padded_range_dims``).
        self.typing_root_id: int | None = None
        self.literal_subscript_roots: dict[int, set[int]] = {}
        self.subscript_extents_joined_by_slice: set[int] = set()
        self.subscript_extents_joined_in_loop: set[int] = set()
        self.debug_shape_renames: dict[sympy.Basic, sympy.Basic] = {}
        self._debug_shape_rename_override: contextvars.ContextVar[
            dict[sympy.Basic, sympy.Basic] | None
        ] = contextvars.ContextVar(
            f"helion_debug_shape_renames_{id(self)}",
            default=None,
        )
        # The symbols of ``config_value_expressions`` no host variable names
        # (a host helper written inline, ``block_size=[next_power_of_2(foo)]``):
        # code generation substitutes the value each takes under the config
        # it compiles (``config_constants``).  Recorded once the type pass has
        # given host variables their origins (``propagate_types``).
        self.inline_config_symbols: frozenset[sympy.Symbol] = frozenset()
        try:
            from ..runtime import get_num_sm

            _num_sm = get_num_sm(device, reserved_sms=settings.persistent_reserved_sms)
        except Exception:
            _num_sm = 1
        self.config_spec = ConfigSpec(
            backend=self.backend,
            target_device_capability=target_device_capability(device),
            device=device,
            num_sm=_num_sm,
            log_restrictions_verbose=settings.autotune_log_search_space_verbose,
        )
        self.config_spec.timed_in_sequence_cycles = (
            settings.autotune_prelude_regime == "cycle"
        )
        # Correctness facts registered by compiler heuristics can depend on
        # dynamic runtime inputs even when seed generation is disabled or later
        # found ineligible. Bound-kernel caching consumes this set separately
        # from specialization requirements of heuristics that emitted seeds.
        self.compiler_fact_specialization_facts: frozenset[
            CompilerHeuristicSpecializationFact
        ] = frozenset()
        # TODO(hinriksnaer): tracing state, not env config. move to CompilerState?
        self.kernel_tensor_sizes: dict[tuple[sympy.Expr, ...], int] = (
            collections.Counter()
        )
        # TODO(hinriksnaer): tracing state, not env config. move to CompilerState?
        self.kernel_min_element_bits: int = 32  # smallest dtype bits across all tensors
        self.specialized_vars: set[sympy.Symbol] = set()
        # The specialized_vars that were 1 at this binding. Unlike
        # hl.specialize, they can differ between bindings of one signature,
        # whose dispatch schema the first binding publishes; each stays a
        # guard fact so it keys every bound kernel.
        self.singleton_vars: set[sympy.Symbol] = set()
        # Input sizes code generation relied on being equal (a block store
        # bounded by its tensor covering the tile's loop), or on having their
        # values (a block size it reads as an integer, ``from_config_int``),
        # only at this binding's values; like a guard, each keys the bound
        # kernel.
        self.keyed_size_equalities: set[tuple[sympy.Symbol, sympy.Expr]] = set()
        # Entry properties whose zero class the trace used for scalar
        # arithmetic. Standalone dispatch must replay these as well.
        self.input_zero_checks: dict[TensorPropertySource, bool] = {}
        # Layout reads in a loop bound have independent trace symbols.
        # Preserve the source operands for zero checks.
        self.layout_read_exprs: dict[sympy.Symbol, sympy.Expr] = {}
        self.helper_stride_symbols: set[sympy.Symbol] = set()
        self._closure_aliases: dict[Source, set[Source]] = {}
        # The argument guard and fast key both walk plain functions' cells.
        # A callable record's __closure__ may select a different tensor on
        # every call, even with identical field metadata.
        self.pinned_closure_owners: set[Source] = set()
        # Inputs whose rank can affect a helper or one of its layout guards.
        self.rank_checked_sources: set[Source] = set()
        self._global_tensor_sources: dict[torch.Tensor, tuple[Source, object]] = {}
        self.lifting_capture = False
        self.helper_layout_reads: set[sympy.Symbol] = set()
        self.helper_layout_conditions: dict[
            tuple[sympy.Expr, sympy.Expr],
            tuple[tuple[sympy.Symbol, TensorPropertySource], ...],
        ] = {}
        self.aliased_input_properties: dict[
            TensorPropertySource, TensorPropertySource | sympy.Integer
        ] = {}
        self.specialized_strides: set[TensorPropertySource] = set()
        # Config-backed values created by hl.register_tunable().
        self.tunable_symbols: set[sympy.Symbol] = set()
        # Revisit a declaration with the same symbol after validating its
        # snapshot. Separate call contexts need separate host variable origins.
        self.tunable_values: dict[
            tuple[str, tuple[ExtendedAST, ...]],
            torch.SymInt | torch.SymFloat | torch.SymBool,
        ] = {}
        # Repeated visits reuse exact built-in domain snapshots. Keep originals
        # alive so object IDs cannot be recycled; custom fragments stay shared.
        self.tunable_fragment_snapshots: dict[
            int, tuple[ConfigSpecFragment, ConfigSpecFragment]
        ] = {}
        # Exact primitive globals before normal symbolification. Fragment
        # constructors may snapshot these values without reading the source
        # again. Only operations with fully proved scalar operands extend it;
        # dynamic inputs and untracked helper expressions never enter this map.
        # Retain scalar occurrences, not SymPy expressions: algebraic
        # simplification can erase floating rounding, signed zero and inputs.
        # The strong scalar reference also prevents object-id reuse. These
        # records never own runtime tensors or enter persistent cache keys.
        self.fragment_global_literals: dict[
            int,
            tuple[torch.SymInt | torch.SymFloat | torch.SymBool, int | float | bool],
        ] = {}
        self._symbolic_fragment_domain_warned = False
        self.reserving_config = False
        self.reserved_fixed_blocks: set[int] = set()
        self.reserved_tunables: set[str] = set()
        self.tensor_descriptor_layout_guards: dict[
            Source, TensorDescriptorLayoutGuard
        ] = {}
        # By ``tensor_descriptor_alignment_keys``: one guard for an input's own
        # accesses, one for the views derived from it at a constant traced
        # storage offset and one for its storage base.
        self.tensor_descriptor_alignment_guards: dict[
            tuple[Source, bool | str, int], TensorDescriptorAlignmentGuard
        ] = {}
        self.bound_tensor_descriptor_alignments: dict[
            tuple[Source, bool | str, int], bool
        ] = {}
        self.runtime_input_specializations: dict[str, RuntimeInputSpecialization] = {}
        # Original inputs/proxies are retained only until frontend compilation
        # completes. Identity witnesses never become serialized cache-key data.
        self._container_identities: dict[int, tuple[object, _ContainerIdentity]] = {}
        # Opaque Python container identities cannot be guarded by value metadata.
        self.requires_fresh_binding = False
        # A host torch.ops call reached the torch-mode check
        # (type_info._is_known_host_call): the cache key records its answer.
        self.torch_mode_sensitive = False
        # Opaque helper calls can inspect a fragment's Python identity. Their
        # bindings retain explicit constexpr owners and need a bounded cache.
        self.has_opaque_fragment_inputs = False
        # Immutable classifier outputs captured from the arguments that created
        # this BoundKernel.  Codegen may run later and obtain those arguments
        # through weak references, after their storage metadata has changed.
        # Runtime-dependent optimizations must match this snapshot before they
        # consume a live alignment or aliasing fact.
        self.bound_runtime_input_specialization_results: dict[str, typing.Hashable] = {}
        # Relocatable metadata facts are exported without granting the reusable
        # storage-property/cache promises of the mapping above.
        self.bound_metadata_specialization_results: dict[str, typing.Hashable] = {}
        self._tensor_input_source_cache: dict[int, Source | None] = {}
        self.jagged_tile_parent_ids: dict[int, list[int]] = {}
        self.jagged_tile_mask_shapes: dict[int, list[torch.SymInt]] = {}
        # block id -> (begin, step) of every loop over that block, as the
        # loop's call gave them (``register_loop_start``).
        self.loop_starts: dict[int, list[tuple[object, object]]] = {}
        # Set by the Pallas backend when worklist grouping is 1 or 2 and
        # detect_compact_worklist_plan succeeds; gates the compact-worklist
        # codegen path (see helion/_compiler/pallas/compact_worklist.py).
        self.compact_worklist_plan: CompactWorklistPlan | None = None
        # Final resident-cache decision for this concrete config.  This includes
        # the cached physical window integer; runtime/codegen consumers must read
        # this instead of recomputing resident-cache eligibility.
        self.compact_worklist_resident_cache_decision: ResidentCacheDecision | None = (
            None
        )
        # Optional prep-cache descriptors admitted for this concrete config.  Kept
        # separate from the correctness-bearing resident-window decision.
        self.compact_worklist_resident_prep_hoists: tuple[ResidentPrepHoist, ...] = ()
        # Static megablocks upper bound (int) for the compact worklist grid /
        # metadata, computed at pre_codegen from static shapes.
        self.compact_worklist_upper: int = 1
        # Compact-axis tile block size (int), resolved from the config at
        # pre_codegen; used by the worklist builder and UPPER (NOT max(block_sizes)).
        self.compact_worklist_block: int = 1
        # Ordered (reduction) tile block size.  May differ from the compact block
        # (e.g. compact_block != ordered_block); resident caching sizes its window to a
        # multiple of THIS so a single ordered tile read always fits the window.
        self.compact_worklist_ordered_block: int = 1
        # Sublane tiling of the in-kernel worklist.
        self.compact_worklist_sublane: int = 1
        # Row bucket of plans with static inner loops (pallas_worklist_bucket_rows
        # below the compact block), else 0: each work item runs the compact body
        # on its live rows rounded up to a multiple of it.
        self.compact_worklist_bucket_rows: int = 0
        # Offsets-tensor parameter names the generated _build_worklist takes, in
        # order (set when the builder is emitted); used by the launcher to map
        # them to host-call arg positions.
        self.compact_worklist_offset_params: list[str] = []
        self._symint_cache: dict[object, torch.SymInt] = {}
        self._input_symint_cache: dict[Source, torch.SymInt] = {}
        # Whether type propagation is typing the target of an assignment of
        # a number (``subscript_that_nothing_compares``).
        self._uncompared_subscript = False
        self._foreign_symint_cache: dict[
            tuple[int, sympy.Expr], int | torch.SymInt
        ] = {}
        # The distributed restriction is deferred to
        # restrict_pid_types_for_persistent() so it can gate on a real per-kernel
        # signal after tracing rather than the process-global dist.is_initialized().
        # force_persistent restricts pid_types unconditionally; the symm-mem
        # signal-pad clamp is symm-mem-specific and left to
        # restrict_pid_types_for_persistent().
        if settings.autotune_force_persistent:
            self.require_persistent(reason="autotune_force_persistent is set")

        # TODO(hinriksnaer): tracing flag, not env config. move to CompilerState?
        self.has_barrier: bool = False
        # Whether views put the elements of literal dims in order (``order_of_views``).
        self.views_in_order: bool = False
        # Device code keeps ``torch.max`` or ``torch.min`` over a dim of more
        # than one element once its dead code is removed
        # (``_note_extrema_with_index`` in ``device_ir.py``), which no backend
        # compiled before their decomposition: the Triton backend gives such
        # a kernel's rolled reductions the host's bounds under every index
        # dtype (``reduction_loop_bounds_from_host``).
        self.has_extremum_with_index: bool = False
        # hl.pdl_* ops in source order, run at kernel entry or exit.
        self.pdl_entry: list[str] = []
        self.pdl_exit: list[str] = []
        # Top-level loops ahead of the entry hl.pdl_wait() (pre-wait loops: the
        # first roots, prefetch-only), and how many of them run at entry before
        # the wait (0 where the wait is not emitted: they stay ordinary roots),
        # at ``pdl_entry[pdl_pre_wait_at]``.
        self.pdl_pre_wait_loops: int = 0
        self.pdl_pre_wait_roots: int = 0
        self.pdl_pre_wait_at: int = 0
        # The root a trigger between top-level loops precedes (it also stays in
        # ``pdl_exit``, where a kernel that cannot place it runs it).
        self.pdl_trigger_root: int | None = None
        # hl.prefetch_code() calls (on targets whose code it can prefetch), in
        # source order: None prefetches the kernel's native code into L2 at entry,
        # a root index where the kernel reaches that top-level loop.
        self.prefetch_code_sites: list[int | None] = []

    def warn_symbolic_fragment_domain(self) -> None:
        """Emit at most once per binding, subject to Python's warning filters."""
        # A symbolic induction variable used only to recover a saved
        # slot says nothing about the domain on the selected steps.
        if not self.reserving_config and not self._symbolic_fragment_domain_warned:
            self._symbolic_fragment_domain_warned = True
            location = current_location()
            warnings.warn_explicit(
                "Symbolic config fragment domains are deprecated. Use hl.constexpr "
                "for domain values, or hl.specialize for integer shapes and arguments. "
                "Legacy fixed configs remain supported; symbolic domains are not "
                "snapshotted and autotuning may fail when it evaluates them.",
                FutureWarning,
                filename=location.filename,
                lineno=location.lineno or 0,
            )

    def require_persistent(self, reason: str | None = None) -> None:
        """Restrict the search space to persistent kernels. Idempotent."""
        for pid_type in ("flat", "xyz"):
            self.config_spec.disallow_pid_type(pid_type, reason=reason)

    def require_persistent_blocked(self, reason: str) -> None:
        """Restrict program-ID selection to blocked persistent execution."""
        for pid_type in ("flat", "xyz", "persistent_interleaved"):
            self.config_spec.disallow_pid_type(pid_type, reason=reason)

    def restrict_pid_types_for_persistent(self, args: Sequence[object]) -> None:
        """Restrict to persistent kernels when the kernel needs cross-rank sync.

        Called after tracing so it can gate on a real per-kernel signal (an
        ``hl.barrier()`` or a symmetric-memory tensor argument) rather than the
        process-global ``dist.is_initialized()``, which would needlessly shrink
        the search space for every kernel in a distributed process. A barrier or
        symm-mem tensor forces persistent pid_types; the signal-pad clamp is a
        symm-mem-only constraint, so a barrier-only kernel keeps its full
        ``max_num_sm_multiplier`` range.
        """
        if not dist.is_initialized() or not self.backend.kernels_sync_across_ranks:
            return

        # Two independent signals: a barrier forces persistent pid_types, while a
        # symmetric-memory kernel additionally needs the signal-pad clamp.
        # ``_is_distributed`` already folds in ``kernel_uses_symm_mem(args)``; scan
        # the args only as the newer-torch fallback when it is unset.
        uses_symm_mem = self._is_distributed
        if not uses_symm_mem:
            from .._dist_utils import is_symm_mem_tensor

            uses_symm_mem = any(
                isinstance(arg, torch.Tensor)
                and is_symm_mem_tensor(arg, self.process_group_name)
                for arg in args
            )

        if not uses_symm_mem and not self.has_barrier:
            return

        self.require_persistent(
            reason="a distributed process group is initialized (persistent "
            "kernels required)"
        )
        if uses_symm_mem:
            self._clamp_max_num_sm_multiplier_for_symm_mem()

    def _clamp_max_num_sm_multiplier_for_symm_mem(self) -> None:
        """Clamp max_num_sm_multiplier to the symmetric-memory signal-pad budget."""
        # CUDA symmetric-memory persistent-kernel sizing only. Guard on CUDA: the
        # Pallas/TPU backend traces with a cpu-device torch tensor (the torch<->jax
        # bridge), so under a multi-host (dist-initialized) serve this would call
        # get_num_sm(cpu) -> "TODO: implement for other devices" and crash the
        # kernel compile. _SymmetricMemory / SM-multiplier are irrelevant to Pallas.
        if self.device.type != "cuda":
            return

        from torch._C._distributed_c10d import _SymmetricMemory

        from .._dist_utils import max_num_blocks_for_symm_mem
        from ..runtime import get_num_sm

        num_sms = get_num_sm(
            self.device, reserved_sms=self.settings.persistent_reserved_sms
        )
        # Floor to previous power of two since PowerOfTwoFragment requires pow2 bounds
        raw_max = min(
            max_num_blocks_for_symm_mem() // num_sms,
            self.config_spec.max_num_sm_multiplier,
        )
        newmax = 1 << (raw_max.bit_length() - 1) if raw_max > 0 else 1
        if newmax < self.config_spec.max_num_sm_multiplier:
            warnings.warn(
                f"max_num_sm_multipler is reduced from {self.config_spec.max_num_sm_multiplier} to {newmax} due to the restriction of _SymmetricMemory.signal_pad_size={_SymmetricMemory.signal_pad_size}. Increase the signal pad size to allow autotuner to choose among all possible values in the range.",
                stacklevel=1,
            )
        self.config_spec.max_num_sm_multiplier = newmax

    @property
    def runtime_arg_values_by_name(self) -> dict[str, object]:
        return self._runtime_arg_values_by_name.get() or {}

    @contextlib.contextmanager
    def use_runtime_arg_values(
        self, values: dict[str, object]
    ) -> typing.Iterator[None]:
        token = self._runtime_arg_values_by_name.set(values)
        try:
            yield
        finally:
            self._runtime_arg_values_by_name.reset(token)

    @property
    def runtime_args(self) -> tuple[object, ...] | None:
        """The arguments of the call or the search that code is being
        generated or compiled for, every one of them in the order of the
        kernel's parameters, the defaults that a call leaves out included;
        None outside one.  A late specialization is evaluated on them
        (``BoundKernel._extend_descriptor_specializations``).
        ``runtime_arg_values_by_name`` is what code generation reads: the
        tensors among them, by parameter name
        (``BoundKernel._compiling_for``)."""
        return self._runtime_args.get()

    @contextlib.contextmanager
    def use_runtime_args(self, args: tuple[object, ...]) -> typing.Iterator[None]:
        token = self._runtime_args.set(args)
        try:
            yield
        finally:
            self._runtime_args.reset(token)

    @property
    def dispatch_guards_enforced(self) -> bool:
        """Whether every call the code being generated serves passed this
        binding's dispatch guards, so that what its cache key fixes (exact
        input sizes and strides under ``input_tensor_metadata``, the size and
        stride residues of a runtime input specialization) holds for each of
        them.

        True for the bound kernel's own launches: dispatch routes a call to it
        only when the call matches its key.  False while Inductor renders the
        kernel into a dynamic-shape graph (``without_dispatch_guards``): it
        binds the kernel to placeholder inputs (every dynamic size 64, every
        dynamic stride 1) and runs the code at every size the graph accepts.
        """
        return self._dispatch_guards_enforced.get()

    @contextlib.contextmanager
    def without_dispatch_guards(
        self, symbolic_strides: typing.Collection[Source] = ()
    ) -> typing.Iterator[None]:
        """Generate code that runs without this binding's dispatch guards, for
        calls whose inputs in ``symbolic_strides`` (``tensor_input_sources``)
        come at any strides (``traced_strides_hold``)."""
        token = self._dispatch_guards_enforced.set(False)
        strides_token = self._symbolic_stride_sources.set(frozenset(symbolic_strides))
        try:
            yield
        finally:
            self._symbolic_stride_sources.reset(strides_token)
            self._dispatch_guards_enforced.reset(token)

    @property
    def per_call_facts_enforced(self) -> bool:
        """Whether every call the code being generated serves comes through
        this binding's dispatch, which holds each call to the binding's
        cache key.

        True for the bound kernel's own launches.  False while code is
        generated that is launched without this binding's dispatch
        (``without_per_call_facts``): a dependency-free export and an
        ahead-of-time standalone module select by the arguments' metadata
        and hold no cache key, and Inductor launches what it renders of the
        binding from its graph (``inductor_call_facts``), so nothing that
        rests on the key, or on what the binding asks of a call that it
        launches, holds of their calls.

        One of four switches, each for other facts of a call.
        ``dispatch_guards_enforced`` holds the sizes and strides that the
        key fixes, and is off while Inductor renders the kernel into a
        dynamic-shape graph.  ``guard_facts_enforced`` holds the guard
        facts on input sizes, and an ahead-of-time cache turns it off for
        good in a binding without static shapes.  ``input_dtypes_enforced``
        holds the dtypes of the tensor inputs, which host code names, and
        the cache turns it off for good in the same bindings: a static
        export keys its variants by dtype, so the dtypes outlive this
        switch there.  This one is off around
        the generation of such a module, and for good in a binding that an
        ahead-of-time cache has taken (``per_call_facts_released``): the
        cache times the code that it exports, so the binding compiles no
        config for a measurement that its export would refuse.  Any other
        binding's own launches keep what rests on the key.
        """
        return (
            not self.per_call_facts_released
            and self._call_fact_context.get() == "bound"
        )

    @property
    def can_guard_static_aot_call(self) -> bool:
        """An AOT cache's own measured call or the exact static export of it.
        Both enter the generated host function. Inductor and dependency-free
        code generation may bypass it and cannot use its call guard.
        """
        return (
            self.per_call_facts_released
            and self.settings.static_shapes
            and self._call_fact_context.get() != "unbound"
        )

    @contextlib.contextmanager
    def without_per_call_facts(
        self, *, static_aot: bool = False
    ) -> typing.Iterator[None]:
        """Generate code for a module that is launched without this
        binding's dispatch (``per_call_facts_enforced``)."""
        token = self._call_fact_context.set(
            "static_aot"
            if static_aot and self._call_fact_context.get() != "unbound"
            else "unbound"
        )
        try:
            yield
        finally:
            self._call_fact_context.reset(token)

    @contextlib.contextmanager
    def binding_call_facts(self) -> typing.Iterator[None]:
        """Generate code for this binding's own launches: its dispatch guards
        hold, and its inputs keep their traced strides and the base alignment
        of its key (undoing ``without_dispatch_guards`` and
        ``limit_input_alignment``)."""
        tokens = (
            self._dispatch_guards_enforced.set(True),
            self._symbolic_stride_sources.set(frozenset()),
            self._input_alignment_limit.set(None),
            self._graph_cloned_inputs.set(None),
        )
        try:
            yield
        finally:
            self._graph_cloned_inputs.reset(tokens[3])
            self._input_alignment_limit.reset(tokens[2])
            self._symbolic_stride_sources.reset(tokens[1])
            self._dispatch_guards_enforced.reset(tokens[0])

    @property
    def symbolic_stride_sources(self) -> frozenset[Source]:
        """The inputs whose strides vary across the calls the code being
        generated serves (``without_dispatch_guards``); none for the bound
        kernel's own launches."""
        return self._symbolic_stride_sources.get()

    @property
    def storage_facts_enforced(self) -> bool:
        """Whether every call the code being generated serves was asked
        which of its tensor arguments share memory: the storage facts that a
        binding keys (``register_tensor_alias_specializations``) and that a
        proof of two arguments' disjoint storage rests on
        (``tensors_have_proven_disjoint_storage``).

        True for the bound kernel's own launches, whose dispatch holds each
        call to the key, and wherever a module carries the facts as a check
        of its own on every call: a dependency-free CuTe export validates
        them in its launcher (``_standalone_validate_aliases``), and the
        ahead-of-time cache's module under a structural policy exports
        their guard (``export_runtime_guards``).  False while the
        ahead-of-time cache generates its standalone module without a
        structural policy (``without_storage_facts``): its static variants
        select by the call's key (``_standalone_call_key``), in which two
        views of one memory are two tensors, its configs by its heuristic,
        and neither exports a runtime input specialization.

        Inductor's render of a kernel into a ``torch.compile`` graph does
        not enter it, though no dispatch of the binding holds the graph's
        calls.  Of the two rules that read the flag, one is asked only of a
        kernel that stores through a stack tensor by ``hl.store`` under an
        ``extra_mask``, which a capture refuses, and the other, a grouped
        worklist's alias plan, judges a graph's code by the graph's own fact
        (``inputs_are_graph_buffers``).  So does the memory-order rule of
        the CuTe lane loops, which reads both
        (``lane_memory_order.pairs_proven_for_the_calls``).
        """
        return self._storage_facts_enforced.get()

    @contextlib.contextmanager
    def without_storage_facts(self) -> typing.Iterator[None]:
        """Generate code for a module that asks no call which of its tensor
        arguments share memory (``storage_facts_enforced``)."""
        token = self._storage_facts_enforced.set(False)
        try:
            yield
        finally:
            self._storage_facts_enforced.reset(token)

    @property
    def input_alignment_limit(self) -> int | None:
        """The modulus, in bytes, of the input base-pointer residues that hold
        for every call the code being generated serves, or None for those
        the binding records.

        None for the bound kernel's own launches: dispatch checks each
        residue its runtime input specializations record.  Inductor renders
        the kernel for its graph's inputs and buffers
        (``limit_input_alignment``), which it aligns only to
        ``GPU_ALIGN_BYTES``; the placeholder inputs it binds the kernel to
        reproduce their residues only modulo that, static graphs included.
        """
        return self._input_alignment_limit.get()

    def input_residues_hold_modulo(self, alignment: int) -> bool:
        """Whether the bound base residues hold modulo ``alignment`` bytes for
        every call the code being generated serves: always, unless an Inductor
        render's ``input_alignment_limit`` is not a multiple of it."""
        limit = self.input_alignment_limit
        return limit is None or limit % alignment == 0

    @contextlib.contextmanager
    def limit_input_alignment(self, limit: int) -> typing.Iterator[None]:
        """Generate code for callers that align inputs only to ``limit`` bytes."""
        token = self._input_alignment_limit.set(limit)
        try:
            yield
        finally:
            self._input_alignment_limit.reset(token)

    @property
    def inputs_are_graph_buffers(self) -> bool:
        """Whether the code being generated runs on the buffers of a graph
        that calls it (``graph_buffer_inputs``), not on the tensors of the
        calls that dispatch routes to this binding.

        Inductor binds the kernel to example tensors, each in an allocation
        of its own, and runs the code on its graph's buffers, which may
        share memory whatever the examples' storages say
        (``graph_gives_own_memory``).
        """
        return self._graph_cloned_inputs.get() is not None

    def graph_gives_own_memory(self, tensor: torch.Tensor) -> bool:
        """Whether ``tensor`` has memory of its own at every call of the
        code being generated for a graph (``inputs_are_graph_buffers``):
        each storage that it may have (``tensor_storage_provenance``) is a
        fresh allocation of the kernel's or that of an input that the graph
        copies for the call.  Any other tensor is a buffer of the graph's,
        or may be one; so is a tensor whose storage facts a host call
        voided."""
        cloned = self._graph_cloned_inputs.get()
        assert cloned is not None, "not generating code for a graph"
        provenance = self.tensor_storage_provenance(tensor)
        return provenance is not None and all(
            fresh or origin in cloned for origin, fresh in provenance
        )

    @contextlib.contextmanager
    def graph_buffer_inputs(
        self, cloned: typing.Iterable[torch.Tensor]
    ) -> typing.Iterator[None]:
        """Generate code that a graph runs on its own buffers, where the
        graph hands the kernel a copy, made for the call, of each of its
        inputs in ``cloned``.

        What the code reads of the copies adds a check to a launch and
        refuses no config, so the caches of tuned configs do not key by them
        (``BoundKernel.extra_cache_key``).  A rule that leaves or refuses a
        config reads only that the code is a graph's
        (``inputs_are_graph_buffers``), which those caches key by with the
        render's other facts.
        """
        token = self._graph_cloned_inputs.set(
            frozenset(tensor.untyped_storage() for tensor in cloned)
        )
        try:
            yield
        finally:
            self._graph_cloned_inputs.reset(token)

    @property
    def active_debug_shape_renames(self) -> dict[sympy.Basic, sympy.Basic]:
        return self._debug_shape_rename_override.get() or self.debug_shape_renames

    @property
    def has_debug_shape_rename_override(self) -> bool:
        return self._debug_shape_rename_override.get() is not None

    @contextlib.contextmanager
    def use_debug_shape_renames(
        self, values: dict[sympy.Basic, sympy.Basic]
    ) -> typing.Iterator[None]:
        token = self._debug_shape_rename_override.set(
            {**self.debug_shape_renames, **values}
        )
        try:
            yield
        finally:
            self._debug_shape_rename_override.reset(token)

    def specialize_expr(self, expr: sympy.Expr) -> sympy.Expr:
        """Substitute any specialized vars with their concrete values."""
        if subs := {
            s: sympy.Integer(shape_env_size_hint(self.shape_env, s))
            for s in expr.free_symbols & self.specialized_vars
        }:
            # pyrefly: ignore [bad-assignment]
            expr = expr.xreplace(subs)
        return expr

    def static_kernel_tensor_extent(self, size: int | torch.SymInt) -> int | None:
        """Resolve a logical tensor extent without treating a tile as its full axis."""
        if isinstance(size, int):
            return size
        expr = self.specialize_expr(self.shape_env.simplify(size._sympy_()))
        block_id = self.resolve_block_id(size)
        if not isinstance(expr, sympy.Integer) and block_id is not None:
            block = self.block_sizes[block_id]
            if block.reduction:
                # Full-axis loads carry a reduction block symbol even when
                # the logical extent is constant. Tiled axes do not.
                expr = self.specialize_expr(self.shape_env.simplify(block.numel))
        return int(expr) if isinstance(expr, sympy.Integer) else None

    def config_constants(self, expr: sympy.Expr, config: Config) -> sympy.Expr:
        """``expr`` with each of ``inline_config_symbols`` replaced by the
        value it takes under ``config`` (``config_value_expressions``)."""
        if not self.inline_config_symbols:
            return expr
        free = expr.free_symbols
        # A tunable traced with an integer default may be selected as a
        # float in pointwise arithmetic. Let codegen print that selection
        # with its sign and precision, as it does for a float default.
        symbols = [
            symbol
            for symbol in self.inline_config_symbols
            if symbol in free
            and not (
                (entry := self.config_value_expressions[symbol]).operation == "config"
                and isinstance(key := entry.arguments[0], str)
                and isinstance(config[key], float)
            )
        ]
        if not symbols:
            return expr
        # pyrefly: ignore [bad-return]
        return expr.xreplace(
            {
                symbol: sympy.Integer(
                    self.config_value_expressions[symbol].evaluate(config)
                )
                for symbol in symbols
            }
        )

    def largest_thread_tensor(
        self, config: Config, threads: int
    ) -> tuple[tuple[int, ...], int] | None:
        """The device tensor (``kernel_tensor_sizes``) with the most elements
        per thread under ``config``, ``threads`` threads holding each: its
        shape, its blocks at their sizes under ``config``, and that count.
        None where no tensor's shape is static under ``config``."""
        sizes: dict[sympy.Basic, sympy.Basic] = {}
        for info in self.block_sizes:
            if type(value := info.from_config(config)) is int:
                # Reused reduction dims share a tile's symbol: its first owner.
                sizes.setdefault(info.symbol(), sympy.Integer(value))
        largest: tuple[tuple[int, ...], int] | None = None
        for shape in self.kernel_tensor_sizes:
            dims = [self.specialize_expr(dim).xreplace(sizes) for dim in shape]
            if not all(isinstance(dim, sympy.Integer) for dim in dims):
                continue
            static = tuple(int(dim) for dim in dims)
            elements = math.prod(static) // threads
            if largest is None or elements > largest[1]:
                largest = static, elements
        return largest

    def register_tensor_descriptor_layout_guard(
        self,
        fake_tensor: torch.Tensor,
        *,
        memory_op_index: int | None = None,
        atomic_op_index: int | None = None,
        has_derived_block_extent: bool = False,
        alignments: tuple[int, ...] = (DESCRIPTOR_BASE_ALIGNMENT,),
    ) -> None:
        """Specialize kernels on replayable tensor-descriptor predicates;
        ``alignments``: the base alignments (bytes) a descriptor of the
        tensor can need (a TMA map's 16; a Gluon ring's padded E2M1 slot's
        too, ``gluon_ops.padded_fp4_load``)."""
        if not tensor_descriptor_supports_dtype(fake_tensor.dtype):
            # No descriptor takes this tensor (``TensorDescriptorIndexingStrategy``
            # declines it), so its layout cannot change the code.
            return
        source = self.tensor_input_source(fake_tensor)
        has_direct_source = source is not None and _is_supported_tensor_input_source(
            source
        )
        # Triton tensor descriptors need a 16-byte aligned base on CUDA (TMA)
        # and on XPU, where a descriptor over a misaligned base reads from
        # the address rounded down.  Other tensor-descriptor backends retain
        # their existing legality checks and must not acquire this runtime
        # specialization.
        alignment_keys = (
            [
                key
                for alignment in alignments
                for key in self.tensor_descriptor_alignment_keys(fake_tensor, alignment)
            ]
            if self.backend.uses_triton_compiler and self.device.type in ("cuda", "xpu")
            else ()
        )
        for alignment_key in alignment_keys:
            alignment_guard = self.tensor_descriptor_alignment_guards.setdefault(
                alignment_key, TensorDescriptorAlignmentGuard()
            )
            if memory_op_index is not None:
                alignment_guard.memory_op_indices.add(memory_op_index)
            if atomic_op_index is not None:
                alignment_guard.atomic_op_indices.add(atomic_op_index)

        if not has_direct_source:
            return
        assert source is not None
        guard = self.tensor_descriptor_layout_guards.setdefault(
            source,
            TensorDescriptorLayoutGuard(
                ndim=fake_tensor.ndim,
                element_size=fake_tensor.element_size(),
            ),
        )
        if memory_op_index is not None:
            guard.memory_op_indices.add(memory_op_index)
        if atomic_op_index is not None:
            guard.atomic_op_indices.add(atomic_op_index)
        guard.has_derived_block_extent |= has_derived_block_extent

    def has_tensor_descriptor_layout_guard(self, fake_tensor: torch.Tensor) -> bool:
        source = self.tensor_input_source(fake_tensor)
        return (
            source is not None
            and _is_supported_tensor_input_source(source)
            and source in self.tensor_descriptor_layout_guards
        )

    def register_prefetch_alignment_guard(self, fake_tensor: torch.Tensor) -> None:
        """Key the bound kernel on the base alignment of an input a prefetch
        can read as TMA boxes: its tensor map needs a 16-byte aligned base on
        every launch, and nothing else (a prefetch of a view derived from the
        input too keys the input's own guard, and the storage bases its
        ``tensor_descriptor_alignment_keys`` name)."""
        for key in self._prefetch_alignment_keys(fake_tensor):
            self.tensor_descriptor_alignment_guards.setdefault(
                key, TensorDescriptorAlignmentGuard()
            ).prefetch = True

    def _prefetch_alignment_keys(
        self, fake_tensor: torch.Tensor
    ) -> tuple[tuple[Source, bool | str, int], ...]:
        keys = self.tensor_descriptor_alignment_keys(fake_tensor)
        return ((keys[0][0], False, keys[0][2]), *keys[1:]) if keys else ()

    def register_native_packed_mxfp8_guard(self, fake_tensor: torch.Tensor) -> None:
        """Key the bound kernel on what the native packed MXFP8 lowering
        reads of an input it loads through a host descriptor, whatever
        ``indexing`` says (``triton/packed_mxfp8.py``): the base alignment,
        the layout signature and whether each extent is empty, one or more.
        The input's memory-op guards are registered first."""
        source = self.tensor_input_source(fake_tensor)
        if source is not None and source in self.tensor_descriptor_layout_guards:
            self.tensor_descriptor_layout_guards[source].native_packed_mxfp8 = True
        for alignment_key in self.tensor_descriptor_alignment_keys(fake_tensor):
            if alignment_key in self.tensor_descriptor_alignment_guards:
                self.tensor_descriptor_alignment_guards[
                    alignment_key
                ].native_packed_mxfp8 = True

    def prefetch_base_is_aligned(self, fake_tensor: torch.Tensor) -> bool | None:
        """Whether every launch of the bound kernel gives a prefetch of
        ``fake_tensor`` a 16-byte aligned base: the bound kernel's snapshot of
        its owner input, keyed by ``register_prefetch_alignment_guard``; None
        when no guard keys it (no tensor-form prefetch of it)."""
        keys = self._prefetch_alignment_keys(fake_tensor)
        bound = self.bound_tensor_descriptor_alignments
        if not keys or any(key not in bound for key in keys):
            return None
        return all(bound[key] for key in keys)

    def _storage_provenance_facts(self) -> tuple[set[torch.UntypedStorage], ...]:
        """The positive layout facts of storages that
        ``_invalidate_tensor_storage_provenance`` discards."""
        return (
            self._fresh_allocation_storages,
            self._zero_filled_allocation_storages,
            self._symbolically_exact_layout_storages,
        )

    def note_descriptor_refusal(self, fake_tensor: torch.Tensor) -> None:
        """A tensor descriptor of ``fake_tensor`` refused for an unproven base
        alignment (``tensor_descriptor_base_is_aligned``): when the facts an
        opaque host call voided of its storage restore a proof (a guard of an
        input's alignment, ``tensor_descriptor_alignment_keys``, or the check
        itself), that call caused the refusal, and its warning
        (``report_descriptor_refusals``) names the tensor."""
        storage = fake_tensor.untyped_storage()
        if storage not in self._opaque_call_sites:
            return
        site, held = self._opaque_call_sites[storage]
        self._invalidated_storage_provenance.discard(storage)
        for fact in held:
            fact.add(storage)
        try:
            caused = bool(
                self.tensor_descriptor_alignment_keys(fake_tensor)
            ) or self.tensor_descriptor_base_is_aligned(fake_tensor)
        finally:
            self._invalidated_storage_provenance.add(storage)
            for fact in held:
                fact.discard(storage)
        from .host_function import HostFunction

        origin = HostFunction.current().tensor_to_origin.get(fake_tensor)
        if caused and origin is not None:
            self._descriptor_refusals.setdefault(site, {})[origin.host_str()] = None

    def report_descriptor_refusals(self) -> None:
        """Warn (``exc.HostCallDropsTensorDescriptors``) of each opaque host
        call whose voided layout facts refused tensor descriptors, naming each
        tensor once whatever the configs."""
        for site, names in self._descriptor_refusals.items():
            new = [
                name
                for name in names
                if (site, name) not in self._reported_descriptor_refusals
            ]
            if new:
                self._reported_descriptor_refusals.update((site, name) for name in new)
                warning(exc.HostCallDropsTensorDescriptors(str(site), ", ".join(new)))

    def tensor_descriptor_base_is_aligned(
        self, fake_tensor: torch.Tensor, alignment: int = DESCRIPTOR_BASE_ALIGNMENT
    ) -> bool:
        """Whether a tensor descriptor can prove its runtime base is
        ``alignment``-byte aligned (a TMA map's 16 by default)."""
        keys = self.tensor_descriptor_alignment_keys(fake_tensor, alignment)
        bound = self.bound_tensor_descriptor_alignments
        if keys and all(key in bound for key in keys):
            return all(bound[key] for key in keys)
        runtime_value = self.runtime_value_for_tensor(fake_tensor)
        # (An unkeyed runtime value proves only a TMA map's base: a wider
        # alignment needs its key.)
        if alignment == DESCRIPTOR_BASE_ALIGNMENT and (
            _concrete_tensor_satisfies_alignment_guard(runtime_value, False)
        ):
            return True
        if isinstance(runtime_value, torch.Tensor):
            return False
        if (
            fake_tensor.untyped_storage()
            not in self._symbolically_exact_layout_storages
        ):
            return False
        storage_offset = fake_tensor.storage_offset()
        return (
            isinstance(storage_offset, int)
            and (storage_offset * fake_tensor.element_size()) % alignment == 0
        )

    def _tensor_input_storage_owners(
        self, fake_tensor: torch.Tensor, *, symbolic_sizes: bool = False
    ) -> tuple[tuple[torch.Tensor, Source], ...]:
        """Trace an exact view to inputs sharing its storage, not disjoint inputs.

        This is provenance only. Different fake storages do not establish any
        runtime alias fact. Static/exact layouts retain the traced view/copy
        decision when a bound kernel is reused.  ``symbolic_sizes`` admits a
        symbolically exact view with symbolic sizes (a base-offset proof,
        which no size enters).
        """
        if (
            not (
                self.settings.static_shapes
                or self.tensor_layout_is_symbolically_exact(fake_tensor)
            )
            or not (
                symbolic_sizes
                or all(isinstance(value, int) for value in fake_tensor.size())
            )
            or not all(isinstance(value, int) for value in fake_tensor.stride())
        ):
            return ()
        return tuple(
            (tensor, source)
            for tensor, source in self.input_sources.items()
            if tensor.untyped_storage() == fake_tensor.untyped_storage()
        )

    def tensor_storage_input_source(self, fake_tensor: torch.Tensor) -> Source | None:
        """Find a unique input owner for a whole-storage runtime predicate.

        Storage-span disjointness applies to a view at any offset (pointer
        alignment only to one a multiple of 16 bytes past its owner,
        ``tensor_descriptor_alignment_source``). The caller must still
        establish its registered, cache-key-backed runtime predicate on the
        returned input Source.
        """
        source = self.tensor_input_source(fake_tensor)
        if source is not None and _is_supported_tensor_input_source(source):
            return source
        owners = self._tensor_input_storage_owners(fake_tensor)
        if len(owners) != 1:
            return None
        tensor, source = owners[0]
        if (
            id(tensor) in self._ambiguous_tensor_input_source_ids
            or not _is_supported_tensor_input_source(source)
        ):
            return None
        return source

    def tensor_alignment_owner(
        self, fake_tensor: torch.Tensor, *, symbolic_sizes: bool = False
    ) -> tuple[Source, int] | None:
        """The input whose runtime base ``fake_tensor`` starts a fixed number of bytes past.

        After a backend records host tensor placements, a wrapper that may
        move the base at launch leaves the tensor without an owner. Otherwise
        a direct input is its own owner at offset zero. A statically exact
        view of the storage of exactly one input starts the difference of
        their byte storage offsets past that input's base, so its base residue
        follows from the owner's bound residue whenever that difference is a
        constant (with dynamic shapes, both offsets may carry the input's
        symbolic storage offset).  A view of a storage several inputs share
        has none here: the residue also needs their storage bases
        (``tensor_descriptor_alignment_keys``).  Layout legality remains a
        separate proof.  ``symbolic_sizes`` also admits a view with symbolic
        sizes and static strides (a dynamic kernel's ``x.view(m, ...)``):
        no size enters the base, which only the register-MMA DAG's
        callers (``cute_tensor_base_is_aligned``) read this way so far.
        """
        if not self.tensor_placement_is_known(fake_tensor):
            return None
        return self.traced_tensor_alignment_owner(
            fake_tensor, symbolic_sizes=symbolic_sizes
        )

    def traced_tensor_alignment_owner(
        self, fake_tensor: torch.Tensor, *, symbolic_sizes: bool = False
    ) -> tuple[Source, int] | None:
        """The owner and displacement in the trace, for launch-guarded copies.

        A wrapper view may have a different displacement at launch. Callers
        without their own pointer guard must use tensor_alignment_owner.
        """
        owner = self._tensor_alignment_owner(fake_tensor, symbolic_sizes=symbolic_sizes)
        if owner is None or len(owner[2]) > 1:
            return None
        return owner[0], owner[1]

    def _tensor_alignment_owner(
        self, fake_tensor: torch.Tensor, *, symbolic_sizes: bool = False
    ) -> tuple[Source, int, tuple[Source, ...]] | None:
        """``tensor_alignment_owner``, with the inputs whose storage
        ``fake_tensor`` may lie in at run time.  Where several inputs share
        the storage (views of one tensor, under dynamic shapes) the owner is
        the one whose storage offset ``fake_tensor``'s is a constant distance
        past, but a later call may pass those inputs in separate storages
        (the cache key does not tell disjoint aliases from separate
        allocations), and the view then lies in any one of them."""
        source = self.tensor_input_source(fake_tensor)
        if source is not None and _is_supported_tensor_input_source(source):
            return source, 0, (source,)
        if (
            not (
                self.settings.static_shapes
                or self.tensor_layout_is_symbolically_exact(fake_tensor)
            )
            or not (
                symbolic_sizes
                or all(isinstance(value, int) for value in fake_tensor.size())
            )
            or not all(isinstance(value, int) for value in fake_tensor.stride())
        ):
            return None

        def byte_offset(tensor: torch.Tensor) -> sympy.Expr:
            offset = tensor.storage_offset()
            expr = (
                offset._sympy_()
                if isinstance(offset, torch.SymInt)
                else sympy.Integer(offset)
            )
            return sympy.Mul(expr, tensor.element_size())

        candidates = self._tensor_input_storage_owners(
            fake_tensor, symbolic_sizes=symbolic_sizes
        )
        owners = [
            (candidate, delta)
            for tensor, candidate in candidates
            if (
                # pyrefly: ignore [unsupported-operation]
                delta := sympy.expand(byte_offset(fake_tensor) - byte_offset(tensor))
            ).is_Integer
            and id(tensor) not in self._ambiguous_tensor_input_source_ids
        ]
        if len(owners) != 1 or not all(
            _is_supported_tensor_input_source(candidate) for _, candidate in candidates
        ):
            return None
        return (
            owners[0][0],
            int(owners[0][1]),
            tuple(candidate for _, candidate in candidates),
        )

    def tensor_descriptor_alignment_keys(
        self, fake_tensor: torch.Tensor, alignment: int = DESCRIPTOR_BASE_ALIGNMENT
    ) -> tuple[tuple[Source, bool | str, int], ...]:
        """The alignment guards a descriptor of ``fake_tensor`` needs for an
        ``alignment``-byte aligned base (the keys' last item; a TMA map's 16
        by default), empty when none proves it.

        First its owner's (``_tensor_alignment_owner``, when ``fake_tensor``
        starts a multiple of the alignment past it): the owner's base, and whether
        ``fake_tensor`` is a view derived from it at a constant traced storage
        offset.  Such a view's guard also requires the input at a zero storage
        offset: there the view's storage offset, which the trace fixes, is its
        distance past the input.  A view whose offset carries the input's
        symbolic one (dynamic shapes) is a constant distance past the input's
        base at any offset.  Where several inputs share the storage, then the
        storage base of each (``STORAGE_BASE_ALIGNMENT``): the view lies that
        distance past the owner's offset in one of their storages, so its base
        residue is the distance's when every storage base is aligned."""
        owner = self._tensor_alignment_owner(fake_tensor)
        if owner is None or owner[1] % alignment != 0:
            return ()
        source, _, candidates = owner
        key = (
            source,
            source != self.tensor_input_source(fake_tensor)
            and not _storage_offset_is_symbolic(fake_tensor),
            alignment,
        )
        if len(candidates) == 1:
            return (key,)
        return (
            key,
            *((input_, STORAGE_BASE_ALIGNMENT, alignment) for input_ in candidates),
        )

    def tensor_descriptor_alignment_source(
        self, fake_tensor: torch.Tensor
    ) -> Source | None:
        """The input whose base-alignment guard a descriptor of
        ``fake_tensor`` reuses (``tensor_descriptor_alignment_keys``): itself,
        or the input ``_tensor_alignment_owner`` names for a statically exact
        view starting a constant multiple of 16 bytes past it (e.g. a
        row-block slice of a weight).  Layout legality remains a separate
        proof."""
        keys = self.tensor_descriptor_alignment_keys(fake_tensor)
        return keys[0][0] if keys else None

    def snapshot_tensor_descriptor_alignments(
        self, root_values: typing.Mapping[str, object]
    ) -> None:
        """Capture descriptor base-alignment facts for this bound kernel."""
        self.bound_tensor_descriptor_alignments = {
            key: _concrete_tensor_satisfies_alignment_guard(value, key[1], key[2])
            for key in self.tensor_descriptor_alignment_guards
            if (value := _replay_tensor_input_source(key[0], root_values)) is not None
        }

    def tensor_input_source(self, fake_tensor: torch.Tensor) -> Source | None:
        """Return a replayable source for a direct or container tensor input."""
        cache_key = id(fake_tensor)
        if cache_key in self._tensor_input_source_cache:
            return self._tensor_input_source_cache[cache_key]
        if cache_key in self._ambiguous_tensor_input_source_ids:
            self._tensor_input_source_cache[cache_key] = None
            return None

        source = self.input_sources.get(fake_tensor)
        from .host_function import HostFunction

        root_values = HostFunction.current().params.arguments
        if (
            source is not None
            and _is_supported_tensor_input_source(source)
            and _replay_tensor_input_source(source, root_values) is fake_tensor
        ):
            result = source
        else:
            result = _search_tensor_input_source(fake_tensor, root_values)

        self._tensor_input_source_cache[cache_key] = result
        return result

    def captured_tensor_source(self, fake_tensor: torch.Tensor) -> Source | None:
        """The closure cell that a captured tensor is read from on every call
        (``_is_captured_tensor_input_source``), or None: an input, a tensor
        the kernel made, or a capture that two cells hold."""
        if id(fake_tensor) in self._ambiguous_tensor_input_source_ids:
            return None
        source = self.input_sources.get(fake_tensor)
        if source is None or not _is_captured_tensor_input_source(source):
            return None
        return source

    def tensor_stride_input_source(self, fake_tensor: torch.Tensor) -> Source | None:
        """Resolve a runtime stride source, including an aliased input leaf.

        Full, fast and prepared dispatch guard the input tensor alias partition,
        so any recorded path to this exact receiver supplies its current stride.
        Keep the unique-owner query conservative for consumers that need storage
        ownership rather than receiver identity.
        """
        source = self.tensor_input_source(fake_tensor)
        if source is not None:
            return source
        if id(fake_tensor) not in self._ambiguous_tensor_input_source_ids:
            return None
        source = self.input_sources.get(fake_tensor)
        from .host_function import HostFunction

        if (
            source is not None
            and _is_supported_tensor_input_source(source)
            and _replay_tensor_input_source(
                source, HostFunction.current().params.arguments
            )
            is fake_tensor
        ):
            return source
        return None

    def tensor_layout_is_symbolically_exact(self, tensor: torch.Tensor) -> bool:
        """Whether the wrapper determines this tensor's layout exactly.

        This is intentionally a positive proof.  Absence from ``input_sources``
        is insufficient: input views and aliases also commonly lack a direct
        source.  Storage identity lets deterministic views of either a proven
        compiler allocation or inputs that are all fully stride-specialized
        (every input owning the storage) share the proof without separately
        classifying every view operation.
        """
        storage = tensor.untyped_storage()
        if storage in self._invalidated_storage_provenance:
            return False
        if storage in self._symbolically_exact_layout_storages:
            return True

        # A view does not have its own replayable input source.  Its layout is
        # nevertheless fixed when every input owning its storage has every
        # stride explicitly specialized: a deterministic view of any of them
        # takes its strides from specialized ones.  Inputs share a storage
        # when they are views of one tensor (dynamic shapes trace that
        # aliasing); each has its own metadata, so each must be specialized,
        # and an input bound twice has no single source.
        input_aliases = tuple(
            (input_tensor, source)
            for input_tensor, source in self.input_sources.items()
            if input_tensor.untyped_storage() == storage
        )
        return bool(input_aliases) and all(
            id(input_tensor) not in self._ambiguous_tensor_input_source_ids
            and all(
                TensorPropertySource(source, TensorProperty.STRIDE, dim)
                in self.specialized_strides
                for dim in range(input_tensor.ndim)
            )
            for input_tensor, source in input_aliases
        )

    def known_stride(self, tensor: torch.Tensor, dim: int) -> int | None:
        """``tensor.stride(dim)`` when every call the kernel serves has it,
        else None (the stride is read at run time).

        A dynamic-shape kernel's traced stride is only the first call's
        unless something fixes it: the wrapper allocating the tensor, or an
        ``hl.specialize`` of the stride. A subsequent host metadata mutation
        voids that entry-stride specialization.
        """
        v = tensor.stride(dim)
        # Only literalize a dynamic-kernel stride with positive provenance that
        # the generated wrapper fixes this layout.  A missing input source is
        # not such a proof: views and aliases of inputs commonly have none.
        if isinstance(v, int) and self.tensor_layout_is_symbolically_exact(tensor):
            return v
        source = self.tensor_input_source(tensor)
        # An explicitly specialized input stride remains known only while host
        # metadata mutations have not made its layout a runtime property.
        if (
            source is not None
            and not self.tensor_has_runtime_layout(tensor)
            and TensorPropertySource(source, TensorProperty.STRIDE, dim)
            in self.specialized_strides
        ):
            return int(v)
        if isinstance(v, int) and self.settings.static_shapes:
            return v
        from .host_function import HostFunction

        # A symmetric tensor's peer views share its static layout.
        if (
            isinstance(v, int)
            and tensor.untyped_storage()
            in HostFunction.current().compiler_state.static_peer_layouts
        ):
            return v
        return None

    def tensor_may_select_storage(self, tensor: torch.Tensor) -> bool:
        """Whether a host selection may reuse this tensor's traced storage."""
        # A pick of a view of x does not make x itself a pick. A placed
        # host tensor has a path to its input or allocation with no
        # intervening selection. Its input span can still prove that
        # every possible owner of the view is apart from another input.
        return (
            bool(self._host_storage_choices)
            and tensor.untyped_storage() in self._host_storage_choices
            and (
                tensor not in self._host_tensors
                or not self.tensor_placement_is_known(tensor)
            )
        )

    def tensor_storage_provenance(
        self, tensor: torch.Tensor
    ) -> tuple[tuple[torch.UntypedStorage, bool], ...] | None:
        """Possible storage origins and positive allocation facts for each.

        An ordinary fake tensor contributes its storage, not proof of freshness.
        Only an independently recorded factory allocation or guarded input
        source can establish disjointness for that origin.
        """
        storage = tensor.untyped_storage()
        joins = self._joined_tensor_storage_origins
        if self._host_storage_choices and (
            storage in joins or self.tensor_may_select_storage(tensor)
        ):
            # A choice can feed a join or be a join itself. Check even
            # the intermediate storages before dropping synthetic ones.
            alternatives = self.tensor_storage_alternatives(tensor, known_only=True)
            if any(
                self._host_storage_choices.get(s, ()) is None
                or s in self._invalidated_storage_provenance
                for s in alternatives
            ):
                return None
            origins = tuple(s for s in alternatives if s not in joins)
        else:
            origins = joins.get(storage, (storage,))
            if storage in self._invalidated_storage_provenance or any(
                origin in self._invalidated_storage_provenance for origin in origins
            ):
                return None
        return tuple(
            (origin, origin in self._fresh_allocation_storages) for origin in origins
        )

    def fresh_allocation_is_disjoint_from_input(
        self, allocation: torch.Tensor, tensor: torch.Tensor
    ) -> bool:
        """A surviving allocation fact proves independence from older inputs.

        Opaque effects discard every allocation fact already known at the call.
        A later fresh allocation is therefore independent of a direct input even
        when that input's earlier span proof is invalid. A synthetic joined
        storage is never such an input or a direct allocation.
        """
        allocation_storage = allocation.untyped_storage()
        input_storage = tensor.untyped_storage()
        return (
            allocation_storage != input_storage
            and allocation_storage not in self._joined_tensor_storage_origins
            and input_storage not in self._joined_tensor_storage_origins
            and not self.tensor_may_select_storage(tensor)
            and self.tensor_storage_provenance(allocation)
            == ((allocation_storage, True),)
            and any(
                known.untyped_storage() == input_storage for known in self.input_sources
            )
        )

    def _invalidate_tensor_storage_provenance(
        self, storages: typing.Iterable[torch.UntypedStorage]
    ) -> None:
        """Discard facts permanently; later input guards cannot restore them."""
        invalid = self._invalidated_storage_provenance
        invalid.update(storages)
        # A join is an alias of one of its owners at runtime. Propagate both
        # upward from a changed owner and downward from a changed receiver,
        # including through nested joins and owners' current/original storage.
        changed = True
        while changed:
            changed = False
            for storage, origins in self._joined_tensor_storage_origins.items():
                related = {storage, *origins}
                for owner, original in self._joined_tensor_storage_owners[storage]:
                    related.update((original, owner.untyped_storage()))
                if invalid.intersection(related) and not related <= invalid:
                    invalid.update(related)
                    changed = True
        self._fresh_allocation_storages.difference_update(invalid)
        self._zero_filled_allocation_storages.difference_update(invalid)
        self._symbolically_exact_layout_storages.difference_update(invalid)

    def host_holds_tensor(self, tensor: torch.Tensor) -> bool:
        if tensor in self._host_tensors:
            return True
        origins = self._joined_tensor_storage_origins.get(tensor.untyped_storage())
        return bool(origins) and any(
            held.untyped_storage() in origins for held in self._host_tensors
        )

    def register_host_tensor(self, tensor: torch.Tensor) -> None:
        """Record a tensor that the host code holds:
        ``track_runtime_layout_mutations`` watches the storage of each
        across every call of the host code."""
        self._host_tensors.setdefault(tensor, False)

    def record_host_tensor_selection(
        self, tensor: torch.Tensor, choices: typing.Iterable[torch.Tensor] | None
    ) -> None:
        """Record additional possible storage owners of a traced selection.

        Unlike a synthetic join, the result may be one of the candidates
        itself. Multiple selections can therefore add edges to one storage.
        """
        storage = tensor.untyped_storage()
        if choices is None:
            self._host_storage_choices[storage] = None
            return
        others = {t.untyped_storage() for t in choices}
        others.discard(storage)
        # A symbolic index may already have joined all the candidates.
        others.difference_update(self._joined_tensor_storage_origins.get(storage, ()))
        if others:
            existing = self._host_storage_choices.setdefault(storage, set())
            if existing is not None:
                existing.update(others)

    def record_host_tensor_placements(
        self,
        views: typing.Mapping[torch.Tensor, torch.Tensor],
        moved: set[torch.Tensor],
    ) -> None:
        """Require a proved path from each host tensor to its runtime base.

        A backend supplies the view operations whose traced displacement
        holds at launch, and tensors that a wrapper may move in place even
        when the trace sees no change. Storage identity alone cannot tell
        a relative slice from a view at an absolute storage offset.
        """
        # A selection may be the very same Tensor as one of its operands.
        # The same holds for two arguments passed the same object, even
        # when the static trace made a distinct stand-in for each. The
        # binding keys that identity partition.
        for tensor in tuple(moved):
            moved.update(self._joined_tensor_metadata_owners.get(tensor, ()))
        moved_inputs = moved.intersection(self.input_sources)
        if moved_inputs:
            identities = {id(self.runtime_value_for_tensor(t)) for t in moved_inputs}
            moved.update(
                t
                for t in self.input_sources
                if id(self.runtime_value_for_tensor(t)) in identities
            )
        # The trace registers a view after its base. A caller can supply
        # the edges in any order, including for nested view expressions.
        placed: set[torch.Tensor] = set()
        for tensor, allocated in self._host_tensors.items():
            if (
                tensor in moved
                or tensor.untyped_storage() in self._invalidated_storage_provenance
            ):
                continue
            if allocated or tensor in self.input_sources or views.get(tensor) in placed:
                placed.add(tensor)
        self._unplaced_host_tensors = self._host_tensors.keys() - placed
        if None in self._host_storage_choices.values():
            # A skipped assignment can name any input or local, including
            # one never read through its own name by the device code.
            self._host_storage_witnesses = dict.fromkeys(
                t.untyped_storage() for t in self._host_tensors
            )

    def tensor_placement_is_known(self, tensor: torch.Tensor) -> bool:
        """Whether a host tensor's traced offset can be used for alignment.

        For a view of an input only its displacement from the input counts.
        The caller still proves the root's alignment and the displacement's
        residue. Compiler temporaries are outside the host trace.
        """
        return tensor not in self._unplaced_host_tensors

    def register_tensor_storage_join(
        self,
        result: torch.Tensor,
        branches: typing.Sequence[torch.Tensor],
        *,
        same_origin: bool = False,
    ) -> None:
        """Flatten host-join alternatives without granting allocation provenance.

        ``same_origin`` says that the branches are the values of one
        expression: a body that the trace visits twice merges each value with
        the one of its first visit.
        """
        result_storage = result.untyped_storage()
        origins: dict[torch.UntypedStorage, None] = {}
        owners: dict[int, tuple[torch.Tensor, torch.UntypedStorage]] = {}
        metadata_owners: dict[int, torch.Tensor] = {}
        for branch in branches:
            branch_storage = branch.untyped_storage()
            provenance = self.tensor_storage_provenance(branch)
            if provenance is None:
                self._invalidated_storage_provenance.add(result_storage)
            else:
                origins.update((storage, None) for storage, _fresh in provenance)
            # Keep the intermediate joined Tensor as well as its leaf owners.
            # Tensor objects sharing a storage can later change independently.
            for owner in self._joined_tensor_storage_owners.get(branch_storage, ()):
                owners.setdefault(id(owner[0]), owner)
            owners.setdefault(id(branch), (branch, branch_storage))
            for owner in self._joined_tensor_metadata_owners.get(branch, ()):
                metadata_owners.setdefault(id(owner), owner)
            metadata_owners.setdefault(id(branch), branch)
        self._joined_tensor_storage_origins[result_storage] = tuple(origins)
        self._joined_tensor_storage_owners[result_storage] = tuple(owners.values())
        self._joined_tensor_metadata_owners[result] = tuple(metadata_owners.values())
        if not same_origin or self.typing_root_id is None:
            # Two tensors merged at a join of the control flow, wherever it
            # stands, and the tensors that one statement of a host loop makes
            # over its iterations. Not a value that a device loop merges with
            # itself on the second visit of its body (a tile's index): the
            # launch has no tensor of the host code for it.
            self._host_selected_tensor = True

    def _invalidate_mutated_tensor_storage_joins(self) -> None:
        """A mutation permanently invalidates the original alias alternatives."""
        changed = set()
        for storage, owners in self._joined_tensor_storage_owners.items():
            for tensor, original_storage in owners:
                current = tensor.untyped_storage()
                if current is not original_storage:
                    # Never substitute the current owner: earlier views retain
                    # old storage, and a traced sibling may not run at runtime.
                    changed.update((storage, original_storage, current))
        if changed:
            # However the owner came by its storage: a call that raised and
            # was run again made the change in its first attempt.
            self.host_changed_tensor_storage = True
            self._invalidate_tensor_storage_provenance(changed)

    def tensor_may_have_host_write(self, tensor: torch.Tensor) -> bool:
        # A host selection can return the tensor itself, so even a write
        # that left the sample unchanged may change its rank on reuse.
        return tensor in self.host_written_tensors or any(
            any(
                owner is tensor
                for owner in self._joined_tensor_metadata_owners.get(receiver, ())
            )
            for receiver in self.host_written_tensors
        )

    def tensor_layout_alternatives(
        self, tensor: torch.Tensor
    ) -> tuple[torch.Tensor, ...] | None:
        """Original tensor views that a host selection can return.

        Storage provenance alone cannot recover a view's stride or address
        offset. An arbitrary view *of* a join has no such direct alternatives.
        """
        if tensor.untyped_storage() not in self._joined_tensor_storage_origins:
            return (tensor,)
        owners = self._joined_tensor_metadata_owners.get(tensor)
        if not owners:
            return None
        leaves = []
        for owner in owners:
            if owner.untyped_storage() not in self._joined_tensor_storage_origins:
                leaves.append(owner)
            elif owner not in self._joined_tensor_metadata_owners:
                return None
        return tuple(leaves) or None

    def tensor_storage_alternatives(
        self, tensor: torch.Tensor, *, known_only: bool = False
    ) -> tuple[torch.UntypedStorage, ...]:
        """Storages that ``tensor`` can have at a launch of a kernel whose
        host code points no tensor at another storage
        (``host_changed_tensor_storage``): its own and, where a host
        selection merged tensors into it, the storage of each of them,
        through nested selections. Include wrapper choices that reused
        one arm's storage and possible bases of computed subscripts and
        reshapes even if the example took a copy.

        A view of a selection shares them, and they stay recorded behind a
        call of the host code at which ``tensor_storage_provenance`` discards
        what it knew. An unknown choice may overlap every host tensor.
        Only ask for ``known_only`` when separately rejecting unknown choices
        or checking actual overlap at launch.
        """
        found: dict[torch.UntypedStorage, None] = {}
        storage = tensor.untyped_storage()
        if storage in self._host_storage_choices and not self.tensor_may_select_storage(
            tensor
        ):
            return (storage,)
        pending = [storage]
        unknown = False
        while pending:
            storage = pending.pop()
            if storage in found:
                continue
            found[storage] = None
            choices = self._host_storage_choices.get(storage, ())
            if choices is None:
                unknown = True
            elif choices:
                pending.extend(choices)
            if storage not in self._fresh_allocation_storages:
                pending.extend(self.host_subscript_bases.get(storage, ()))
            pending.extend(
                original
                for _owner, original in self._joined_tensor_storage_owners.get(
                    storage, ()
                )
            )
        if unknown and not known_only:
            found.update(self._host_storage_witnesses)
        return tuple(found)

    def tensor_storage_is_compiler_allocated(self, fake_tensor: torch.Tensor) -> bool:
        """Whether ``fake_tensor`` views storage a wrapper factory freshly allocated.

        Such storage starts at an allocator-aligned base, so the base alignment
        of a view follows from its static storage offset.  Lacking an input
        source is not enough: input views and dtype-punning aliases lack one
        too while inheriting an arbitrary runtime base.
        """
        storage = fake_tensor.untyped_storage()
        return (
            storage in self._fresh_allocation_storages
            and not self.tensor_may_select_storage(fake_tensor)
        )

    def register_compiler_allocation_replacement(
        self, original: torch.Tensor, replacement: torch.Tensor
    ) -> None:
        """Retain allocation facts after rewriting a proved host factory.

        The caller must rewrite the runtime allocation as well as its fake
        value, preserving the factory's initialization. This is not a proof
        for arbitrary tensor conversions or synthetic control-flow joins.
        Layout facts remain separate and are not transferred here.
        """
        original_storage = original.untyped_storage()
        replacement_storage = replacement.untyped_storage()
        if (
            original_storage not in self._fresh_allocation_storages
            or replacement_storage == original_storage
        ):
            return
        self._fresh_allocation_storages.add(replacement_storage)
        if original_storage in self._zero_filled_allocation_storages:
            self._zero_filled_allocation_storages.add(replacement_storage)

    def tensor_has_canonical_contiguous_strides(self, tensor: torch.Tensor) -> bool:
        """Prove the canonical dense formula without ordering by size hints."""
        expected: int | torch.SymInt = 1
        for size, stride in reversed(
            tuple(zip(tensor.size(), tensor.stride(), strict=True))
        ):
            if not self.known_equal(stride, expected):
                return False
            expected = expected * torch.sym_max(1, size)
        return True

    def _prove_empty_like_layout(
        self, tensor: torch.Tensor, result: torch.Tensor
    ) -> bool:
        from .runtime_tensor_guards import _guard_canonical_layout

        # In rank one, compaction always yields stride one for a nondegenerate
        # extent. Empty/singleton tensors instead preserve arbitrary strides.
        if tensor.ndim == 0 or (
            tensor.ndim == 1 and isinstance(tensor.size(0), int) and tensor.size(0) > 1
        ):
            if tensor.ndim:
                with torch.no_grad():
                    result.as_strided_(result.size(), (1,), result.storage_offset())
            return True
        if (
            tensor.ndim == 1
            and isinstance(tensor.size(0), torch.SymInt)
            and not self.tensor_has_canonical_contiguous_strides(tensor)
        ):
            # A noncanonical one-dimensional input still compacts to stride
            # one when its actual extent exceeds one. Zero/singleton inputs
            # share the runtime-stride path without changing their metadata.
            if _guard_canonical_layout(
                self, tensor, require_input=False, coalesce_degenerate=True
            ) == (2,):
                with torch.no_grad():
                    result.as_strided_(result.size(), (1,), result.storage_offset())
                return True
        if self.tensor_has_runtime_layout(tensor):
            return False
        trusted = (
            self.settings.static_shapes
            or self.tensor_layout_is_symbolically_exact(tensor)
        )
        if trusted and all(
            isinstance(value, int) for value in (*tensor.size(), *tensor.stride())
        ):
            return True
        if not (
            self.tensor_has_canonical_contiguous_strides(tensor)
            and self.tensor_has_canonical_contiguous_strides(result)
        ):
            return False
        classes = _guard_canonical_layout(self, tensor, require_input=not trusted)
        if classes is None:
            return False
        # Guarded extent classes make the clamp explicit without asking
        # ShapeEnv to simplify Max(1, size) using its bind-time ranges.
        strides: list[int | torch.SymInt] = []
        expected: int | torch.SymInt = 1
        for size, extent_class in reversed(
            tuple(zip(result.size(), classes, strict=True))
        ):
            strides.append(expected)
            expected = expected * (size if extent_class in (None, 2) else 1)
        shape = tuple(
            size if extent_class in (None, 2) else extent_class
            for size, extent_class in zip(result.size(), classes, strict=True)
        )
        with torch.no_grad():
            result.as_strided_(shape, tuple(reversed(strides)), result.storage_offset())
        return True

    def forget_allocation_fill(self, tensor: torch.Tensor) -> None:
        """Retain the proof of fresh storage when the initial value can vary."""
        self._zero_filled_allocation_storages.discard(tensor.untyped_storage())

    def tensor_storage_is_zero_filled_allocation(
        self, fake_tensor: torch.Tensor
    ) -> bool:
        """Whether ``fake_tensor`` views fresh wrapper storage filled with ``+0``.

        ``torch.zeros`` and friends, or a ``full`` with a literal positive
        zero, recorded by ``register_tensor_factory_layout``.  The zeros are
        the storage's initial contents only; what the host and the kernel do
        to it afterwards is the caller's proof.
        """
        storage = fake_tensor.untyped_storage()
        return (
            storage in self._zero_filled_allocation_storages
            and not self.tensor_may_select_storage(fake_tensor)
        )

    def allocation_is_non_overlapping(self, tensor: torch.Tensor) -> bool:
        """Whether ``tensor`` is a fresh wrapper allocation whose layout torch
        builds itself, unchanged since: distinct elements at distinct addresses
        in every call, whatever its sizes.  ``torch.empty`` / ``zeros`` /
        ``ones`` / ``full`` / ``new_*`` lay out contiguously (or in a memory
        format), the ``*_like`` factories, ``clone`` and ``constant_pad_nd``
        as a permutation of a dense layout (``torch.empty_permuted``), even
        for a non-dense input; only the ``*_strided`` factories take the
        caller's strides.  The tensor itself, not a view of its storage, whose
        metadata may differ."""
        entry = self._torch_laid_out_allocations.get(tensor)
        if entry is None:
            return False
        if tensor.untyped_storage() in self._invalidated_storage_provenance:
            return False
        sizes, strides = entry
        if len(sizes) != tensor.dim():
            return False
        return all(
            itertools.starmap(
                self.known_equal,
                zip(
                    (*sizes, *strides), (*tensor.size(), *tensor.stride()), strict=True
                ),
            )
        )

    def layout_is_non_overlapping(self, tensor: torch.Tensor) -> bool:
        """Whether ``tensor`` maps distinct elements to distinct addresses in
        every call: a fresh allocation torch lays out itself
        (``allocation_is_non_overlapping``), or each dimension's stride,
        smallest first, passes the offsets the dimensions with smaller strides
        reach.  Symbolic strides count when the generated wrapper lays the
        tensor out from its sizes; the order is taken only where it is
        provable, never guarded."""
        if self.allocation_is_non_overlapping(tensor):
            return True
        if not self.traced_strides_hold(tensor):
            return False
        exact = self.tensor_layout_is_symbolically_exact(tensor)
        dims: list[tuple[int | torch.SymInt, int | torch.SymInt]] = []
        for dim, size in enumerate(tensor.size()):
            if statically_known_true(size == 1):
                continue
            # A stride the cache key leaves open, as under dynamic shapes, may
            # be any in a later call, an expanded view's 0 included; one the
            # wrapper computes from the sizes (an allocation) is that
            # expression in every call.
            stride = self.known_stride(tensor, dim)
            if stride is None and exact:
                stride = tensor.stride(dim)
            if stride is None:
                return False
            dims.append((size, stride))
        reach: int | torch.SymInt = 0
        while dims:
            # The provably smallest stride (sorting symbolic strides would guard).
            smallest = next(
                (
                    i
                    for i, (_, stride) in enumerate(dims)
                    if all(statically_known_true(stride <= other) for _, other in dims)
                ),
                None,
            )
            if smallest is None:
                return False
            size, stride = dims.pop(smallest)
            if not statically_known_true(stride > reach):
                return False
            reach = reach + (size - 1) * stride
        return True

    def rows_lie_apart(self, tensor: torch.Tensor) -> bool:
        """Whether two indices of ``tensor`` never name one element in the calls that
        the binding serves: by a proof (``layout_is_non_overlapping``), or because it is
        an argument, an allocation or a view of one, and none of these overlaps itself
        in the call that made the binding.

        With dynamic shapes the key leaves an argument's strides open, but it says
        which arguments overlap themselves (``rows_overlap``): a call with such an
        argument has a binding of its own.  A view overlaps itself in one call and not
        in another only if the host code gives it strides, as
        ``x.as_strided((8, 12), (x.size(0), 1))`` does (``restrided_storages``).

        Inductor lowers a kernel from example inputs, with a stride of 1 for each that
        the graph keeps open (``traced_strides_hold``).  They count as usual ones: a
        graph holds an argument whose rows overlap densely, so what two rows share is
        wrong there in any tiles."""
        if self.layout_is_non_overlapping(tensor):
            return True
        storage = tensor.untyped_storage()
        bases = [
            base
            for base in (*self.input_sources, *self._torch_laid_out_allocations)
            if base.untyped_storage() == storage
        ]
        if (
            not bases
            or storage in self.restrided_storages
            or not all(
                _is_supported_tensor_input_source(self.input_sources[base])
                for base in bases
                if base in self.input_sources
            )
        ):
            return False
        if self._binds_inductor_lowering:
            return not any(
                type(stride) is int and stride == 0 for stride in tensor.stride()
            )
        return not any(
            rows_overlap(
                [self.size_hint(size) for size in value.size()],
                [self.size_hint(stride) for stride in value.stride()],
            )
            for value in (tensor, *bases)
        )

    def tensor_has_runtime_layout(self, tensor: torch.Tensor) -> bool:
        return tensor.untyped_storage() in self._runtime_layout_storages

    def empty_like_template(self, tensor: torch.Tensor) -> torch.Tensor | None:
        """The tensor ``x`` when ``tensor`` has the storage, the sizes,
        storage offset 0 and the runtime strides (``runtime_layout_tensor``)
        of the host code's ``torch.empty_like(x)`` -- the allocation, or a
        view that keeps its layout, not relaid by later host code -- and the
        host code points no tensor at another storage, and no call it makes
        that the trace cannot see into (``track_runtime_layout_mutations``)
        voids the provenance of the allocation's or ``x``'s storage; else
        None.  Its strides at a launch are the ones ``torch.empty_like``
        derives from ``x``'s sizes and strides then, which a backend that
        keys ``x``'s strides can derive too."""
        storage = tensor.untyped_storage()
        strides = self._empty_like_strides.get(storage)
        if strides is None or self.host_changed_tensor_storage:
            return None
        template = self._empty_like_templates[storage][0]
        invalid = self._invalidated_storage_provenance
        if (
            storage in invalid
            or template.untyped_storage() in invalid
            or tensor.ndim != template.ndim
            or not self.known_equal(tensor.storage_offset(), 0)
            or not all(
                itertools.starmap(
                    self.known_equal, zip(tensor.size(), template.size(), strict=True)
                )
            )
            or any(
                expected is None
                or not isinstance(stride, torch.SymInt)
                or _symint_expr(stride) != expected
                for stride, expected in zip(tensor.stride(), strides, strict=True)
            )
        ):
            return None
        return template

    def mark_runtime_tensor_layout(self, tensor: torch.Tensor) -> None:
        storage = tensor.untyped_storage()
        self._runtime_layout_storages.add(storage)
        self._symbolically_exact_layout_storages.discard(storage)

    def _metadata_permutation_preserves_storage(
        self, before: tuple[int | torch.SymInt, ...], tensor: torch.Tensor
    ) -> bool:
        """Prove an unchanged element-address set, including empty dimensions."""
        rank = tensor.ndim
        if len(before) != 2 * rank + 1 or not self.known_equal(
            before[-1], tensor.storage_offset()
        ):
            return False
        remaining = list(zip(before[:rank], before[rank:-1], strict=True))
        for size, stride in zip(tensor.size(), tensor.stride(), strict=True):
            for i, (old_size, old_stride) in enumerate(remaining):
                if self.known_equal(size, old_size) and self.known_equal(
                    stride, old_stride
                ):
                    remaining.pop(i)
                    break
            else:
                return False
        return True

    def _refresh_mutated_tensor_metadata(
        self,
        tensor: torch.Tensor,
        changed_dimensions: set[int],
        mutation_site: tuple[object, ...],
    ) -> None:
        """Read post-call metadata from this Tensor, without reusing old origins."""
        shape = tuple(
            self.cached_create_unbacked_symint(
                ("host_mutation_size", tensor, mutation_site, dim), self.size_hint(size)
            )
            if dim in changed_dimensions
            else size
            for dim, size in enumerate(tensor.size())
        )
        strides = tuple(
            self.cached_create_unbacked_symint(
                ("host_mutation_stride", tensor, mutation_site, dim),
                self.size_hint(stride),
            )
            for dim, stride in enumerate(tensor.stride())
        )
        self.mark_runtime_tensor_layout(tensor)
        symbols = self._runtime_layout_stride_symbols.setdefault(
            tensor.untyped_storage(), set()
        )
        for stride in strides:
            symbols.update(_symint_free_symbols(stride))
        with torch.no_grad():
            tensor.as_strided_(shape, strides, tensor.storage_offset())

    @contextlib.contextmanager
    def track_runtime_layout_mutations(
        self, inputs: object, *, opaque: bool
    ) -> typing.Iterator[None]:
        """Retain exact aliases only when the host call preserves their metadata."""
        from .ast_extension import ExtendedAST

        # A second statement can mutate the same Tensor after an earlier
        # allocation captured its size. Reusing that statement's symbols would
        # rewrite the earlier allocation's extent to the final Tensor state.
        # Repeated inference of the same loop site still needs stable symbols.
        mutation_site = tuple(ExtendedAST.current())
        if opaque:
            self.host_calls_opaque_code = True
            # Python can replace .data and restore it without changing the
            # Tensor version. Its captures/record fields can reach owners not
            # present in the arguments, even before any join exists. Factories
            # after this call can still establish independent fresh storage.
            known = (
                self._fresh_allocation_storages
                | self._zero_filled_allocation_storages
                | self._symbolically_exact_layout_storages
                | set(self._joined_tensor_storage_origins)
                | {tensor.untyped_storage() for tensor in self.input_sources}
            )
            for origins in self._joined_tensor_storage_origins.values():
                known.update(origins)
            for owners in self._joined_tensor_storage_owners.values():
                for owner, original in owners:
                    known.update((original, owner.untyped_storage()))
            facts = self._storage_provenance_facts()
            before = {
                storage: tuple(fact for fact in facts if storage in fact)
                for storage in known - self._invalidated_storage_provenance
            }
            self._invalidate_tensor_storage_provenance(known)
            site = current_location()
            for storage, held in before.items():
                self._opaque_call_sites[storage] = (site, held)
            if self._host_selected_tensor:
                # The call can point an owner of a selection at another
                # storage, take a view of the selection and put the storage
                # back: nothing differs at the call's two ends, and the view
                # has, at a launch that selects that owner, a storage that the
                # trace does not know of it.
                self.host_changed_tensor_storage = True
        tensors = [
            value
            for value in pytree.tree_leaves(inputs)
            if isinstance(value, torch.Tensor)
        ]
        storage_before = [(value, value.untyped_storage()) for value in tensors]
        # A call can point a tensor that it is not given at another storage
        # (a callable that it is given holds one, or an earlier call kept
        # one): the storage of every tensor of the host code is watched
        # across it, for the answer below alone, until that answer is given.
        held_before = (
            []
            if self.host_changed_tensor_storage
            else [(value, value.untyped_storage()) for value in self._host_tensors]
        )
        before = [
            (
                value,
                value.untyped_storage(),
                tuple(value.size()),
                (*value.size(), *value.stride(), value.storage_offset()),
            )
            for value in tensors
        ]
        try:
            yield
        finally:
            # Also where the call raises: a call that asks for a number of the
            # trace (``ShapeSpecializingCall``) is run again, and the storages
            # that its first attempt changed are those the second starts from.
            changed = set()
            for value, storage in storage_before:
                current_storage = value.untyped_storage()
                if current_storage is not storage:
                    changed.update((storage, current_storage))
            if changed or any(
                value.untyped_storage() is not storage for value, storage in held_before
            ):
                self.host_changed_tensor_storage = True
            if changed:
                self._invalidate_tensor_storage_provenance(changed)
            # Native value writes do not change storage. Opaque calls were
            # already invalidated, so neither version counters nor
            # inference-mode counters are needed for the remaining storage
            # watches.
            self._invalidate_mutated_tensor_storage_joins()
        for value, storage, original_shape, metadata in before:
            current = (*value.size(), *value.stride(), value.storage_offset())
            if (
                value.untyped_storage() is not storage
                or len(metadata) != len(current)
                or any(
                    not self.known_equal(left, right)
                    for left, right in zip(metadata, current, strict=True)
                )
            ):
                if not self._metadata_permutation_preserves_storage(metadata, value):
                    # Entry span/alignment facts do not describe resized or
                    # restrided views. A pure dimension permutation preserves
                    # the actual address set, even for zero/singleton sizes.
                    self._invalidate_tensor_storage_provenance((storage,))
                # Only the selected Tensor itself shares its owners' metadata;
                # an actual view merely shares storage. Upward propagation then
                # refreshes every selection that may name a changed owner,
                # without resizing that selection's other, untouched owners.
                affected = dict.fromkeys(
                    (value, *self._joined_tensor_metadata_owners.get(value, ()))
                )
                while True:
                    dependent = [
                        joined
                        for joined, owners in self._joined_tensor_metadata_owners.items()
                        if joined not in affected
                        and any(owner in affected for owner in owners)
                    ]
                    if not dependent:
                        break
                    affected.update(dict.fromkeys(dependent))
                changed_dimensions = {
                    dim
                    for dim, (old_size, new_size) in enumerate(
                        zip(original_shape, value.size(), strict=False)
                    )
                    if not self.known_equal(old_size, new_size)
                }
                if len(original_shape) != value.ndim:
                    if (
                        len(affected) > 1
                        or any(
                            isinstance(
                                node, (ast.If, ast.IfExp, ast.For, ast.While, ast.Try)
                            )
                            # The first Boolean operand and first comparison pair
                            # run unconditionally. Later operands may short-circuit.
                            or (
                                isinstance(node, ast.BoolOp)
                                and child is not node.values[0]
                            )
                            or (
                                isinstance(node, ast.Compare)
                                and any(
                                    child is value for value in node.comparators[1:]
                                )
                            )
                            # Only a comprehension's outer iterable runs eagerly
                            # once. Its filters and body may run zero or many times.
                            or (
                                isinstance(
                                    node,
                                    (
                                        ast.ListComp,
                                        ast.SetComp,
                                        ast.DictComp,
                                        ast.GeneratorExp,
                                    ),
                                )
                                and child is not node.generators[0].iter
                            )
                            for node, child in itertools.pairwise(mutation_site)
                        )
                    ):
                        raise exc.TypeInferenceError(
                            "Host tensor metadata mutation cannot change its rank across control flow"
                        )
                    changed_dimensions = set(range(value.ndim))
                for tensor in affected:
                    if tensor.ndim != value.ndim:
                        raise exc.TypeInferenceError(
                            "Mutation through a host tensor join cannot change its rank"
                        )
                    self._refresh_mutated_tensor_metadata(
                        tensor, changed_dimensions, mutation_site
                    )

    def propagate_runtime_tensor_layout(self, inputs: object, result: object) -> None:
        """Carry host-selection layout uncertainty through tensor operations."""
        input_storages = {
            value.untyped_storage()
            for value in pytree.tree_leaves(inputs)
            if isinstance(value, torch.Tensor)
        }
        if runtime_inputs := input_storages & self._runtime_layout_storages:
            # A host branch can select the receiver itself. For instance
            # flattening one branch makes a copy and the other is contiguous.
            bases = runtime_inputs & self.host_subscript_bases.keys()
            bases.update(runtime_inputs & self._joined_tensor_storage_owners.keys())
            for value in pytree.tree_leaves(result):
                if (
                    isinstance(value, torch.Tensor)
                    and value.untyped_storage() not in input_storages
                ):
                    # Views already share their source's marker. The host-call
                    # snapshot separately handles mutations of existing inputs.
                    self.mark_runtime_tensor_layout(value)
                    # reshape/contiguous may copy in the trace but return a
                    # view at launch. A proven fresh allocation stops the
                    # walk in tensor_storage_alternatives.
                    if bases:
                        self.host_subscript_bases.setdefault(
                            value.untyped_storage(), set()
                        ).update(bases)

    def host_layout_field(
        self,
        sample: int | torch.SymInt | None,
        *,
        key: tuple[object, ...] | None = None,
        size: bool = False,
    ) -> torch.SymInt:
        """A fresh host result that can size a tensor independently of the key."""
        if sample is None:
            field = self.create_unbacked_symint()
        else:
            hint = self.size_hint(sample)
            if size:
                hint = max(1, hint)
            field = (
                self.create_unbacked_symint(hint)
                if key is None
                else self.cached_create_unbacked_symint(key, hint)
            )
        self.host_layout_samples[_symint_sympy_symbol(field)] = (
            _to_sympy(sample) if sample is not None else None
        )
        return field

    def host_subscript_tensor(
        self,
        node: ast.expr,
        example: torch.Tensor,
        *,
        base: torch.Tensor,
        selected_owners: list[torch.Tensor] | None = None,
        repeated: bool = False,
    ) -> torch.Tensor:
        """Observe host geometry and keep possible owners for write tracking."""
        # A comprehension can visit the same AST with different keys.
        # Sizes, strides and offsets of separate elements are independent.
        site = object() if repeated else node
        sizes = tuple(
            self.host_layout_field(
                size, key=("host_subscript_size", site, i), size=True
            )
            for i, size in enumerate(example.shape)
        )
        strides = tuple(
            self.host_layout_field(stride, key=("host_subscript_stride", site, i))
            for i, stride in enumerate(example.stride())
        )
        offset = self.host_layout_field(
            example.storage_offset(), key=("host_subscript_offset", site)
        )
        # Size the fake storage for the entire view. Metadata operations
        # such as unsqueeze_ check that even its last element fits.
        extent = (
            offset
            + 1
            + sum(
                (size - 1) * stride for size, stride in zip(sizes, strides, strict=True)
            )
        )
        storage = torch.empty(extent, dtype=example.dtype, device=example.device)
        result = storage.as_strided(sizes, strides, offset)
        self.mark_runtime_tensor_layout(result)
        self._runtime_layout_stride_symbols[result.untyped_storage()] = {
            symbol for stride in strides for symbol in _symint_free_symbols(stride)
        }
        # Neither aliasing nor alignment follows from the example's storage.
        self._invalidated_storage_provenance.add(result.untyped_storage())
        owners = {base.untyped_storage()}
        if selected_owners is None:
            self.host_layout_bases[result.untyped_storage()] = (
                self.host_layout_bases.get(base.untyped_storage(), base)
            )
        else:
            # A selected call can allocate for the sample but return a view
            # at launch. Its sample cannot prove disjointness from an input.
            owners.update(t.untyped_storage() for t in selected_owners)
        self.host_subscript_bases[result.untyped_storage()] = owners
        return result

    def runtime_layout_tensor(self, tensor: torch.Tensor) -> torch.Tensor:
        """Use actual host strides while preserving the fake storage alias."""
        storage = tensor.untyped_storage()
        self.mark_runtime_tensor_layout(tensor)
        known_symbols = self._runtime_layout_stride_symbols.setdefault(storage, set())
        strides: list[int | torch.SymInt] = []
        changed = False
        for dim, stride in enumerate(tensor.stride()):
            symbols = (
                _symint_free_symbols(stride)
                if isinstance(stride, torch.SymInt)
                else set()
            )
            if symbols and symbols <= known_symbols:
                # A view of this storage already expresses its runtime layout.
                # A fresh allocation has its own symbol set and origin.
                strides.append(stride)
                continue
            new_stride = self.cached_create_unbacked_symint(
                ("runtime_tensor_layout", tensor, dim), self.size_hint(stride)
            )
            known_symbols.update(_symint_free_symbols(new_stride))
            strides.append(new_stride)
            changed = True
        if not changed:
            return tensor
        template = self._empty_like_templates.get(storage)
        if template is not None and template[1] is tensor:
            # The allocation itself, not a view taken of it.
            self._empty_like_strides.setdefault(
                storage,
                tuple(
                    _symint_expr(stride) if isinstance(stride, torch.SymInt) else None
                    for stride in strides
                ),
            )
        result = torch.as_strided(
            tensor, tensor.size(), strides, tensor.storage_offset()
        )
        if self._host_tensors.get(tensor):
            self._host_tensors[result] = True
        if tensor in self._joined_tensor_metadata_owners:
            # This is an internal representation change, not a runtime view.
            self._joined_tensor_metadata_owners[result] = (
                self._joined_tensor_metadata_owners[tensor]
            )
        return result

    def register_tensor_factory_layout(
        self,
        factory: object,
        args: typing.Sequence[object],
        kwargs: typing.Mapping[str, object],
        result: object,
    ) -> None:
        """Record allocation and layout provenance for wrapper factory calls.

        Every factory in ``_FRESH_ALLOCATION_FACTORIES`` that neither writes
        ``out=`` nor aliases an argument produces fresh storage, recorded for
        base-alignment proofs; for ``Tensor.new_*`` the receiver is passed as
        the first argument.  Exact layout provenance is narrower:
        ``torch.empty/empty_strided/zeros/ones/full`` and ``Tensor.new_*``
        create fresh layouts determined by their shape/stride arguments,
        not the receiver's strides.
        ``torch.empty_like`` can compact a non-dense input. Exactness requires
        a fixed trusted layout or a proved canonical dense layout; ordinary
        inputs also carry a runtime layout guard. Ambiguous dynamic layouts
        retain runtime stride reads.
        Other factories conservatively remain runtime-strided until their
        layout contracts are added here.
        """
        if factory not in _FRESH_ALLOCATION_FACTORIES:
            return
        if not isinstance(result, torch.Tensor) or result.layout != torch.strided:
            return
        # Provenance is granted only to a true fresh allocation.  ``out=`` is
        # an explicit non-fresh contract, and the storage check also covers
        # positional aliases and tensors nested in ordinary pytree containers.
        if kwargs.get("out") is not None:
            return
        result_storage = result.untyped_storage()
        argument_storages = {
            value.untyped_storage()
            for value in pytree.tree_leaves((args, kwargs))
            if isinstance(value, torch.Tensor)
        }
        if result_storage in argument_storages:
            return
        self._fresh_allocation_storages.add(result_storage)
        self._host_tensors[result] = True
        if factory not in (torch.empty_strided, torch.Tensor.new_empty_strided):
            self._torch_laid_out_allocations[result] = (
                tuple(result.size()),
                tuple(result.stride()),
            )
        if _factory_fills_positive_zero(factory, args, kwargs):
            self._zero_filled_allocation_storages.add(result_storage)
        is_exact = False
        if factory in (
            torch.empty,
            torch.empty_strided,
            torch.zeros,
            torch.ones,
            torch.full,
            torch.Tensor.new_empty,
            torch.Tensor.new_empty_strided,
            torch.Tensor.new_zeros,
            torch.Tensor.new_ones,
            torch.Tensor.new_full,
        ):
            is_exact = True
        elif factory is torch.empty_like:
            like_input = args[0] if args else kwargs.get("input")
            is_exact = isinstance(
                like_input, torch.Tensor
            ) and self._prove_empty_like_layout(like_input, result)
            if not is_exact:
                # Both sizes and strides affect preserve-versus-compact and
                # dimension ordering. Bind-time hints cannot fix that choice,
                # even when empty_strided specifies its input layout exactly.
                self.mark_runtime_tensor_layout(result)
                if isinstance(like_input, torch.Tensor):
                    # In preserve format, as ``_prove_empty_like_layout``
                    # assumes too: host code cannot name a memory format
                    # (``TypeInfo`` has no type for one).
                    self._empty_like_templates[result_storage] = (like_input, result)
        if is_exact:
            # The fresh-storage/alias checks above ensure that this cannot
            # erase uncertainty belonging to an existing marked input/view.
            self._runtime_layout_storages.discard(result_storage)
            self._runtime_layout_stride_symbols.pop(result_storage, None)
            self._symbolically_exact_layout_storages.add(result_storage)

    def register_host_tensor_allocation(
        self, inputs: list[FakeTensor], result: object
    ) -> None:
        """Record a proven native nonaliasing result, without contents/layout facts.

        The caller establishes the native operation and exact argument contract.
        Distinct fake storage alone is insufficient for conditional-copy methods
        such as contiguous/reshape, whose runtime result can alias an input.
        """
        if type(result) is not FakeTensor or result.layout != torch.strided:
            return
        if not inputs or any(
            result.untyped_storage() == value.untyped_storage() for value in inputs
        ):
            return
        self._fresh_allocation_storages.add(result.untyped_storage())
        self._host_tensors[result] = True

    def runtime_value_for_tensor(self, fake_tensor: torch.Tensor) -> object | None:
        """Replay a traced tensor's input source against the current real arguments."""
        source = self.tensor_input_source(fake_tensor)
        if source is None:
            return None
        return _replay_tensor_input_source(source, self.runtime_arg_values_by_name)

    def live_example_input(self, source: Source) -> torch.Tensor | None:
        """The real tensor the input ``source`` replays to in the current call,
        or None: a direct ``to_code`` no longer finds the example input alive
        (the bound kernel holds them weakly), or the call replays a FakeTensor
        (an outer trace's input)."""
        runtime = _replay_tensor_input_source(source, self.runtime_arg_values_by_name)
        if isinstance(runtime, torch.Tensor) and not isinstance(runtime, FakeTensor):
            return runtime
        return None

    def traced_strides_hold(self, tensor: torch.Tensor) -> bool:
        """Whether ``tensor``'s traced strides are its strides in every call
        the code being generated serves, for a layout proof that reads them.

        Always for the bound kernel's own launches.  Inductor renders a
        dynamic-shape graph's kernel (``without_dispatch_guards``) from
        placeholder inputs that give each stride the graph keeps symbolic a
        stride of 1 (``lower_helion_kernel``), and the bind can trace that as
        a literal: a graph that saw ``x[:, :64]`` and then ``x[:, ::2]`` keeps
        the inner stride symbolic, its placeholder reads unit-stride, and the
        code later runs at a stride of 2 (a binding the lowering reuses from
        an earlier call traced that call's strides, which need not hold
        either).  There an input whose graph strides are all static (one not
        in ``symbolic_stride_sources``) holds, as does a view one such input
        owns, and a tensor laid out from any other input (an allocation shaped
        like it, say) holds only when no input of the graph has a symbolic
        stride.
        """
        symbolic = self.symbolic_stride_sources
        if self.dispatch_guards_enforced or not symbolic:
            return True
        owner = self.tensor_alignment_owner(tensor)
        return owner is not None and owner[0] not in symbolic

    @staticmethod
    @contextlib.contextmanager
    def inductor_lowering_context() -> typing.Iterator[None]:
        token = _IN_INDUCTOR_LOWERING.set(True)
        try:
            yield
        finally:
            _IN_INDUCTOR_LOWERING.reset(token)

    def exact_input_metadata_holds(self) -> bool:
        """Whether the binding's exact input sizes and strides hold in every
        call the code being generated serves, so that their trace hints are
        proofs: the binding keys them (the ``input_tensor_metadata`` fact), its
        dispatch guards are enforced, and no input was bound from an outer
        trace's FakeTensor (the conditions ``keyed_hint`` checks)."""
        return (
            "input_tensor_metadata" in self.compiler_fact_specialization_facts
            and self.dispatch_guards_enforced
            and not self._binds_outer_trace_inputs
        )

    def keyed_hint(self, value: int | torch.SymInt | sympy.Expr) -> int | None:
        """The value ``value``, a traced size or stride (or an expression in
        them), has in every call this binding serves, for a value its cache
        key fixes (the caller checks the fact that does), or None.

        The trace hint is that value only while the key's dispatch guards are
        enforced (``dispatch_guards_enforced``), when no input was bound from
        an outer trace's FakeTensor (whose hints that trace chose; recorded
        at binding, so this does not depend on the FakeTensor staying alive)
        and when ``value`` has no unbacked symbol (whose hint is made up).  A
        live example input is not consulted: dispatch never routes one whose
        metadata changed in place after binding to this binding, so the
        binding decides whether or not the caller still holds it.
        """
        if not self.dispatch_guards_enforced or self._binds_outer_trace_inputs:
            return None
        if isinstance(value, int):
            return value
        expr = value._sympy_() if isinstance(value, torch.SymInt) else value
        if isinstance(expr, sympy.Integer):
            return int(expr)
        if _has_unbacked(expr):
            return None
        try:
            return int(shape_env_size_hint(self.shape_env, expr))
        except (RuntimeError, TypeError, ValueError):
            return None

    def register_runtime_input_specialization(
        self,
        key: str,
        specialization: RuntimeInputSpecialization,
    ) -> None:
        """Register an internal projection from runtime inputs to a cache-key fact."""
        previous = self.runtime_input_specializations.setdefault(key, specialization)
        if not previous.same_binding_semantics(specialization):
            raise RuntimeError(f"conflicting runtime input specializations for {key!r}")
        if (
            specialization.retains_input_identity
            and not previous.retains_input_identity
        ):
            self.runtime_input_specializations[key] = dataclasses.replace(
                previous, retains_input_identity=True
            )

        if (
            specialization.export_metadata_properties
            and key not in self.bound_metadata_specialization_results
            and self.runtime_arg_values_by_name
            and all(
                _is_supported_tensor_input_source(source)
                for source in specialization.sources
            )
        ):
            values = tuple(
                _replay_tensor_input_source(source, self.runtime_arg_values_by_name)
                for source in specialization.sources
            )
            if all(isinstance(value, torch.Tensor) for value in values):
                observed = specialization.classifier(values)
                self.bound_metadata_specialization_results[key] = observed

    def snapshot_runtime_input_specialization_results(
        self,
        root_values: typing.Mapping[str, object],
    ) -> None:
        """Capture storage facts used by runtime-dependent code generation.

        Content-dependent classifiers are intentionally excluded. The codegen
        consumers need only facts described by ``reusable_tensor_properties``;
        filtering avoids an extra device read for worklist classifiers.
        """
        self.bound_runtime_input_specialization_results = {
            key: specialization.classifier(
                tuple(
                    _replay_tensor_input_source(source, root_values)
                    for source in specialization.sources
                )
            )
            for key, specialization in self.runtime_input_specializations.items()
            if specialization.reusable_tensor_properties
            and all(
                _is_supported_tensor_input_source(source)
                or _is_captured_tensor_input_source(source)
                for source in specialization.sources
            )
        }

    def runtime_input_specialization_matches_bound(
        self,
        key: str,
        result: typing.Hashable,
    ) -> bool:
        """Whether a live classifier result matches this bound's cache identity."""
        return (
            key in self.bound_runtime_input_specialization_results
            and self.bound_runtime_input_specialization_results[key] == result
        )

    def tensor_descriptor_layout_signature(
        self, fake_tensor: torch.Tensor
    ) -> TensorDescriptorLayoutSignature | None:
        has_symbolic_stride = False
        for stride in fake_tensor.stride():
            if isinstance(stride, int):
                continue
            expr = _to_sympy(stride)
            expr = self.specialize_expr(self.shape_env.replace(expr))
            if expr.free_symbols:
                has_symbolic_stride = True
                break
        if has_symbolic_stride and not self.has_tensor_descriptor_layout_guard(
            fake_tensor
        ):
            return None
        return tensor_descriptor_layout_signature_from_strides(
            fake_tensor.stride(),
            fake_tensor.element_size(),
            self.size_hint,
        )

    def add_kernel_tensor_size(
        self,
        sizes: Sequence[int | torch.SymInt],
        dtype: torch.dtype | None = None,
    ) -> None:
        for size in sizes:
            if isinstance(size, torch.SymInt):
                block_idx = self.resolve_block_id(size)
                if block_idx is None:
                    value = self.specialize_expr(self.shape_env.replace(size._sympy_()))
                    if value.free_symbols and not self._is_static_kernel_shape_expr(
                        value
                    ):
                        raise exc.ShapeSpecializingAllocation
        self.kernel_tensor_sizes[(*map(_to_sympy, sizes),)] += 1
        if dtype is not None and dtype.is_floating_point:
            bits = {
                torch.float64: 64,
                torch.float32: 32,
                torch.bfloat16: 16,
                torch.float16: 16,
            }.get(dtype, 32)
            self.kernel_min_element_bits = min(self.kernel_min_element_bits, bits)

    def _is_static_kernel_shape_expr(self, expr: sympy.Expr) -> bool:
        from .host_function import HostFunction

        for symbol in expr.free_symbols:
            if not isinstance(symbol, sympy.Symbol):
                return False
            if (
                symbol in self.specialized_vars
                or symbol in self.config_value_expressions
            ):
                continue
            origin_info = HostFunction.current().expr_to_origin.get(symbol)
            if origin_info is None:
                return False
            origin = origin_info.origin
            if isinstance(origin, BlockSizeOrigin):
                continue
            if origin.is_host() and not isinstance(origin, TensorSizeOrigin):
                continue
            return False
        return True

    def finalize_config_spec(self) -> None:
        from .tile_strategy import FlattenedTileStrategy

        for shape in self.kernel_tensor_sizes:
            FlattenedTileStrategy.update_allow_flattened(shape)
        self._pin_range_num_stages_for_aliasing()
        self.config_spec._remove_duplicates()
        self.backend.adjust_block_size_constraints(
            list(self.config_spec.block_sizes),
            len(self.config_spec.block_sizes),
            block_sizes=self.block_sizes,  # pyrefly: ignore[bad-argument-type]
            kernel_tensor_sizes=self.kernel_tensor_sizes,  # pyrefly: ignore[bad-argument-type]
            min_element_bits=self.kernel_min_element_bits,
        )
        self._extract_tensor_numel_constraints()

    def _extract_tensor_numel_constraints(self) -> None:
        """Compile per-tensor numel constraints from kernel_tensor_sizes."""
        from ..autotuner.config_spec import TensorNumelConstraint

        max_numel = self.backend.max_tensor_numel
        if max_numel is None:
            # Backend (e.g. Pallas) has no compile-time per-tile element cap;
            # VMEM byte budget is enforced separately at runtime.
            return None

        uses_triton_codegen = self.codegen_name == "triton"
        cs_block_sizes = self.config_spec.block_sizes
        config_block_ids = set(cs_block_sizes.valid_block_ids())
        block_sym_to_id: dict[sympy.Symbol, int] = {}
        block_sym_to_info: dict[sympy.Symbol, BlockSizeInfo] = {}
        if uses_triton_codegen:
            for info in self.block_sizes:
                symbol = info.symbol()
                # Reused reduction dimensions deliberately share the original
                # tile symbol. Preserve the first origin rather than allowing a
                # later fixed/reduction alias to erase its tunable provenance.
                block_sym_to_info.setdefault(symbol, info)
                if info.block_id in config_block_ids:
                    block_sym_to_id.setdefault(symbol, info.block_id)
        else:
            for bs in self.block_sizes:
                block_sym_to_id[bs.symbol()] = bs.block_id

        seen_exprs: set[str] = set()
        seen_persistent: set[tuple[int, str]] = set()
        for shape in self.kernel_tensor_sizes:
            if not shape:
                continue
            numel_expr = sympy.Mul(*shape) if len(shape) > 1 else shape[0]
            if uses_triton_codegen:
                self._record_persistent_reduction_numel_constraint(
                    numel_expr,
                    block_sym_to_id,
                    block_sym_to_info,
                    max_numel,
                    seen_persistent,
                )
                substitutions: dict[sympy.Basic, sympy.Basic] = {}
                for symbol in numel_expr.free_symbols:
                    if (
                        not isinstance(symbol, sympy.Symbol)
                        or symbol in block_sym_to_id
                        or (info := block_sym_to_info.get(symbol)) is None
                    ):
                        continue
                    extent = self._search_invariant_extent_for_numel_constraint(info)
                    if extent is not None:
                        substitutions[symbol] = sympy.Integer(extent)
                if substitutions:
                    numel_expr = numel_expr.xreplace(substitutions)

            all_free = numel_expr.free_symbols
            involved_syms = all_free & block_sym_to_id.keys()
            if not involved_syms:
                continue
            # Skip expressions with non-block-size free symbols (e.g.,
            # runtime tensor dimensions) — they can't be evaluated at
            # config generation time. A rollable reduction remains symbolic
            # here and is skipped by the same rule.
            if all_free - block_sym_to_id.keys():
                log.debug(
                    "skipping numel constraint for shape %s: expression has "
                    "non-block-size free symbols %s",
                    shape,
                    all_free - block_sym_to_id.keys(),
                )
                continue
            try:
                sym_to_cs_idx = {
                    # pyrefly: ignore[bad-index]
                    s: cs_block_sizes.block_id_to_index(block_sym_to_id[s])
                    for s in involved_syms
                }
            except KeyError:
                log.debug(
                    "skipping numel constraint for shape %s: block_id removed "
                    "during dedup",
                    shape,
                )
                continue
            ordered = sorted(involved_syms, key=lambda s: sym_to_cs_idx[s])
            indices = tuple(sym_to_cs_idx[s] for s in ordered)
            # pyrefly: ignore[unsupported-operation]
            constraint_expr = numel_expr <= max_numel
            # srepr is more canonical than str() for dedup; a false
            # negative only causes a harmless duplicate, not a missed one.
            dedup_key = sympy.srepr(constraint_expr)
            if dedup_key in seen_exprs:
                continue
            seen_exprs.add(dedup_key)
            expr_str = str(constraint_expr)
            # pyrefly: ignore[bad-argument-type]
            check_fn = _make_numel_check(ordered, constraint_expr)
            self.config_spec.tensor_numel_constraints.append(
                TensorNumelConstraint(
                    check_fn=check_fn,
                    block_indices=indices,
                    expr_str=expr_str,
                )
            )

    def _record_persistent_reduction_numel_constraint(
        self,
        numel_expr: sympy.Expr,
        block_sym_to_id: dict[sympy.Symbol, int],
        block_sym_to_info: dict[sympy.Symbol, BlockSizeInfo],
        max_numel: int,
        seen: set[tuple[int, str]],
    ) -> None:
        """Record, under each reduction dim it spans, the numel constraint the
        tile ``numel_expr`` meets when those reductions are persistent and
        span their whole padded extents
        (``ConfigSpec.persistent_reduction_numel_constraints``), also where
        no block size of the config is left in it (fixed tiles)."""
        from ..autotuner.config_spec import TensorNumelConstraint

        substitutions: dict[sympy.Basic, sympy.Basic] = {}
        reductions: list[int] = []
        for symbol in numel_expr.free_symbols:
            if symbol in block_sym_to_id:
                continue
            # pyrefly: ignore[bad-argument-type]
            info = block_sym_to_info.get(symbol)
            if info is None:
                # A runtime size: no tile of a fixed numel.
                return
            if isinstance(info.block_size_source, ReductionLoopBlockSizeSource):
                extent = self._static_rdim_extent(info.size)
                reductions.append(info.block_id)
            else:
                extent = self._search_invariant_extent_for_numel_constraint(info)
            if extent is None:
                return
            substitutions[symbol] = sympy.Integer(extent)
        if not reductions:
            return
        persistent = numel_expr.xreplace(substitutions)
        cs_block_sizes = self.config_spec.block_sizes
        try:
            involved = sorted(
                persistent.free_symbols,
                key=lambda s: cs_block_sizes.block_id_to_index(
                    block_sym_to_id[s]  # pyrefly: ignore[bad-index]
                ),
            )
            indices = tuple(
                cs_block_sizes.block_id_to_index(
                    block_sym_to_id[s]  # pyrefly: ignore[bad-index]
                )
                for s in involved
            )
        except KeyError:
            # A block removed during dedup.
            return
        expr_str = f"{persistent} <= {max_numel}"
        # pyrefly: ignore[unsupported-operation]
        constraint_expr = persistent <= max_numel
        for block_id in reductions:
            if (block_id, expr_str) in seen:
                continue
            seen.add((block_id, expr_str))
            self.config_spec.persistent_reduction_numel_constraints.setdefault(
                block_id, []
            ).append(
                TensorNumelConstraint(
                    # pyrefly: ignore[bad-argument-type]
                    check_fn=_make_numel_check(involved, constraint_expr),
                    block_indices=indices,
                    expr_str=expr_str,
                )
            )

    def _static_rdim_extent(self, size: object) -> int | None:
        """The backend-rounded extent of a reduction dim of static ``size``
        (``Backend.static_rdim_size``), which its persistent tiles span, or
        None for a size known only at run time."""
        if not isinstance(size, (int, torch.SymInt)):
            return None
        expr = self.specialize_expr(self.shape_env.replace(_to_sympy(size)))
        if expr.free_symbols or not expr.is_Integer:
            return None
        return self.backend.static_rdim_size(int(expr))

    def _search_invariant_extent_for_numel_constraint(
        self, block_size: BlockSizeInfo
    ) -> int | None:
        """Return an extent fixed across the generated Triton search choices."""
        source = block_size.block_size_source
        if isinstance(source, FixedBlockSizeSource):
            value = source.value
        elif isinstance(source, ReductionLoopBlockSizeSource):
            reduction_loops = self.config_spec.reduction_loops
            if block_size.block_id in reduction_loops.valid_block_ids():
                loop_spec = reduction_loops.block_id_lookup(block_size.block_id)
                if loop_spec._flat_fragment(self.config_spec).low < loop_spec.size_hint:
                    return None
            value = block_size.size
        else:
            return None
        if not isinstance(value, (int, torch.SymInt)):
            return None
        expr = self.specialize_expr(self.shape_env.replace(_to_sympy(value)))
        if expr.free_symbols or not expr.is_Integer:
            return None
        extent = int(expr)
        if isinstance(source, ReductionLoopBlockSizeSource):
            # Every fragment-generated choice is persistent, so codegen uses
            # the full backend-rounded reduction dimension.
            extent = self.backend.static_rdim_size(extent)
        return extent

    def _pin_range_num_stages_for_aliasing(self) -> None:
        """
        Pin range_num_stages to 0 on loops that read and write the same argument.

        Workaround for https://github.com/triton-lang/triton/issues/8259: such a
        loop gets no per-loop ``num_stages``.  The slot stays in the config
        space (``RangeNumStagesSpec.pinned``), so a saved config keeps its
        shape whatever the alias analysis finds.  A device loop is unsafe when
        a host tensor it reads and a host tensor it writes may share storage
        that comes from a kernel argument, by
        ``collect_host_tensor_roots`` with each argument its own root: any
        view, conversion or unknown op on an argument is assumed to alias it,
        bindings in nested host blocks count, and a tensor of unknown
        provenance may alias anything.
        """

        if not self.config_spec.range_num_stages:
            return

        from .ast_extension import ExtendedAST
        from .ast_read_writes import ReadWrites
        from .host_function import HostFunction
        from .loop_dependency_checker import HOST_UNKNOWN_ROOT
        from .loop_dependency_checker import collect_host_tensor_roots
        from .loop_dependency_checker import is_host_argument_root
        from .type_info import IterType
        from .type_info import SequenceType
        from .type_info import TensorType
        from .type_info import TileIndexType

        host_fn = HostFunction.current()
        module = ast.Module(body=host_fn.body, type_ignores=[])
        roots = collect_host_tensor_roots(
            host_fn.body,
            set(host_fn.params.arguments.keys()),
            distinct_arguments=True,
        )
        device_loops = [
            node
            for node in ast.walk(module)
            if isinstance(node, ast.For)
            and isinstance(node, ExtendedAST)
            and isinstance(node.iter, ExtendedAST)
            and isinstance(node.iter._type_info, IterType)
        ]
        # Names bound inside a device loop are tiles, not host tensors.
        device_names = {
            name.id
            for loop in device_loops
            for name in ast.walk(loop)
            if isinstance(name, ast.Name) and isinstance(name.ctx, ast.Store)
        }
        tensor_names = {
            name.id
            for name in ast.walk(module)
            if isinstance(name, ast.Name)
            and isinstance(name, ExtendedAST)
            and isinstance(name._type_info, TensorType)
        } - device_names
        unknown = frozenset({HOST_UNKNOWN_ROOT})

        def argument_storage(names: set[str]) -> frozenset[str]:
            result: frozenset[str] = frozenset()
            for name in names & tensor_names:
                result |= roots.get(name, unknown)
            return result

        unsafe_block_ids: set[int] = set()
        for node in device_loops:
            rw = ReadWrites.from_list(node.body)
            # Name traversal sees the target passed to an in-place store and
            # host-side tensor metadata as reads, but neither reads storage.
            reads = argument_storage(
                {
                    name
                    for name, count in rw.reads.items()
                    if count
                    > rw.inplace_writes.get(name, 0)
                    + rw.tensor_metadata_reads.get(name, 0)
                }
                | set(rw.atomic_reads)
            )
            writes = argument_storage(set(rw.writes))
            if not (
                (reads and HOST_UNKNOWN_ROOT in writes)
                or (writes and HOST_UNKNOWN_ROOT in reads)
                or any(is_host_argument_root(root) for root in reads & writes)
            ):
                continue
            iter_node = node.iter
            assert isinstance(iter_node, ExtendedAST)
            iter_type = iter_node._type_info
            assert isinstance(iter_type, IterType)
            inner = iter_type.inner
            if isinstance(inner, SequenceType):
                unsafe_block_ids.update(
                    item.block_id
                    for item in inner.unpack()
                    if isinstance(item, TileIndexType)
                )
            elif isinstance(inner, TileIndexType):
                unsafe_block_ids.add(inner.block_id)
        for spec in self.config_spec.range_num_stages:
            if unsafe_block_ids.intersection(spec.block_ids):
                spec.pinned = True

    def allocate_block_size(
        self,
        size: int | torch.SymInt | AutoSize | None,
        *,
        reduction: bool = False,
        source: BlockSizeSource,
        hint: int = 64,
        reuse_var: torch.SymInt | None = None,
    ) -> int:
        idx = len(self.block_sizes)
        # Use the provided var or create a new one
        var = (
            reuse_var
            if reuse_var is not None
            else self.create_block_var(
                f"block_size_{idx}" if not reduction else f"rdim_{idx}",
                hint=hint,
            )
        )
        self.block_sizes.append(
            info := BlockSizeInfo(
                block_id=idx,
                size=size,
                var=var,
                reduction=reduction,
                block_size_source=source,
            )
        )
        # A tile or reduction has positive width even on an empty input.
        # ShapeEnv needs to know this to cancel rows in rows * cols == rows * 64.
        # A grid step can be negative. A unit tile only gets a lower bound
        # so its axis survives tracing. Other literal widths are exact below.
        if reuse_var is None and (
            not isinstance(source, FixedBlockSizeSource)
            or (
                not source.grid_step
                and (isinstance(source.value, torch.SymInt) or source.value == 1)
            )
        ):
            # Initialize a fresh symbol as create_unbacked_symint does.
            # Updating through constrain_range would also invalidate the
            # cached resolutions of unrelated symbolic block sizes.
            self.shape_env.var_to_range[info.symbol()] = ValueRanges(1, int_oo)
        if isinstance(source, FixedBlockSizeSource):
            if self.reserving_config and not source.grid_step:
                # The first live iteration supplies the fixed width. Do
                # not constrain its symbol to a speculative value.
                self.reserved_fixed_blocks.add(idx)
            else:
                self.constrain_fixed_block(info, source)

        from .host_function import HostFunction
        from .host_function import SymbolOrigin

        # Only register in expr_to_origin if we created a new var
        # (otherwise the var is already registered under its original block)
        if reuse_var is None:
            HostFunction.current().expr_to_origin[info.symbol()] = SymbolOrigin(
                origin=BlockSizeOrigin(idx),
            )
        return idx

    def constrain_fixed_block(
        self, info: BlockSizeInfo, source: FixedBlockSizeSource
    ) -> None:
        if isinstance(source.value, torch.SymInt):
            source_expr = _symint_expr(source.value)
            if isinstance(source_expr, sympy.Symbol):
                _constrain_unify(self.shape_env, source.value, info.var)
                # The solver can see either side of this alias.
                if not source.grid_step:
                    resolved = source.value._sympy_()
                    if isinstance(resolved, sympy.Symbol):
                        self.shape_env.var_to_range[resolved] &= ValueRanges(1, int_oo)
                # Match the block var's hint to the size it is now unified
                # with, so both agree once the shared range is narrowed.
                shape_env_var_hints(self.shape_env)[info.symbol()] = sympy.Integer(
                    self.size_hint(source.value)
                )
        elif source.value != 1:
            # A fixed integer extent is exact, but keep its block symbol
            # distinct so backend codegen can still track the tile axis.
            # A singleton range gives fake-tensor propagation the same
            # equality fact without replacing the symbol with the integer.
            # An extent of 1 needs no such fact (a literal 1 broadcasts
            # against the symbol anyway), and narrowing the symbol to
            # [1, 1] makes every size-1 check take the tile dim for a
            # broadcast dim and drop its block id from derived shapes
            # (``routing[tile.index + 1]`` traces as shape [1]).
            shape_env_var_hints(self.shape_env)[info.symbol()] = sympy.Integer(
                source.value
            )
            self.shape_env.constrain_symbol_range(
                info.symbol(), source.value, source.value
            )

    def allocate_reduction_dimension(
        self, size: torch.SymInt | int, *, guard: bool = True
    ) -> BlockSizeInfo:
        # Check if this size is already a registered block size
        existing_block: BlockSizeInfo | None = None
        if isinstance(size, torch.SymInt):
            from .host_function import HostFunction

            expr = size._sympy_()
            origin_info = HostFunction.current().expr_to_origin.get(expr)
            if origin_info and isinstance(origin_info.origin, BlockSizeOrigin):
                block_idx = origin_info.origin.block_id
                existing_block = self.block_sizes[block_idx]

        def _has_unbacked(x: int | torch.SymInt) -> bool:
            return isinstance(x, torch.SymInt) and bool(
                free_unbacked_symbols(x._sympy_())
            )

        # Check for existing reduction dimensions with the same size. When an
        # unbacked symbol is involved, the comparison must not guard:
        # ``rdim.size == size`` on a mixed unbacked-SymInt/int pair forces a
        # ShapeEnv guard that SPECIALIZES the unbacked block symbol to the
        # rdim's concrete size (e.g. a tile_m block symbol silently becomes
        # head_dim==64 when comparing against an existing rdim), corrupting
        # every downstream shape of that tile. known_equal answers via
        # _maybe_evaluate_static (no new guards) and returns False when the
        # equality is undecidable. Backed sizes keep the guarding ``==`` so
        # distinct input symbols that are equal by hint (e.g. x.size(1) vs
        # weight.size(0)) still unify into a single rdim, and so does a dynamic
        # full slice with the dim of a specialized one (``weight[:]`` beside
        # ``y[tile, :]`` of ``n = hl.specialize(y.size(1))``: the elementwise
        # op between them needs the one dim).  A literal factory dim
        # (``guard=False``, see ``BlockSizeInfo.literal_size``) matches and is
        # matched only by sizes known equal: a padded ``hl.full([tile, 48])``
        # must not specialize a dynamic full slice that is 48 at bind time.
        for rdim in self.block_sizes:
            if not rdim.reduction or not isinstance(rdim.size, (int, torch.SymInt)):
                continue
            if (
                not guard
                or rdim.literal_size
                or _has_unbacked(rdim.size)
                or _has_unbacked(size)
            ):
                if self.known_equal(rdim.size, size):
                    if guard:
                        # A non-literal size joined it: it unifies as usual now.
                        rdim.literal_size = False
                    return rdim
            elif rdim.size == size:
                return rdim

        # Allocate a new reduction dimension
        # If size is already a block var, reuse it to maintain symbol identity
        reuse_var = existing_block.var if existing_block is not None else None
        rdim_idx = self.allocate_block_size(
            size,
            reduction=True,
            source=ReductionLoopBlockSizeSource(),
            # When size==0, next_power_of_2(size_hint(0)) == 1, and a hint of 1
            # causes Inductor to see reduction_numel==1 and skip the reduction
            # instead of generating a masked reduction that yields the identity value.
            # Use hint=2 in that case so the reduction is preserved (and a dynamic
            # empty extent does not guard its block to 1).  Test the hint: a
            # symbolic ``size == 0`` is statically False.
            hint=2
            if self.size_hint(size) == 0
            else next_power_of_2(self.size_hint(size)),
            reuse_var=reuse_var,
        )
        info = self.block_sizes[rdim_idx]
        info.literal_size = not guard
        return info

    def padded_extent_dim(self, size: int) -> int | torch.SymInt:
        """The dim of a static extent ``size`` whose lanes are padded to a
        power of two (a tensor factory's, an ``hl.arange``'s).

        A power of two is its own dim.  Any other extent is named by the
        reduction dim of its size, allocated without a guard
        (``BlockSizeInfo.literal_size``): a full slice of that size shares
        it, so a reduction over it masks the padding lanes, while a dynamic
        full slice that merely has the size at bind time keeps its own dim.
        """
        if size <= 0 or size == next_power_of_2(size):
            return size
        return self.allocate_reduction_dimension(size, guard=False).var

    def create_block_var(self, debug_name: str, hint: int = 64) -> torch.SymInt:
        source = _current_symbol_source()
        with self.shape_env.ignore_fresh_unbacked_symbols():
            sym = self.shape_env.create_unbacked_symint(source=source)
            shape_env_var_hints(self.shape_env)[_symint_sympy_symbol(sym)] = (
                sympy.Integer(hint)
            )
        assert isinstance(sym._sympy_(), sympy.Symbol)
        self.debug_shape_renames[sym._sympy_()] = sympy.Symbol(debug_name, integer=True)
        return sym

    def create_unbacked_symint(self, hint: int = 8192) -> torch.SymInt:
        source = _current_symbol_source()
        with self.shape_env.ignore_fresh_unbacked_symbols():
            sym = self.shape_env.create_unbacked_symint(source=source)
            # TODO(jansel): this is a hack to get us past some == 1 checks
            #               we should probably have a better way to handle this
            # type: ignore [unsupported-operation]
            shape_env_var_hints(self.shape_env)[sym._sympy_()] = sympy.sympify(hint)
            return sym

    def cached_create_unbacked_symint(
        self, key: Sequence[object], hint: int = 8192
    ) -> torch.SymInt:
        """Create an unbacked symint with caching based on a key.

        This ensures that the same key always returns the same unbacked
        symint, which is crucial to allow simplification of expressions
        for things like tile_begin.

        Args:
            key: The cache key (should be sequence of hashables and unique for the desired symint)
            hint: Hint value for the symint

        Returns:
            A consistent unbacked symint for the given key
        """

        key = tuple([x._sympy_() if hasattr(x, "_sympy_") else x for x in key])
        result = self._symint_cache.get(key)
        if result is None:
            result = self.create_unbacked_symint(hint)
            self._symint_cache[key] = result
        return result

    def _can_key_input_property(self, source: Source) -> bool:
        if (
            self.settings.static_shapes
            or not isinstance(source, TensorPropertySource)
            or not _is_supported_tensor_input_source(source.base, allow_closures=True)
        ):
            return False
        if self._binds_outer_trace_inputs:
            # A foreign symbol keys by expression. Only literal layout
            # properties can be used unconditionally in the outer trace.
            original = _replay_tensor_input_source(
                source.base, self.runtime_arg_values_by_name
            )
            if isinstance(original, FakeTensor) and not (
                source.prop is TensorProperty.STRIDE
                and source.idx is not None
                and isinstance(original.stride(source.idx), int)
            ):
                return False
        # An explicit stride read after a metadata mutation need not be
        # the entry stride anymore. Nor is a view's base an input.
        return any(
            origin == source.base
            and (
                source.prop is not TensorProperty.STRIDE
                or not self.tensor_has_runtime_layout(tensor)
            )
            for tensor, origin in self.input_sources.items()
        )

    @property
    def has_closure_aliases(self) -> bool:
        return bool(self._closure_aliases)

    def data_source(self, tensor: torch.Tensor) -> Source:
        # Global reads outside a lifted function use the original FX slot.
        # A helper can select its own cell even when it was lifted first.
        if tensor in self._global_tensor_sources:
            return self._global_tensor_sources[tensor][0]
        return self.input_sources[tensor]

    def is_shared_capture(self, tensor: torch.Tensor) -> bool:
        return tensor in self._unguarded_input_aliases

    def _guard_global_layout(self, tensor: torch.Tensor) -> None:
        # A global and a cell can share symbols without sharing a data
        # operand. Guard the global's layout independently of cell identity.
        from ..runtime.kernel import _shared_global_layout

        source, module = self._global_tensor_sources[tensor]

        def layout(values: typing.Sequence[object]) -> typing.Hashable:
            return _shared_global_layout(
                _replay_tensor_input_source(source, {}, module)
            )

        if layout(()) is None:
            self.requires_fresh_binding = True
            return
        self.register_runtime_input_specialization(
            f"global_layout:{source!r}",
            RuntimeInputSpecialization(
                sources=(),
                classifier_identity=("global_layout", source),
                classifier=layout,
                binding_anchors=(module,),
            ),
        )

    def guard_shared_cell(self, tensor: torch.Tensor, capture: Source) -> None:
        """Check identity when a device access could use either input path."""
        source = self.data_source(tensor)
        if source == capture:
            return

        # Either path can descend through a closure. Specialization extractors
        # take ordinary arguments, so replay both paths from their roots.
        def root(path: Source) -> LocalSource:
            while isinstance(path, (AttrSource, GetItemSource)):
                path = path.base
            assert isinstance(path, LocalSource)
            return path

        if not _is_supported_tensor_input_source(capture, allow_closures=True):
            # Two different global paths have no argument to guard.
            self.requires_fresh_binding = True
            return
        right = root(capture)
        left = None if tensor in self._global_tensor_sources else root(source)
        # The wrapper reads the module attribute at launch. Replay that
        # path too, even if the cell still holds the original tensor.
        module = None
        if left is None:
            module = self._global_tensor_sources[tensor][1]
            example = self.live_example_input(capture)
            if (
                example is None
                or _replay_tensor_input_source(source, {}, module) is not example
            ):
                self.requires_fresh_binding = True
                return

        def same(values: typing.Sequence[object]) -> bool:
            inputs = {right.local_name: values[-1]}
            if left is not None:
                inputs[left.local_name] = values[0]
            other = _replay_tensor_input_source(source, inputs, module)
            return other is _replay_tensor_input_source(capture, inputs)

        self.register_runtime_input_specialization(
            f"shared_cell:{source!r}:{capture!r}",
            RuntimeInputSpecialization(
                sources=(right,) if left is None else (left, right),
                classifier_identity=("shared_cell", source, capture),
                classifier=same,
                binding_anchors=(module,) if left is None else (),
            ),
        )
        # Once every other path is guarded to be the very same object,
        # the input supplies the address on both traces. In particular,
        # alignment guards can keep the same input list across bindings.
        first = self.input_sources[tensor]
        if first != source and first != capture:
            return
        others = self._unguarded_input_aliases[tensor]
        others.discard(capture if first == source else source)
        if not others:
            self._ambiguous_tensor_input_source_ids.discard(id(tensor))
            self._tensor_input_source_cache.pop(id(tensor), None)

    def key_helper_layout_condition(self, expr: sympy.Basic) -> None:
        """Replay a decision on a captured layout read by this helper."""
        bindings = []
        captured = False
        for symbol in sorted(expr.free_symbols, key=str):
            if not (
                isinstance(symbol, sympy.Symbol)
                and (sources := self.shape_env.var_to_sources.get(symbol))
                and isinstance(prop := sources[0], TensorPropertySource)
                and self._can_key_input_property(prop)
            ):
                return
            captured |= (
                prop.base in self._closure_aliases
                or not _is_supported_tensor_input_source(prop.base)
            )
            bindings.append((symbol, prop))
        if not captured:
            return
        # Replay a comparison of properties directly. An arbitrary
        # expression may be undefined off its branch (n // m after
        # m != 0). In that case key its inputs without evaluating it.
        if (
            isinstance(expr, Relational)
            and isinstance(expr.lhs, (sympy.Symbol, sympy.Integer))
            and isinstance(expr.rhs, (sympy.Symbol, sympy.Integer))
        ):
            if isinstance(expr, (sympy.Eq, sympy.Ne)):
                condition = (expr.lhs, expr.rhs)
            else:
                condition = (sympy.Piecewise((1, expr), (0, True)), sympy.Integer(1))
            self.helper_layout_conditions[condition] = tuple(bindings)
        else:
            hints = shape_env_var_hints(self.shape_env)
            for symbol, prop in bindings:
                self.helper_layout_conditions[symbol, hints[symbol]] = ((symbol, prop),)

    def _key_zero(self, symbol: sympy.Symbol, *, offsets: bool) -> bool:
        if offsets and (expr := self.layout_read_exprs.get(symbol)) is not None:
            # A helper may have returned the sum of several offsets. Key
            # each operand without treating the whole expression as zero.
            for operand in expr.free_symbols:
                if isinstance(operand, sympy.Symbol):
                    self._key_zero(operand, offsets=True)
            return False
        sources = self.shape_env.var_to_sources.get(symbol)
        if (
            not sources
            or not isinstance(source := sources[0], TensorPropertySource)
            or (not offsets and source.prop is TensorProperty.STORAGE_OFFSET)
        ):
            return False
        if not self._can_key_input_property(source):
            # A global can own the symbol of a later-lifted cell. Its
            # zero-only decisions still need a predicate on the cell.
            aliases = self._closure_aliases.get(source.base)
            if aliases and not _is_supported_tensor_input_source(
                source.base, allow_closures=True
            ):
                zero = shape_env_var_hints(self.shape_env)[symbol] == 0
                for alias in aliases:
                    other = TensorPropertySource(alias, source.prop, source.idx)
                    self.input_zero_checks[other] = zero
            return False
        zero = shape_env_var_hints(self.shape_env)[symbol] == 0
        self.input_zero_checks[source] = zero
        self.keyed_size_equalities.add((symbol, sympy.Integer(0)))
        return zero

    def key_helper_view_strides(self, tensor: torch.Tensor) -> None:
        # A view can reorder the axes. Cover the strides of each
        # possible input owner when the helper inspects such a view.
        storage = tensor.untyped_storage()
        for candidate, base in self.input_sources.items():
            if (
                candidate.layout == torch.strided
                and candidate.untyped_storage() == storage
            ):
                for axis, value in enumerate(candidate.stride()):
                    source = TensorPropertySource(base, TensorProperty.STRIDE, axis)
                    if self._can_key_input_property(source):
                        self.input_zero_checks[source] = self.size_hint(value) == 0
                    elif not _is_supported_tensor_input_source(
                        base, allow_closures=True
                    ):
                        # As for _key_zero, a global can be the first owner
                        # of a later cell's tensor, including a view's base.
                        for alias in self._closure_aliases.get(base, ()):
                            other = TensorPropertySource(
                                alias, TensorProperty.STRIDE, axis
                            )
                            self.input_zero_checks[other] = self.size_hint(value) == 0

    def specialize_helper_stride(self, symbol: sympy.Symbol) -> None:
        """A Python index or decision that needs the concrete stride."""
        source = self.shape_env.var_to_sources[symbol][0]
        assert isinstance(source, TensorPropertySource)
        assert source.prop is TensorProperty.STRIDE
        if not _is_supported_tensor_input_source(source.base, allow_closures=True):
            # A module global has no argument from which to read a key.
            self.requires_fresh_binding = True
            return
        self.specialized_vars.add(symbol)
        self.specialized_strides.add(source)

    def key_scalar_zero(
        self, *values: object, offsets: bool = False
    ) -> dict[sympy.Symbol, sympy.Integer]:
        """Guard the sign assumptions used to simplify scalar expressions.

        A size used only as a loop extent can stay dynamic across zero.
        In scalar arithmetic SymPy can silently use positivity, even before
        a guard could be recorded (Max(n, 1), or (n - 1) % 3). Preserve
        those simplifications for every positive value, including one.
        Offsets have no positivity assumption. A comparison can still
        decide a branch on zero when a profiler suppresses torch's guards.
        """
        if self.settings.static_shapes:
            return {}
        zeros = {}
        for value in values:
            if (
                isinstance(value, (torch.SymInt, torch.SymBool))
                and value.node.shape_env is self.shape_env
            ):
                for symbol in value.node.expr.free_symbols:
                    if isinstance(symbol, sympy.Symbol) and self._key_zero(
                        symbol, offsets=offsets or isinstance(value, torch.SymBool)
                    ):
                        zeros[symbol] = sympy.Integer(0)
        return zeros

    def key_traced_zeros(self) -> None:
        """Replay zero replacements and offset guards from inside torch or helpers.

        At zero torch may replace the symbol. At a nonzero storage offset
        only a guard records the decision, before code generation starts.
        """
        if self.settings.static_shapes:
            return
        for symbol, expr in self.shape_env.replacements.items():
            if expr == 0:
                self._key_zero(symbol, offsets=True)
        for guard in self.shape_env.guards:
            expr = guard.expr
            if (
                isinstance(expr, (sympy.Eq, sympy.Ne, sympy.Gt, sympy.Le))
                and isinstance(expr.lhs, sympy.Symbol)
                and expr.rhs == 0
                and (
                    expr.lhs in self.layout_read_exprs
                    or (sources := self.shape_env.var_to_sources.get(expr.lhs))
                    and isinstance(sources[0], TensorPropertySource)
                    and sources[0].prop is TensorProperty.STORAGE_OFFSET
                )
            ):
                self._key_zero(expr.lhs, offsets=True)
        if self._closure_aliases:
            # A captured tensor and another input can share a fake in
            # this trace but be distinct on a later call. The kernel's
            # alias partition does not include cells.
            # Two reads can cancel completely in arithmetic. Guard the
            # shared values the helper used, even if no symbol survives.
            globals_seen = set()
            for tensor in self._global_tensor_sources:
                first = self.input_sources[tensor]
                if first in self._closure_aliases:
                    globals_seen.add(first)
                    self._guard_global_layout(tensor)
            reads = self.helper_layout_reads
            if globals_seen:
                reads = reads | self.helper_stride_symbols
            for symbol in reads:
                sources = self.shape_env.var_to_sources.get(symbol)
                if sources and isinstance(prop := sources[0], TensorPropertySource):
                    for alias in self._closure_aliases.get(prop.base, ()):
                        other = TensorPropertySource(alias, prop.prop, prop.idx)
                        if prop.base in globals_seen:
                            # The global's layout is guarded separately.
                            # Check the cell against the shared hint.
                            self.aliased_input_properties[other] = shape_env_var_hints(
                                self.shape_env
                            )[symbol]
                        elif prop.prop in (
                            TensorProperty.SIZE,
                            TensorProperty.STORAGE_OFFSET,
                        ):
                            self.aliased_input_properties[other] = prop
            for prop, zero in list(self.input_zero_checks.items()):
                for alias in self._closure_aliases.get(prop.base, ()):
                    other = TensorPropertySource(alias, prop.prop, prop.idx)
                    self.input_zero_checks[other] = zero
                    if prop in self.specialized_strides:
                        self.specialized_strides.add(other)
                    elif (
                        prop.prop is TensorProperty.STRIDE
                        and prop in self._input_symint_cache
                        and prop.base not in globals_seen
                    ):
                        # Both reads used the same runtime argument. Their
                        # values can change together, but cannot diverge.
                        self.aliased_input_properties[other] = prop

        # A helper can read its own cell directly, or get a fake tensor
        # first registered under an explicit parameter. In both cases a
        # change of rank can also change which axis a negative index reads.
        sources = self.rank_checked_sources
        sources.update(prop.base for prop in self.input_zero_checks)
        sources.update(prop.base for prop in self.specialized_strides)
        for alias, original in self.aliased_input_properties.items():
            sources.add(alias.base)
            if isinstance(original, TensorPropertySource):
                sources.add(original.base)
        for bindings in self.helper_layout_conditions.values():
            sources.update(prop.base for _, prop in bindings)
        for first, aliases in self._closure_aliases.items():
            if first in sources:
                sources.update(aliases)

    def input_stride_symbol(
        self, tensor: torch.Tensor, dim: int
    ) -> torch.SymInt | None:
        """Return the independent symbol of an explicit input stride read, if any."""
        if (
            not self._input_symint_cache
            or (source := self.input_sources.get(tensor)) is None
        ):
            return None
        return self._input_symint_cache.get(
            TensorPropertySource(source, TensorProperty.STRIDE, dim)
        )

    def input_symint(self, value: int | torch.SymInt, source: Source) -> torch.SymInt:
        """Represent an input property with an independent symbolic value.

        FakeTensor may express a contiguous stride in terms of a size symbol.  A
        dynamic kernel can be reused with a different layout, so exposing that
        expression to user code would incorrectly couple the runtime stride to
        the runtime size.
        """
        result = self._input_symint_cache.get(source)
        if result is None:
            hint = self.size_hint(value)
            # Lowering can publish its binding in the eager cache, so
            # key its examples like any other real input. A capture sees
            # outer FakeTensors instead. Keep a positive stride there
            # only if the outer layout proves it.
            positive = hint > 0 and (
                self._can_key_input_property(source)
                or self._binds_outer_trace_inputs
                and isinstance(value, torch.SymInt)
                and sympy.Gt(value.node.expr, 0) is sympy.true
            )
            expr = self.shape_env.create_symbol(
                hint,
                source,
                dynamic_dim=DimDynamic.DYNAMIC,
                positive=True if positive else None,
            )
            if not positive:
                self.shape_env._constrain_range(expr, 0, int_oo)
            result = typing.cast(
                "torch.SymInt",
                self.shape_env.create_symintnode(
                    expr,
                    hint=hint,
                    source=source,
                ),
            )
            self._input_symint_cache[source] = result
        return result

    def _normalize_shape_to_block_vars(
        self, shape: list[int | torch.SymInt]
    ) -> list[int | torch.SymInt]:
        """Normalize shape dimensions to use canonical block size variables."""
        return [
            self.block_sizes[self.canonical_block_id(bid)].var
            if (bid := self.resolve_block_id(s)) is not None
            else s
            for s in shape
        ]

    def should_broadcast_tensor_indexers(self, index: typing.Sequence[object]) -> bool:
        return self.tensor_indexer_broadcast_group(index) is not None

    def definition_constants(self, expr: sympy.Expr) -> sympy.Expr:
        """``expr`` with its sourced unbacked symbols no tensor input names at
        their values: module-global ints and closure captures, constants of
        the kernel's definition (the bound kernel does not rebind when one
        changes, and codegen emits their values)."""
        sources = self.shape_env.var_to_sources
        hints = shape_env_var_hints(self.shape_env)
        return expr.xreplace(
            {
                symbol: hints[symbol]
                for symbol in free_unbacked_symbols(expr)
                if sources.get(symbol)
                and symbol in hints
                and not any(
                    _is_supported_tensor_input_source(source)
                    for source in sources[symbol]
                )
            }
        )

    def tensor_indexer_broadcast_group(
        self, index: typing.Sequence[object]
    ) -> tuple[int, list[torch.Tensor]] | None:
        """The first subscript position and the adjacent tensor indices sharing
        output axes. A scalar alone or beside one vector adds no axes."""
        from .type_info import TensorType

        positions: list[int] = []
        tensors: list[torch.Tensor] = []
        for position, k in enumerate(index):
            if isinstance(k, TensorType):
                k = k.fake_value
            if isinstance(k, torch.Tensor):
                positions.append(position)
                tensors.append(k)

        if sum(t.ndim for t in tensors) <= 1:
            return None
        # 1D tensors with block-size dims don't need broadcasting
        if all(
            t.ndim == 1 and self.get_block_id(t.size(0)) is not None for t in tensors
        ):
            return None
        if positions[-1] - positions[0] + 1 != len(positions):
            return None
        return positions[0], tensors

    @contextlib.contextmanager
    def subscript_that_nothing_compares(self) -> typing.Iterator[None]:
        """While type propagation types the target of an assignment of a
        number.  Nothing takes that subscript's shape and nothing is
        compared with it, so the refusal of a repeated first indexer beside
        a 0-d index tensor does not ask about it, as it does not about the
        subscript of ``hl.store``: the subscript is each lowering's."""
        previous = self._uncompared_subscript
        self._uncompared_subscript = True
        try:
            yield
        finally:
            self._uncompared_subscript = previous

    def refuse_repeated_first_indexer_beside_a_zero_dim_index(
        self, index: typing.Sequence[object]
    ) -> None:
        """Refuse, for every backend, a subscript that binds into
        KNOWN_GAPS.md's zero-dim-index-counts-among-index-tensors: tensor
        indexers that broadcast together, a 0-d one beside two or more 1-D
        index tensors with the lanes of two sources, where the first index
        tensor of the subscript stands in it again (``[row, row, r[tile_r],
        c[tile_c]]``).

        Args:
            index: The full index list (may contain torch.Tensor or TensorType)

        1-D index tensors run along a dim each
        (``tensor_indexers_are_cartesian``).  The 0-d index tensor among
        them makes them share one dim, and where their lanes come from two
        sources (the blocks of two tiles, a tile's block beside a tensor that
        no tile gives) what a lowering then reaches or stores changes with
        the block sizes.  Wherever type propagation gives that shape to a
        result or compares it with a value (a subscript that is loaded or
        assigned, ``hl.load``, the value an atomic returns), such a
        subscript is an error, by name, until what it selects is decided.

        That is refused when the kernel is bound only where no config of the
        kernel has the result of the statement on whole tensors.  A lowering
        that pairs the lanes (Triton's) has it at a config whose blocks each
        hold their tile, and refuses the subscript at the other configs
        itself (``Backend.refuses_paired_index_lanes_per_config``): there
        this check does nothing, and a kernel binds that some config
        compiles.  A lowering that runs each 1-D index tensor along a dim of
        its own has another result at every config.

        Left alone: 1-D index tensors of one lane source
        (``_index_tensors_have_one_lane_source``), which pair the same
        elements at every block size; ``hl.store``, ``hl.prefetch`` and an
        assignment of a number, which have no result and compare nothing,
        and are each lowering's (``compute_per_dim_indexing`` refuses them
        config by config); a subscript in which
        another index tensor than the first stands twice, and one tile's
        index tensor beside a 0-d index tensor that stands twice.  The first
        index tensor may be one that the body loads or a host tensor (a
        kernel argument): both are refused."""
        if (
            self.backend.refuses_paired_index_lanes_per_config
            or self._uncompared_subscript
        ):
            return
        if self._first_indexer_stands_again_beside_a_zero_dim_index(
            index
        ) and not self._index_tensors_have_one_lane_source(index):
            raise exc.BackendUnsupported(
                self.backend_name,
                "a 0-d index tensor beside two or more 1-D index tensors, in "
                "a subscript whose first index tensor stands twice: whether "
                "the 1-D index tensors then pair up or index a dim each is "
                "not decided",
            )

    def refuse_repeated_first_indexer_beside_one_tile_at_two_dims(
        self, index: typing.Sequence[object]
    ) -> None:
        """Refuse, for every backend, 1-D tensor indexers that broadcast
        together, none of them 0-d, where the first of them stands in the
        subscript again and two of them are index tensors of one tile
        (``out[c, a, c]`` and ``out[c, c, a]`` with ``c = r[tile]`` and a
        range ``a``).

        Args:
            index: The full index list (may contain torch.Tensor or TensorType)

        1-D index tensors run along a dim each
        (``tensor_indexers_are_cartesian``), so the tile's block indexes
        against itself, block after block.  The elements that reaches change
        with the block size, and are those of the statement on whole tensors
        only where one block holds the tile.  Wherever type propagation
        gives the broadcast's shape to a result or compares it with a value
        (as for ``refuse_repeated_first_indexer_beside_a_zero_dim_index``),
        the subscript of a tile that some config can split is an error, by
        name, at every block size.

        Index tensors broadcast together only where one of them is no
        tile's block (a range, a host tensor): with a number, a slice or
        another tile's index tensor beside the two, the subscript is left
        alone.  So is one whose first index tensor stands once
        (``out[a, c, c]``, ``tile.index`` written at each place), and a call
        of ``hl.prefetch``, which reaches no element's value.  The first
        index tensor may be a range or a host tensor: both are refused.  A
        call of ``hl.store`` is asked too, though it has no result: the
        elements it would reach change with the block size as well.

        A tile that no config can split is left alone: its extent is known
        when the kernel is bound (a static shape, a literal, a specialized
        size), and it loops over ONE element or the kernel fixes a block
        size of that extent or more (``hl.tile(n, block_size=8)`` for six
        elements).  One block holds the tile at every config, so its index
        tensor is the whole tile at both dims (one element is what an
        integer in its place is: ``out[c, a, c]`` is ``out[r[0], :, r[0]]``)
        and the subscript reaches the elements of the statement on whole
        tensors.  What it reaches is the lowering's: index tensors of
        several elements run along a dim each.  A block size fixed below
        the extent, a block size that the config gives and an extent that
        is a symbol when the kernel is bound stay refused: some block is
        smaller than the tile there, or the kernel bound for one extent
        serves longer tensors."""
        # Import here to avoid circular import
        from .type_info import TensorType

        tensors = [
            k.fake_value if isinstance(k, TensorType) else k
            for k in index
            if isinstance(k, (torch.Tensor, TensorType))
        ]
        if not (
            self.tensor_indexers_are_cartesian(tensors)
            and sum(t is tensors[0] for t in tensors) > 1
            and self.should_broadcast_tensor_indexers(index)
        ):
            return

        def tile_of(tensor: torch.Tensor) -> int | None:
            block_id = self.get_block_id(tensor.size(0))
            if block_id is None:
                return None
            info = self.block_sizes[block_id]
            if info.reduction or not isinstance(
                info.block_size_source,
                (FixedBlockSizeSource, LoopSpecBlockSizeSource),
            ):
                return None
            return block_id

        def held_whole(block_id: int) -> bool:
            info = self.block_sizes[block_id]
            # A tile over a data-dependent bound, and a registered block
            # that loops of other extents share, have no size.
            if not isinstance(info.size, (int, torch.SymInt)):
                return False
            numel = info.numel
            if not isinstance(numel, sympy.Integer):
                return False
            if numel == 1:
                return True
            source = info.block_size_source
            if not isinstance(source, FixedBlockSizeSource):
                return False
            fixed = _to_sympy(source.value)
            return isinstance(fixed, sympy.Integer) and bool(fixed >= numel)

        tiles = [tile for t in tensors if (tile := tile_of(t)) is not None]
        if len(set(tiles)) < len(tiles):
            # A tile that no config can split has no smaller block to index
            # against itself: one element, or an extent that a block size
            # fixed by the kernel holds.  Its index tensor is the whole tile
            # at every config, whatever else stands in the subscript.  That
            # needs the extent when the kernel is bound (a static shape, a
            # literal, a specialized size).
            if all(held_whole(tile) for tile in tiles if tiles.count(tile) > 1):
                return
            raise exc.BackendUnsupported(
                self.backend_name,
                "two 1-D index tensors of one tile beside a 1-D index tensor "
                "that no tile gives (a range), in a subscript whose first "
                "index tensor stands twice: each runs along a dim of its "
                "own, and the tile's block would index against itself, block "
                "after block; for the whole tile at each dim, fix a block "
                "size that holds it (`hl.tile(n, block_size=...)` with `n` "
                "known when the kernel is bound)",
            )

    def _index_tensors_have_one_lane_source(
        self, index: typing.Sequence[object]
    ) -> bool:
        """Whether the index tensors of ``index`` that have dims get their
        lanes from one source: the block of one tile (the tile's own index,
        index tensors gathered through it, one of them standing twice), or
        dims of one length that no tile gives (a range, a host tensor).
        Such lanes pair element by element at every block size, which is the
        statement on whole tensors.  A tile's block beside a dim that no
        tile gives, and the blocks of two tiles, pair within a block: which
        elements meet changes with the block size."""
        # Import here to avoid circular import
        from .type_info import TensorType

        lengths = [
            tensor.size(0)
            for k in index
            if isinstance(k, (torch.Tensor, TensorType))
            and (tensor := k.fake_value if isinstance(k, TensorType) else k).ndim > 0
        ]
        sources = {self.get_block_id(length) for length in lengths}
        return len(sources) == 1 and (
            None not in sources
            or all(self.known_equal(length, lengths[0]) for length in lengths)
        )

    def _first_indexer_stands_again_beside_a_zero_dim_index(
        self, index: typing.Sequence[object]
    ) -> bool:
        # Import here to avoid circular import
        from .type_info import TensorType

        tensors = [
            k.fake_value if isinstance(k, TensorType) else k
            for k in index
            if isinstance(k, (torch.Tensor, TensorType))
        ]
        placed = [t for t in tensors if t.ndim > 0]
        return (
            len(placed) < len(tensors)
            and self.tensor_indexers_are_cartesian(placed)
            and sum(t is tensors[0] for t in tensors) > 1
            and self.should_broadcast_tensor_indexers(index)
        )

    def tensor_indexer_broadcast_shape(
        self, tensors: typing.Sequence[torch.Tensor]
    ) -> list[int | torch.SymInt]:
        """Compute broadcast shape for tensor indexers."""
        result: list[int | torch.SymInt] = []
        for sources in self.tensor_indexer_broadcast_sources(tensors):
            size = tensors[sources[0][0]].size(sources[0][1]) if sources else 1
            if (
                len(sources) > 1
                and self.logical_widths
                and (self.logical_factory_shapes or self.has_padded_factories)
            ):
                # Each selected length can take a turn supplying the
                # non-singleton axis. Reserve room for the widest one,
                # including when the narrower index comes first.
                sizes = [tensors[i].size(dim) for i, dim in sources]
                size = self._broadcast_index_width(sizes)
            result.append(size)
        # Normalize the result to use canonical block size variables
        return self._normalize_shape_to_block_vars(result)

    def _broadcast_index_width(
        self, sizes: typing.Sequence[int | torch.SymInt]
    ) -> int | torch.SymInt:
        symbolic = [n for n in sizes if isinstance(n, torch.SymInt)]
        if not symbolic:
            return max(sizes)
        if all(_to_sympy(sizes[0]) == _to_sympy(n) for n in sizes[1:]):
            return sizes[0]
        # A tile or a reduction dimension (e.g. arange(3)) also
        # supplies a mask. Keep its identity in either index order.
        for n in symbolic:
            if n._sympy_() not in self.logical_widths.values():
                return n
        blocks = [n for n in symbolic if self.lane_block_id(n) is not None]
        block = self.lane_block_id(blocks[0]) if blocks else None
        # When the first index was literal, preserve a distinct axis
        # for its legacy reduction slot even for a fixed block.
        if (
            block is not None
            and isinstance(sizes[0], torch.SymInt)
            and len(symbolic) == 1
            and self.get_block_id(symbolic[0]) is not None
        ):
            source = self.block_sizes[block].block_size_source
            if (
                isinstance(source, FixedBlockSizeSource)
                and isinstance(source.value, int)
                and all(source.value >= n for n in sizes if isinstance(n, int))
            ):
                return symbolic[0]
        width = compute_symbolic_min_max(tuple(sizes), max)
        if isinstance(width, torch.SymInt) and self.get_block_id(width) is None:
            self.widened_block_ids.setdefault(width._sympy_(), block)
        return width

    def rounds_factory_width(self, expr: sympy.Expr) -> bool:
        """Whether codegen rounds this backing after resolving the config."""
        return bool(self.logical_widths) and (
            expr in self.logical_widths.values() or expr in self.widened_block_ids
        )

    def lane_block_id(self, size: int | torch.SymInt) -> int | None:
        if self.widened_block_ids and isinstance(size, torch.SymInt):
            if (block := self.widened_block_ids.get(size._sympy_())) is not None:
                return block
        return self.get_block_id(size)

    @staticmethod
    def tensor_indexers_are_cartesian(tensors: typing.Sequence[torch.Tensor]) -> bool:
        """Whether tensor indexers that broadcast together each run along a
        dim of their own: several of them, all 1-D.  Any other set aligns its
        dims from the trailing end, as PyTorch does.  The shape of the value
        and the layout of the index expressions both follow this one rule."""
        return len(tensors) > 1 and all(t.ndim == 1 for t in tensors)

    def tensor_indexer_broadcast_sources(
        self, tensors: typing.Sequence[torch.Tensor]
    ) -> list[list[tuple[int, int]]]:
        """For each dim of ``tensor_indexer_broadcast_shape``, the
        ``(tensor, dim)`` positions of the indexer dims it runs along in
        subscript order. One dim per tensor for several 1-D indexers
        (the Cartesian case), else the dims of the tensors that align with it
        from the trailing end, leaving out those of size 1."""
        shapes = [list(t.size()) for t in tensors]
        if self.tensor_indexers_are_cartesian(tensors):
            return [[(i, 0)] for i in range(len(shapes))]
        max_ndim = max(len(s) for s in shapes)
        return [
            [
                (i, dim - max_ndim + len(s))
                for i, s in enumerate(shapes)
                if dim - max_ndim + len(s) >= 0
                and self.size_hint(s[dim - max_ndim + len(s)]) != 1
            ]
            for dim in range(max_ndim)
        ]

    def tensor_indexer_dims(
        self, indexer_tensor: torch.Tensor
    ) -> list[int | torch.SymInt]:
        """Return dims contributed by a tensor indexer (non-broadcast case)."""
        return [size for size, _ in self._tensor_indexer_dims(indexer_tensor)]

    def tensor_indexer_dim_sources(
        self, indexer_tensor: torch.Tensor
    ) -> list[int | None]:
        """The dim of ``indexer_tensor`` each of its ``tensor_indexer_dims``
        runs along, or None where no one dim does (a block's variable
        standing for several, or the 1 of an indexer of size-1 dims)."""
        return [dim for _, dim in self._tensor_indexer_dims(indexer_tensor)]

    def _tensor_indexer_dims(
        self, indexer_tensor: torch.Tensor
    ) -> list[tuple[int | torch.SymInt, int | None]]:
        """``tensor_indexer_dims`` with ``tensor_indexer_dim_sources``."""
        if indexer_tensor.ndim == 0:
            # Scalar tensor eliminates a dimension, contributes no output dims
            return []
        non_trivial = [
            (dim, size)
            for dim, size in enumerate(indexer_tensor.size())
            if self.size_hint(size) != 1
        ]
        # Use size-based approach to find block_id
        bid = self.resolve_block_id(non_trivial[0][1]) if non_trivial else None
        if bid is not None:
            var = self.block_sizes[self.canonical_block_id(bid)].var
            return [(var, non_trivial[0][0] if len(non_trivial) == 1 else None)]
        return [(size, dim) for dim, size in non_trivial] or [(1, None)]

    def new_index_result(
        self,
        tensor: torch.Tensor,
        output_shape: typing.Sequence[int | torch.SymInt],
        *,
        keep_static_extents: bool = False,
    ) -> torch.Tensor:
        """Create tensor for indexing ops with normalized shapes.

        Uses size-based approach to normalize all dimensions that correspond
        to block sizes to their canonical variables.  ``keep_static_extents``
        keeps each static extent of a shape of only static dims, as a
        subscript or view of a device tensor (``t[None, :]``, a gather of
        one) has its tensor's extents, rather than padding it to a power of
        two.
        """
        specialized_shape: list[int | torch.SymInt] = []
        for dim in output_shape:
            if isinstance(dim, torch.SymInt):
                expr = self.specialize_expr(_symint_sympy_expr(dim))
                if not expr.free_symbols:
                    with contextlib.suppress(TypeError, ValueError):
                        specialized_shape.append(int(expr))
                        continue
            specialized_shape.append(dim)
        # Normalize all dimensions to canonical block size variables
        shape = self._normalize_shape_to_block_vars(specialized_shape)
        static = [dim for dim in shape if isinstance(dim, int)]
        if (
            keep_static_extents
            and self.backend.pad_factory_tensors_to_power_of_2
            and len(static) == len(shape)
        ):
            # ``new_empty`` pads every dim of a shape of only static dims to a
            # power of two, but a view keeps its tensor's extents.  Name each
            # static non-power-of-2 dim (a padded ``hl.arange``'s) as
            # ``tensor_utils`` names the padded dim of a factory beside a tile,
            # by the reduction dim of its size.  Small dims too, unlike there:
            # ``hl.arange(5)`` is emitted over 8 lanes just as ``hl.arange(200)``
            # is over 256, and a reduction over it must mask them.
            count = len(self.block_sizes)
            shape = [self.padded_extent_dim(dim) for dim in static]
            self.subscript_extent_block_ids.update(range(count, len(self.block_sizes)))
            if self.typing_root_id is not None:
                for dim in shape:
                    block_id = self.get_block_id(dim)
                    if (
                        block_id is not None
                        and block_id in self.subscript_extent_block_ids
                        and self.block_sizes[block_id].literal_size
                    ):
                        self.literal_subscript_roots.setdefault(block_id, set()).add(
                            self.typing_root_id
                        )
        return tensor.new_empty(shape)

    def resolve_fragment_global(
        self, value: torch.SymInt | torch.SymFloat | torch.SymBool
    ) -> int | float | bool | None:
        """Resolve only a captured scalar or an occurrence evaluated by Python."""
        record = self.fragment_global_literals.get(id(value))
        if record is not None:
            assert record[0] is value
            return record[1]
        return None

    def record_fragment_global_operation(
        self,
        result: object,
        evaluate: typing.Callable[..., object],
        op: ast.AST,
        operands: tuple[object, ...],
    ) -> object:
        """Keep original scalar operations separate from their simplified symbols."""
        if not self.fragment_global_literals:
            return result
        values: list[int | float | bool] = []
        captured = False
        for operand in operands:
            if isinstance(operand, (torch.SymInt, torch.SymFloat, torch.SymBool)):
                value = self.resolve_fragment_global(operand)
                if value is None:
                    return result
                captured = True
                values.append(value)
            elif type(operand) in (int, float, bool):
                values.append(typing.cast("int | float | bool", operand))
            else:
                return result
        if not captured:
            return result
        # This is optional provenance, including for untaken branches. Bound
        # Python integer work before evaluating it; checking the result after
        # pow/left-shift would be too late to prevent a large allocation.
        limit = 4096
        bits = [value.bit_length() for value in values if type(value) is int]
        if any(width > limit for width in bits):
            return result
        if len(values) == 2 and all(type(value) in (int, bool) for value in values):
            left, right = (int(value) for value in values)
            if isinstance(op, ast.Pow) and abs(left) > 1 and right >= 0:
                if right > limit // left.bit_length():
                    return result
            elif isinstance(op, ast.LShift) and right >= 0:
                if right > limit - left.bit_length():
                    return result
            elif isinstance(op, ast.Mult):
                if left.bit_length() + right.bit_length() > limit:
                    return result
        try:
            value = evaluate(op, *values)
        except (ArithmeticError, ValueError):
            # Symbolic tracing also visits untaken branches. This optional
            # provenance must not evaluate an operation that its guard excludes.
            return result
        if type(value) not in (int, float, bool):
            return result
        if isinstance(result, (torch.SymInt, torch.SymFloat, torch.SymBool)):
            # Even an operator returning an existing wrapper/node must get its
            # own occurrence; e.g. x + 0 and x may have different zero signs.
            result = type(result)(result.node)
            self.fragment_global_literals[id(result)] = (
                result,
                typing.cast("int | float | bool", value),
            )
            return result
        # Some Torch versions fold a symbolic operation to a Python scalar.
        # All operands were proved above; keep the authored Python value.
        return value if type(result) in (int, float, bool) else result

    def container_identity(self, value: object) -> object:
        """Recover a container or declared-field holder during frontend tracing."""
        entry = self._container_identities.get(id(value))
        return entry[1].value if entry is not None else value

    def container_identity_witness(self, value: object) -> _ContainerIdentity | None:
        if not _supports_container_identity(value):
            return None
        entry = self._container_identities.get(id(value))
        if entry is not None:
            return entry[1]
        witness = _ContainerIdentity(value)
        self._container_identities[id(value)] = (value, witness)
        return witness

    def record_container_proxy(
        self, proxy: object, witness: _ContainerIdentity
    ) -> None:
        if witness.value is not None and _supports_container_identity(proxy):
            self._container_identities[id(proxy)] = (proxy, witness)

    def record_container_identity(self, proxy: object, original: object) -> None:
        witness = self.container_identity_witness(original)
        if witness is not None:
            self.record_container_proxy(proxy, witness)

    def clear_container_identities(self) -> None:
        # In particular, do not let a cached BoundKernel retain real input
        # tensors reachable through their tuple/list/dict arguments.
        for _, witness in self._container_identities.values():
            witness.value = None
        self._container_identities.clear()

    def renew_pinned_subscript_extents(self) -> None:
        """Replace each subscript extent's dim that a guard pinned to its
        padded size with a fresh dim of the same extent.

        Type propagation types a load over a range, ``hl.load(x, [i, cols])``
        in a grid kernel, with the padded power of two when no dim of the
        range's extent exists yet.  A subscript of the range typed after it,
        ``cols[None, :]``, then allocates that dim, and an op between the two
        pins the dim's var to the power of two.  Device IR tracing types the
        load again after the dim exists, so the load shares it, as when the
        subscript comes first; a fresh dim lets it do so instead of reading
        the pinned power of two.  No join record moves to the fresh dim
        (``subscript_extents_joined_in_loop``): a full slice joining the dim
        during type propagation clears its literal size, which renewal needs.
        """
        for block_id in sorted(self.subscript_extent_block_ids):
            info = self.block_sizes[block_id]
            size = info.size
            if (
                info.reduction
                and info.literal_size
                and isinstance(size, int)
                and info.var._sympy_() == next_power_of_2(size)
            ):
                info.retire_reduction()
                count = len(self.block_sizes)
                self.padded_extent_dim(size)
                self.subscript_extent_block_ids.update(
                    range(count, len(self.block_sizes))
                )

    def renew_factory_pinned_extents(self) -> None:
        """Replace each full slice's dim that a padded factory tensor pinned
        to its power of two with a fresh dim of the same extent, for a
        backend that asks (``Backend.joins_factory_extents``).

        Type propagation pads ``weight.new_zeros(n)`` to the next power of
        two of a static ``n`` (``tensor_utils._PadTensorFactoryMode``).  An
        op between that tensor and ``x[tile, :]`` over ``n`` columns pins
        the slice's dim to the power of two; the values of the axis then
        carry the literal, and the reductions over them take a dim of that
        size beside the slice's.  Device IR tracing types the slices again on
        the fresh dim, and the factory tensors of an extent recorded here
        with them (``factory_joined_extents``), so the axis has one dim and
        nothing pins it, as when ``n`` is a power of two.
        """
        from .host_function import HostFunction

        # Only walk the typed AST if a factory actually pinned a slice.
        checked = False
        for info in list(self.block_sizes):
            size = info.size
            if (
                info.reduction
                and not info.literal_size
                and isinstance(size, int)
                and size != next_power_of_2(size)
                and info.var._sympy_() == next_power_of_2(size)
            ):
                if not checked:
                    if not self.backend.joins_factory_extents(HostFunction.current()):
                        return
                    checked = True
                info.retire_reduction()
                self.factory_joined_extents.add(size)
                self.padded_extent_dim(size)

    def record_full_slice_dim(self, block_id: int) -> None:
        """Note that a full slice's dim is the reduction dim ``block_id``.

        Only a subscript extent's dim (``subscript_extent_block_ids``) is
        recorded, in ``subscript_extents_joined_by_slice``, and in
        ``subscript_extents_joined_in_loop`` when the slice is in a root loop
        whose subscripts typed the dim while its size was literal.  A
        reduction over the extent joins the dim too, but older versions gave
        the range's reads the slice's dim only.
        """
        if block_id not in self.subscript_extent_block_ids:
            return
        self.subscript_extents_joined_by_slice.add(block_id)
        if self.typing_root_id in self.literal_subscript_roots.get(block_id, ()):
            self.subscript_extents_joined_in_loop.add(block_id)

    def record_reduction_over(self, block_id: int) -> None:
        """Note a reduction over the reduction dim ``block_id``.

        Older versions could allocate a separate dimension here for a
        subscript extent's next power of two or a selected factory size.
        """
        if block_id in self.subscript_extent_block_ids:
            self.subscript_extent_reductions.setdefault(block_id, len(self.block_sizes))
        elif (
            self.logical_widths
            and not self.block_sizes[block_id].reduction
            and self.block_sizes[block_id].symbol() in self.logical_widths.values()
        ):
            self.factory_reduction_positions.setdefault(block_id, len(self.block_sizes))

    def to_fake(
        self,
        obj: object,
        origin: Origin,
        *,
        captures: dict[torch.Tensor, list[Origin]] | None = None,
    ) -> object:
        # Importing autotuner at module scope cycles back to CompileEnvironment.
        from ..autotuner.config_fragment import ConfigSpecFragment

        if obj is None:
            return None
        if isinstance(obj, ConfigSpecFragment) and not (
            origin.is_argument() and dataclasses.is_dataclass(obj)
        ):
            if origin.is_argument():
                raise TypeError(
                    f"unsupported config fragment argument ({origin}); "
                    "construct the fragment directly inside the kernel"
                )
            # Fragments describe compile-time choices, not runtime scalars.
            # register_tunable snapshots their metadata for the bound kernel.
            return obj
        if isinstance(obj, torch.Tensor):
            source = origin.to_source()
            if not origin.needs_rename():
                return self._to_fake_tensor(obj, source)
            # Lifting a cell can happen inside a helper. The converter's
            # own layout reads say nothing about the helper's arithmetic.
            previous = self.lifting_capture
            self.lifting_capture = True
            try:
                tensor = self._to_fake_tensor(obj, source)
                self._name_captured_tensor(tensor, origin, source)
                if captures is not None:
                    captures.setdefault(tensor, []).append(origin)
                return tensor
            finally:
                self.lifting_capture = previous
        if isinstance(obj, (bool, int, float)):
            if isinstance(obj, bool):
                with self.shape_env.ignore_fresh_unbacked_symbols():
                    numeric = self.shape_env.create_unbacked_symbool()
            elif isinstance(obj, int):
                # Preserve the concrete value as the initial hint so that
                # subsequent hl.specialize() calls can recover the real value
                # rather than falling back to the generic size hint.
                sym = self.create_unbacked_symint(hint=obj)
                try:
                    source = origin.to_source()
                except NotImplementedError:
                    pass
                else:
                    self.shape_env.var_to_sources[_symint_sympy_symbol(sym)] = [source]
                numeric = sym
            else:
                with self.shape_env.ignore_fresh_unbacked_symbols():
                    numeric = self.shape_env.create_unbacked_symfloat()
            if origin.is_global() and type(obj) in (int, float, bool):
                self.fragment_global_literals[id(numeric)] = (numeric, obj)
            return numeric
        if isinstance(
            obj,
            (
                torch.dtype,
                torch.device,
                types.BuiltinFunctionType,
                types.ModuleType,
                type,
            ),
        ):
            return obj
        if triton_is_available():
            from triton import JITFunction

            if isinstance(obj, JITFunction):
                from .triton.inline_triton_ops import jit_source

                return jit_source(obj)
        if is_api_func_itself(obj):
            # An API function is the object the compiler knows: the device
            # graph's nodes name it, and its side effect is registered for
            # it.  A lifted copy is another function, and it has no closure
            # of the user's to lift.  A user's wrapper that carries an API
            # function's attributes (``functools.wraps``) has one: it is a
            # helper, lifted below.
            return obj
        # Handle functions and Kernel objects
        from ..runtime.kernel import Kernel

        if isinstance(obj, (types.FunctionType, Kernel)) or hasattr(obj, "fn"):
            from .helper_function import extract_helper_function
            from .lift_closures import lift_closures

            # If Triton JITFunction is passed, try to unwrap to underlying Python function
            if hasattr(obj, "fn") and isinstance(obj.fn, types.FunctionType):
                fn = obj.fn
            else:
                fn = extract_helper_function(obj)
            if type(obj) is types.FunctionType and obj is fn and origin.is_argument():
                self.pinned_closure_owners.add(origin.to_source())
            return lift_closures(fn, origin)
        # Handle GraphModule - treat it like a function
        if isinstance(obj, torch.fx.GraphModule):
            # GraphModule can be treated like a callable function
            # We return it as-is since it will be called during execution
            return obj
        if isinstance(obj, ConstExpr):
            return obj.value
        if isinstance(obj, str):
            return obj
        if isinstance(obj, list):
            result = [
                self.to_fake(e, GetItemOrigin(origin, i), captures=captures)
                for i, e in enumerate(obj)
            ]
            if type(obj) is list:
                self.record_container_identity(result, obj)
            return result
        if isinstance(obj, tuple) and hasattr(obj, "_fields"):
            result = type(obj)(
                **{
                    k: self.to_fake(e, AttributeOrigin(origin, k), captures=captures)
                    for k, e in namedtuple_fields(obj).items()
                }
            )
            self.record_container_identity(result, obj)
            return result
        if isinstance(obj, tuple):
            result = tuple(
                self.to_fake(e, GetItemOrigin(origin, i), captures=captures)
                for i, e in enumerate(obj)
            )
            if type(obj) is tuple:
                self.record_container_identity(result, obj)
            return result
        if isinstance(obj, dict):
            result = {
                k: self.to_fake(e, GetItemOrigin(origin, k), captures=captures)
                for k, e in obj.items()
            }
            if type(obj) is dict:
                self.record_container_identity(result, obj)
            return result
        if dataclasses.is_dataclass(obj) and not isinstance(obj, type):
            # Preserve stored fields, including init=False, without rerunning
            # initialization (InitVar inputs need not be stored on the object).
            # Only the declared fields participate in typing; allocate that
            # representation without invoking a user-defined copy hook either.
            result = object.__new__(type(obj))
            for field in dataclasses.fields(obj):
                object.__setattr__(
                    result,
                    field.name,
                    self.to_fake(
                        getattr(obj, field.name),
                        AttributeOrigin(origin, field.name),
                        captures=captures,
                    ),
                )
            self.record_container_identity(result, obj)
            return result

        raise TypeError(f"unsupported argument type {type(obj)} ({origin})")

    def _name_captured_tensor(
        self, tensor: torch.Tensor, origin: Origin, source: Source
    ) -> None:
        # A lifted cell or container leaf has no local whose type would
        # otherwise name its dimensions. Keep the first source of the
        # symbols, independently of which paths need data operands.
        from .host_function import HostFunction
        from .host_function import SymbolOrigin

        if not HostFunction.has_current():
            return
        host = HostFunction.current()
        if origin.is_global():
            if tensor in self._global_tensor_sources:
                previous, module = self._global_tensor_sources[tensor]
                if previous != source:
                    # One path cannot guard two distinct globals. A shared
                    # cell will require a fresh binding in this case.
                    module = None
            else:
                alias = origin.root_rw_name()
                module = next(
                    (m.value for m in host.global_imports.values() if m.alias == alias),
                    None,
                )
            self._global_tensor_sources[tensor] = (source, module)
            host.tensor_to_origin[tensor] = origin
            first = self.input_sources[tensor]
            if _is_supported_tensor_input_source(first):
                # Direct parameter and global reads use the same slot
                # outside any lifted helper.
                self.guard_shared_cell(tensor, first)
            elif _is_supported_tensor_input_source(first, allow_closures=True):
                # The cell was lifted before the global. Its properties
                # still need the same checks as in the opposite order.
                self._closure_aliases.setdefault(first, set()).add(first)
        else:
            host.tensor_to_origin.setdefault(tensor, origin)
        if self.input_sources[tensor] != source:
            return
        for axis, size in enumerate(tensor.size()):
            if isinstance(size, torch.SymInt) and isinstance(
                symbol := size.node.expr, sympy.Symbol
            ):
                host.expr_to_origin.setdefault(
                    symbol, SymbolOrigin(TensorSizeOrigin(origin, axis), tensor)
                )

    def _maybe_recreate_symint(
        self,
        s: int | torch.SymInt,
        source: Source,
    ) -> int | torch.SymInt:
        """Create a fresh SymInt in our ShapeEnv that mirrors a foreign one.

        Equal foreign expressions share the symbol.  A compound one (``s0 - 1``
        for ``x[1:]``) gets one symbol for the whole expression, as every
        dynamic size gets in the Inductor lowering's bind: host arithmetic on
        it then folds the same way in both traces, which it would not over a
        mirror of ``s0`` (``(s0 - 1) + 1`` would become ``s0``).
        """
        if isinstance(s, int):
            return s
        outer_se = s.node.shape_env
        if outer_se is self.shape_env:
            return s
        assert outer_se is not None
        expr = s.node.expr
        assert isinstance(expr, sympy.Expr)
        if isinstance(expr, sympy.Integer):
            return int(expr)
        cache_key = (id(outer_se), expr)
        cached = self._foreign_symint_cache.get(cache_key)
        if cached is not None:
            return cached
        if free_unbacked_symbols(expr):
            result = self.create_unbacked_symint()
        else:
            hint = int(expr.xreplace(shape_env_var_hints(outer_se)))
            literal = foreign_literal(s)
            if literal is not None:
                # The capture specialized this size (pin_foreign_size).
                return literal
            if hint in (0, 1) and not expr.is_Symbol and outer_se.specialize_zero_one:
                # Like the foreign ShapeEnv's own sizes of 0 or 1, a literal
                # under a guard: as a symbol here, a size of 1 would meet our
                # size-1 guards, which the lowering's placeholder does not.
                # A plain symbol at 0 or 1 is no size (those are ints) but a
                # stride or a number, which stays a symbol.  The Dynamo
                # capture pins these before it binds (infer_output_spec).
                return pin_foreign_size(s)
            result = self._new_foreign_symint(outer_se, expr, hint, source)
        self._foreign_symint_cache[cache_key] = result
        return result

    def _new_foreign_symint(
        self, outer_se: ShapeEnv, expr: sympy.Expr, hint: int, source: Source
    ) -> int | torch.SymInt:
        # A fresh dynamic size or stride must admit zero whenever the
        # caller's whole expression does, even at a positive hint.
        try:
            lower = outer_se.bound_sympy(expr).lower
        except (KeyError, AttributeError, NotImplementedError):
            # An expression without a range rule proves no sign.
            lower = -int_oo
        symbol = self.shape_env.create_symbol(
            hint,
            source,
            dynamic_dim=DimDynamic.DYNAMIC,
            positive=True
            if self.settings.static_shapes or sympy.Gt(lower, 0) is sympy.true
            else None,
        )
        if lower == 0:
            self.shape_env._constrain_range(symbol, 0, int_oo)
        return self.shape_env.create_symintnode(symbol, hint=hint, source=source)

    def _recreate_foreign_strides(
        self,
        tensor: torch.Tensor,
        sizes: tuple[int | torch.SymInt, ...],
        source: Source,
    ) -> tuple[int | torch.SymInt, ...]:
        """The strides of foreign FakeTensor ``tensor``, whose sizes became
        ``sizes`` here.

        A stride that the foreign ShapeEnv proves dense over the next dim
        (``s2*Max(1, s1 - 1)`` for ``x[:, 1:] * 2``) is that product of our
        values, so the input stays as provably contiguous as it is there, also
        where a size became a symbol of its own.  Any other stride is rebuilt
        over the symbols that our sizes mirror (``2*s1`` for ``x[::2]``), or
        else is a symbol of its own, like a size.
        """
        strides: list[int | torch.SymInt] = []
        for dim in reversed(range(tensor.ndim)):
            # A stride that the capture specialized (pin_foreign_size) is
            # its literal, like a size, and so is an int.
            value = foreign_literal(tensor.stride(dim))
            if value is None:
                stride = typing.cast("torch.SymInt", tensor.stride(dim))
                if dim + 1 < tensor.ndim:
                    value = self._foreign_dense_stride(
                        stride,
                        tensor.stride(dim + 1),
                        tensor.size(dim + 1),
                        strides[-1],
                        sizes[dim + 1],
                    )
                if value is None:
                    value = self._foreign_stride(
                        stride,
                        TensorPropertySource(source, TensorProperty.STRIDE, dim),
                    )
            strides.append(value)
        return tuple(reversed(strides))

    @staticmethod
    def _foreign_dense_stride(
        stride: torch.SymInt,
        inner_stride: int | torch.SymInt,
        inner_size: int | torch.SymInt,
        our_inner_stride: int | torch.SymInt,
        our_inner_size: int | torch.SymInt,
    ) -> int | torch.SymInt | None:
        """Our ``stride`` where the foreign ShapeEnv proves it is
        ``inner_stride * inner_size`` (or ``* Max(1, inner_size)``), else None."""
        outer_se = stride.node.shape_env
        assert outer_se is not None
        expr = stride.node.expr
        inner = _to_sympy(inner_stride)
        size = _to_sympy(inner_size)
        for product, ours in (
            (sympy.Mul(inner, size), our_inner_size),
            (
                sympy.Mul(inner, Max(sympy.Integer(1), size)),
                torch.sym_max(1, our_inner_size),
            ),
        ):
            if expr == product or outer_se._maybe_evaluate_static(
                sympy.Eq(expr, product)
            ):
                return our_inner_stride * ours
        return None

    def _foreign_stride(
        self, stride: torch.SymInt, source: Source
    ) -> int | torch.SymInt:
        """A foreign stride that is no literal and not dense
        (``_recreate_foreign_strides``), rebuilt over the values of our sizes
        where it can be (``2*s1`` for ``x[::2]``, ``s1`` for ``x[:, 1:]`` of
        size ``s1 - 1``)."""
        outer_se = stride.node.shape_env
        assert outer_se is not None
        expr = typing.cast("sympy.Expr", stride.node.expr)
        if free_unbacked_symbols(expr):
            return self._maybe_recreate_symint(stride, source)
        hint = int(
            typing.cast("sympy.Integer", expr.xreplace(shape_env_var_hints(outer_se)))
        )
        values = self._foreign_symbol_values(outer_se, expr.free_symbols)
        if values is not None:
            # Not through the cache: a later size of this expression is a
            # symbol of its own.
            rebuilt = typing.cast("sympy.Expr", expr.xreplace(values))
            return self.shape_env.create_symintnode(rebuilt, hint=hint)
        # Not the source of this stride: an explicit read of it, whose
        # symbol the lowering creates alone, would then take another name.
        # That holds for a plain caller symbol that no size names as well
        # (the step of x[:, ::2]).
        stride_source = EphemeralSource(f"helion_foreign_stride_{source.name}")
        return self._new_foreign_symint(outer_se, expr, hint, stride_source)

    def _foreign_symbol_values(
        self, outer_se: ShapeEnv, symbols: typing.Iterable[sympy.Basic]
    ) -> dict[sympy.Basic, sympy.Expr] | None:
        """Our values of foreign ``symbols``: the symbol mirroring it, or one
        solved from a compound size it is added to (``s1`` is ``w + 1`` where
        ``s1 - 1`` became ``w``); None if one has neither."""
        cache = {
            expr: typing.cast("sympy.Expr", value._sympy_())
            for (env_id, expr), value in self._foreign_symint_cache.items()
            if env_id == id(outer_se) and isinstance(value, torch.SymInt)
        }
        values: dict[sympy.Basic, sympy.Expr] = {}
        for symbol in symbols:
            value = cache.get(typing.cast("sympy.Expr", symbol))
            if value is None:
                for size, ours in cache.items():
                    rest = sympy.Add(size, -typing.cast("sympy.Expr", symbol))
                    if (
                        symbol in size.free_symbols
                        and symbol not in rest.free_symbols
                        and rest.free_symbols <= cache.keys()
                    ):
                        value = typing.cast(
                            "sympy.Expr", sympy.Add(ours, -rest.xreplace(cache))
                        )
                        break
                else:
                    return None
            values[symbol] = value
        return values

    def _to_fake_tensor(self, tensor: torch.Tensor, source: Source) -> torch.Tensor:
        assert CompileEnvironment.current() is self
        assert not self.fake_mode.is_our_fake(tensor)
        if isinstance(tensor, FakeTensor):
            self._binds_outer_trace_inputs = True
            # FakeTensor from an outer tracing context (e.g. make_fx, Dynamo).
            # Create fresh symbols in our own ShapeEnv to avoid leaking
            # foreign symbols whose var_to_range entries are missing,
            # which causes assertion failures in _maybe_evaluate_static
            # on PyTorch versions without optimization_hint (< 2.12).
            new_sizes = tuple(
                self._maybe_recreate_symint(
                    s,
                    TensorPropertySource(source, TensorProperty.SIZE, i),
                )
                for i, s in enumerate(tensor.size())
            )
            new_strides = self._recreate_foreign_strides(tensor, new_sizes, source)
            result = torch.empty_strided(
                new_sizes,
                new_strides,
                dtype=tensor.dtype,
                device=tensor.device,
            )
        elif self.settings.static_shapes:
            result = torch.empty_strided(
                tensor.size(),
                tensor.stride(),
                dtype=tensor.dtype,
                device=tensor.device,
            )
            if self.symbolic_storage_offsets:
                result = self._at_symbolic_storage_offset(result, source)
        else:
            context = _static_dims_symbolic_context(tensor, source, self.shape_env)
            # Storage allocation inspects each extent for zero. That
            # decision belongs to fakeification alone. Keep the extents
            # symbolic until the kernel actually uses them.
            with (
                self.shape_env.suppress_guards()
                if tensor.numel() == 0
                else contextlib.nullcontext()
            ):
                result = self.fake_mode.fake_tensor_converter.from_real_tensor(
                    self.fake_mode,
                    tensor,
                    shape_env=self.shape_env,
                    source=source,
                    symbolic_context=context,
                )
            if result not in self.input_sources:
                # A view passed first can have caused the converter to
                # memoize this argument as view._base. A later call need
                # not have the same view relationship. Replay the size
                # from the argument that actually supplied it.
                for dim, size in enumerate(result.size()):
                    if (
                        isinstance(size, torch.SymInt)
                        and isinstance(symbol := size.node.expr, sympy.Symbol)
                        and (sources := self.shape_env.var_to_sources.get(symbol))
                        and isinstance(prop := sources[0], TensorPropertySource)
                        and isinstance(prop.base, AttrSource)
                        and prop.base.member == "_base"
                        and prop.base != source
                    ):
                        sources.insert(
                            0, TensorPropertySource(source, TensorProperty.SIZE, dim)
                        )
            if not isinstance(offset := result.storage_offset(), torch.SymInt):
                if result.layout == torch.strided and (
                    context is None
                    or any(dim != DimDynamic.STATIC for dim in context.dynamic_sizes)
                ):
                    # A dynamic binding can serve views at other offsets.
                    # Preserve the converter's aliases and tensor identity.
                    # The layout is unchanged so no new bounds guards apply.
                    prop = TensorPropertySource(source, TensorProperty.STORAGE_OFFSET)
                    symbolic = self.shape_env.create_symintnode(
                        self.shape_env.create_unspecified_symbol(
                            offset, prop, dynamic_dim=DimDynamic.DYNAMIC
                        ),
                        hint=offset,
                        source=prop,
                    )
                    # This is a change of representation, invisible to
                    # autograd. In particular it must not bump the version
                    # of an inference tensor or a view returned by split.
                    with (
                        torch._C._AutoDispatchBelowADInplaceOrView(),
                        self.shape_env.suppress_guards(),
                    ):
                        result.as_strided_(result.size(), result.stride(), symbolic)
                elif self.symbolic_storage_offsets:
                    result = self._at_symbolic_storage_offset(result, source)
        result = self.backend.normalize_input_fake_tensor(result)
        previous_source = self.input_sources.get(result)
        if previous_source is not None and previous_source != source:
            self._ambiguous_tensor_input_source_ids.add(id(result))
            self._unguarded_input_aliases.setdefault(result, set()).add(source)
            self._tensor_input_source_cache.pop(id(result), None)
            if not _is_supported_tensor_input_source(
                source
            ) and _is_supported_tensor_input_source(source, allow_closures=True):
                self._closure_aliases.setdefault(previous_source, set()).add(source)
        else:
            self.input_sources[result] = source
        if isinstance(source, LocalSource):
            for i, s in enumerate(result.size()):
                if isinstance(s, torch.SymInt) and isinstance(
                    s._sympy_(), sympy.Symbol
                ):
                    self.debug_shape_renames[s._sympy_()] = sympy.Symbol(
                        f"{source.local_name}_size{i}", integer=True
                    )
        return result

    def _at_symbolic_storage_offset(
        self, tensor: torch.Tensor, source: Source
    ) -> torch.Tensor:
        """``tensor``'s sizes and strides at a storage offset that is a symbol
        of its own (``symbolic_storage_offsets``): a view of a fresh storage
        that holds it past that many elements.  The symbol's hint is 16 bytes
        in, an aligned offset other than 0, which guards on it evaluate at;
        the symbol admits 0 (it is not declared positive)."""
        hint = max(1, 16 // tensor.element_size())
        offset_source = TensorPropertySource(source, TensorProperty.STORAGE_OFFSET)
        offset = self.shape_env.create_symintnode(
            self.shape_env.create_symbol(
                hint,
                offset_source,
                dynamic_dim=DimDynamic.DYNAMIC,
                # not positive: offset 0 is one of the offsets, so a comparison
                # with it records a guard rather than folding to False
                positive=None,
                do_not_specialize_zero_one=True,
            ),
            hint=hint,
            source=offset_source,
        )
        extent = (
            1
            + sum(
                (n - 1) * s for n, s in zip(tensor.size(), tensor.stride(), strict=True)
            )
            if tensor.numel()
            else 0
        )
        storage = torch.empty(offset + extent, dtype=tensor.dtype, device=tensor.device)
        return storage.as_strided(tensor.size(), tensor.stride(), offset)

    def try_concretize_symint(self, size: int | torch.SymInt) -> int | torch.SymInt:
        """Convert a SymInt to a plain int when the value is provably concrete.

        Backed SymInts (whose values are determined by input shapes) are
        concretized via their size hint.  Unbacked SymInts (e.g. block-size
        variables) are left symbolic.
        """
        if not isinstance(size, torch.SymInt):
            return size
        if _has_unbacked(size._sympy_()):
            return size
        return self.size_hint(size)

    def is_tunable_expr(self, expr: sympy.Basic) -> bool:
        """Whether ``expr`` has free symbols and all of them are tunables."""
        return bool(expr.free_symbols) and expr.free_symbols <= self.tunable_symbols

    def is_tunable_extent(self, size: int | torch.SymInt) -> bool:
        """Whether a tensor dim is sized by ``hl.register_tunable`` values alone.

        Such an extent is fixed per config but is not a block size, so a full
        slice over it needs a reduction dim for reductions, masks and loops.
        """
        return (
            isinstance(size, torch.SymInt)
            and self.is_tunable_expr(size._sympy_())
            and self.resolve_block_id(size) is None
        )

    def preserve_tunable_float_provenance(
        self, result: torch.SymFloat, operands: tuple[object, ...]
    ) -> None:
        """Keep fresh ordered-float symbols constant only for tunable-only inputs."""
        symbols: set[sympy.Basic] = set()
        for value in operands:
            if isinstance(value, (torch.SymInt, torch.SymFloat, torch.SymBool)):
                symbols.update(value._sympy_().free_symbols)
            elif type(value) not in (int, float, bool):
                return
        if symbols and symbols <= self.tunable_symbols:
            symbol = result._sympy_()
            assert isinstance(symbol, sympy.Symbol)
            self.tunable_symbols.add(symbol)

    def tunable_default_hint(
        self, expr: sympy.Basic, *, minimum: int = 2
    ) -> int | None:
        """``expr`` evaluated with every ``hl.register_tunable`` symbol at its default.

        A tunable-sized extent (a split-K factor sizing a workspace's
        reduction dim) is not an unknown runtime size: the kernel declared
        its range and default, and seeds size their loops over it from that
        default rather than from the generic unbacked hint of 8192. Only
        expressions whose free symbols are all integer tunables qualify; the
        default floor avoids singleton special cases in size hints.
        Region accounting can request a floor of one to count a single lane.
        """
        if not self.is_tunable_expr(expr):
            return None
        symbols = {
            symbol for symbol in expr.free_symbols if isinstance(symbol, sympy.Symbol)
        }
        substitutions: dict[sympy.Symbol, sympy.Integer] = {}
        for symbol in symbols:
            value = self.config_value_expressions.get(symbol)
            if (
                value is None
                or value.operation != "config"
                or len(value.arguments) != 1
            ):
                return None
            name = value.arguments[0]
            fragment = (
                self.config_spec.user_defined_tunables.get(name)
                if isinstance(name, str)
                else None
            )
            if fragment is None:
                return None
            default = fragment.default()
            if type(default) is not int:
                return None
            substitutions[symbol] = sympy.Integer(max(default, minimum))
        hinted = sympy.sympify(expr.xreplace(substitutions))
        if not isinstance(hinted, sympy.Integer):
            return None
        return max(int(hinted), minimum)

    def record_host_helper_call(
        self, result: torch.SymInt, operation: str, args: Sequence[object]
    ) -> None:
        """Record ``result``, the unbacked symbol the host helper
        ``operation`` returned for ``args``, in ``host_helper_calls``; an
        argument other than an integer or a SymInt records nothing."""
        operands: list[int | sympy.Expr] = []
        for arg in args:
            if (
                isinstance(arg, torch.SymInt)
                and (expr := _symint_expr(arg)) is not None
            ):
                operands.append(expr)
            elif type(arg) is int:
                operands.append(arg)
            else:
                return
        expr = _symint_expr(result)
        assert expr is not None
        self.host_helper_calls[expr] = (operation, tuple(operands))

    def config_value_symint(self, expression: ConfigValueExpression) -> torch.SymInt:
        """The unbacked symbol of the value ``expression`` computes from the
        config, recorded in ``config_value_expressions``: one per distinct
        expression, so a helper the type pass visits again (a loop body is
        visited until its types settle) or calls twice keeps one symbol."""
        symint = self.cached_create_unbacked_symint(("config_value", expression))
        expr = _symint_expr(symint)
        assert expr is not None
        self.config_value_expressions[expr] = expression
        return symint

    def fixed_block_sizes_are_numbers(self) -> bool:
        """Whether every block size that the kernel fixes is a number, so
        that a config gives each block its size without the host function. A
        symbolic one (a block size derived from another, ``block_size=rows //
        2``; an int argument; an input size that is not specialized) is
        resolved inside the host function during ranking and codegen."""
        return all(
            not isinstance(info.block_size_source, FixedBlockSizeSource)
            or isinstance(info.block_size_source.value, int)
            for info in self.block_sizes
        )

    def block_size_constrained_by_tracing(self, block_id: int) -> bool:
        """Whether tracing holds the block size of ``block_id`` to something
        that not every block size is, so that the kernel is what its source
        says only at the configs that agree. It replaced the block size's
        symbol by an integer (``int(tile.block_size)``), or guarded on it:
        with a test the kernel's code makes (``tile.block_size > 64``), each
        evaluated at the hint (KNOWN_GAPS.md, python-number-taken-at-a-hint
        and symbolic-bool-number-taken-at-a-hint), or with what a view of the
        tile's values needs (``ids[tile].reshape(-1, 2)`` records
        ``Eq(Mod(u0, 2), 0)``).

        What torch records about a size of at least 2 is no such guard
        (``Ne(u0, 1)`` where it broadcasts a dim): Helion takes a symbolic
        size to be that, and its code is the same at a block of one. A
        guard from any other frame has to hold with every tile's block at
        one or more and with any value of what else it reads, which no size
        bounds: ``tile.block_size > 1``, which Helion evaluates for the
        kernel, does not; neither does ``b.block_size + t.block_size > 2``
        beside a block ``b`` of one, nor ``tile.block_size + n > 1`` with an
        int argument ``n``."""
        symbols = _to_sympy(self.block_sizes[block_id].var).free_symbols
        tile_symbols = {
            symbol
            for info in self.block_sizes
            if info.is_tile
            for symbol in _to_sympy(info.var).free_symbols
        }

        def holds(guard: ShapeGuard) -> bool:
            if _recorded_by_torch(guard):
                return _holds_for_sizes(guard.expr)
            return _holds_for_sizes(
                guard.expr,
                {
                    typing.cast("sympy.Expr", symbol): ValueRanges(
                        1 if symbol in tile_symbols else -int_oo, int_oo
                    )
                    for symbol in guard.expr.free_symbols
                },
            )

        return not symbols or any(
            not symbols.isdisjoint(guard.expr.free_symbols) and not holds(guard)
            for guard in self.shape_env.guards
        )

    def check_config_values_unspecialized(self) -> None:
        """Raise TunableSpecialized when tracing has evaluated a value the
        config sets (a tunable, or a helper over tunables) at its hint, which
        every config would then compute with: when it replaced the value's
        symbol by an integer, or guarded on it with a test some configs fail,
        as a comparison in a function defined outside the kernel or in a
        builtin the kernel calls does (``min(foo, 128)``).  This catches what
        the type pass does not
        record, such as a helper called with keyword arguments or through a
        wrapper.  A replacement by another symbol (``assert n == foo`` on the
        host) still computes with the config's value."""
        for symbol, value in self.shape_env.replacements.items():
            if symbol in self.config_value_expressions and isinstance(
                value, sympy.Integer
            ):
                raise self.tunable_specialized(
                    symbol, f", where tracing set {self._spelled(symbol)} to {value}"
                )
        for guard in self.shape_env.guards:
            symbols = {
                symbol
                for symbol in self.config_value_expressions
                if symbol in guard.expr.free_symbols
            }
            if symbols and not self._holds_for_every_config(guard, symbols):
                where = (
                    "(in a builtin the kernel calls)"
                    if _in_builtin_call(guard.sloc.framework_loc)
                    else guard.sloc
                )
                raise self.tunable_specialized(
                    min(symbols, key=str),
                    f", by the test {self._spelled(guard.expr)} {where}",
                )

    def _holds_for_every_config(
        self, guard: ShapeGuard, symbols: AbstractSet[sympy.Expr]
    ) -> bool:
        """Whether ``guard`` holds under every config, its config value
        ``symbols`` taking the values the configs give them and its other
        symbols sizes.  A guard torch or Helion records about a size holds
        where the size is at least 2, as Helion takes every symbolic size to
        be, a size a tunable sets included (``Ne(u0, 1)`` beside a dim of
        ``foo``); a comparison the kernel's code makes must hold for every
        value the tunables take (``foo == 1`` with ``foo`` from 1 to 8 does
        not)."""
        if _recorded_by_compiler(guard) and _holds_for_sizes(guard.expr):
            return True
        return self._holds_for_config_values(guard.expr, symbols)

    def _holds_for_config_values(
        self, expr: sympy.Basic, symbols: AbstractSet[sympy.Expr]
    ) -> bool:
        """Whether ``expr`` holds for every value its config value ``symbols``
        take, its other symbols sizes: by the tunables' ranges where they
        decide it, else config by config."""
        ranges = {}
        for symbol in symbols:
            bounds = self._config_value_bounds(self.config_value_expressions[symbol])
            if bounds is None:
                break
            ranges[symbol] = ValueRanges(*bounds)
        else:
            if _holds_for_sizes(expr, ranges):
                return True
        return self._holds_for_each_config(expr, symbols)

    def picked_by_every_config(
        self, values: Sequence[int | torch.SymInt], op: object
    ) -> int | None:
        """The position of the argument of ``min(*values)`` (``max`` for
        ``op``) that every config picks, when each is a config value:
        ``min(foo, 8)`` is 8 where ``foo`` takes 16 to 256.  None when the
        configs pick different ones, or another symbol occurs."""
        exprs = [_to_sympy(value) for value in values]
        if any(self.config_value_expression(expr) is None for expr in exprs):
            return None
        compare = sympy.Le if op is builtins.min else sympy.Ge
        for position, candidate in enumerate(exprs):
            relations = [compare(candidate, other) for other in exprs]
            if sympy.false not in relations and all(
                self._holds_for_config_values(
                    relation,
                    {
                        symbol
                        for symbol in relation.free_symbols
                        if symbol in self.config_value_expressions
                    },
                )
                for relation in relations
            ):
                return position
        return None

    def _config_value_bounds(
        self, expression: int | str | ConfigValueExpression
    ) -> tuple[int, int] | None:
        """The least and greatest values ``expression`` takes over the
        configs (its tunables' ranges), or None where they are not known."""
        from ..autotuner.config_fragment import BaseIntegerFragment

        if isinstance(expression, int):
            return expression, expression
        if isinstance(expression, str):
            fragment = self.config_spec.user_defined_tunables.get(expression)
            if isinstance(fragment, BaseIntegerFragment):
                return fragment.low, fragment.high
            return None
        bounds = [self._config_value_bounds(arg) for arg in expression.arguments]
        if any(bound is None for bound in bounds):
            return None
        lows = [typing.cast("tuple[int, int]", bound)[0] for bound in bounds]
        highs = [typing.cast("tuple[int, int]", bound)[1] for bound in bounds]
        operation = expression.operation
        if operation == "config":
            return lows[0], highs[0]
        if operation in ("min", "max"):
            pick = min if operation == "min" else max
            return pick(lows), pick(highs)
        if operation == "add":
            return sum(lows), sum(highs)
        if min(lows) < 0:
            # The rules below are monotone over nonnegative operands only.
            return None
        if operation == "mul":
            return math.prod(lows), math.prod(highs)
        if operation == "next_power_of_2" and lows[0] >= 1:
            return next_power_of_2(lows[0]), next_power_of_2(highs[0])
        if operation == "cdiv" and lows[1] >= 1:
            return -(-lows[0] // highs[1]), -(-highs[0] // lows[1])
        if operation == "floordiv" and lows[1] >= 1:
            return lows[0] // highs[1], highs[0] // lows[1]
        return None

    def _holds_for_each_config(
        self, expr: sympy.Basic, symbols: AbstractSet[sympy.Expr]
    ) -> bool:
        """Whether ``expr`` holds under each config of the tunables its
        config value ``symbols`` read, tried one by one, with its other
        symbols sizes.  Past ``_CONFIGS_TRIED`` configs, or over a tunable
        whose values are not listed, it does not hold."""
        from ..autotuner.config_fragment import EnumFragment
        from ..runtime.config import Config

        expressions = {
            symbol: self.config_value_expressions[symbol] for symbol in symbols
        }
        names = sorted({key for e in expressions.values() for key in e.config_keys()})
        # Every value a config may hold: an enum's choices include those its
        # search leaves out (``search_choices``), which a config can still name.
        choices = [
            (
                list(fragment.choices)
                if len(fragment.choices) <= _CONFIGS_TRIED
                else None
            )
            if isinstance(fragment, EnumFragment)
            else fragment.search_values(limit=_CONFIGS_TRIED)
            for fragment in (
                self.config_spec.user_defined_tunables[name] for name in names
            )
        ]
        if (
            any(values is None for values in choices)
            or math.prod(len(typing.cast("list[object]", values)) for values in choices)
            > _CONFIGS_TRIED
        ):
            return False
        for values in itertools.product(*typing.cast("list[list[object]]", choices)):
            config = Config.from_dict(dict(zip(names, values, strict=True)))
            try:
                substitutions = {
                    symbol: sympy.Integer(expression.evaluate(config))
                    for symbol, expression in expressions.items()
                }
            except (TypeError, ValueError, ZeroDivisionError):
                return False
            if not _holds_for_sizes(expr.xreplace(substitutions)):
                return False
        return True

    def _spelled(self, expr: sympy.Basic) -> str:
        """``expr`` with each config value spelled as the kernel computes it
        (``Ne(foo, 1)``, ``next_power_of_2(foo)``)."""
        return str(
            expr.xreplace(
                {
                    symbol: sympy.Symbol(str(expression))
                    for symbol, expression in self.config_value_expressions.items()
                }
            )
        )

    def tunable_specialized(
        self, symbol: sympy.Expr, cause: str = ""
    ) -> exc.TunableSpecialized:
        """The refusal of the config value ``symbol`` evaluated at its hint,
        naming the first tunable it reads, that tunable's hint and ``cause``,
        what evaluated it (``", by the test Ne(foo, 1) (helpers.py:3 in f)"``)."""
        name = self.config_value_expressions[symbol].config_keys()[0]
        tunable = next(
            leaf
            for leaf, expression in self.config_value_expressions.items()
            if expression == ConfigValueExpression("config", (name,))
        )
        return exc.TunableSpecialized(
            name, shape_env_size_hint(self.shape_env, tunable), cause
        )

    def config_value_expression(
        self, expr: sympy.Basic
    ) -> int | ConfigValueExpression | None:
        """``expr`` as an expression over config values: an integer, a symbol
        with a recorded ``config_value_expressions`` entry, or sums, products,
        floor divisions, minima and maxima of those (the argument ``foo * 2``
        of a host helper over a tunable ``foo``, or ``min(foo, 100)`` written
        in device code).  None when another symbol occurs."""
        if not isinstance(expr, sympy.Expr):
            return None
        if (expression := self.config_value_expressions.get(expr)) is not None:
            return expression
        if isinstance(expr, sympy.Integer):
            return int(expr)
        if isinstance(expr, sympy.Add):
            operation = "add"
        elif isinstance(expr, sympy.Mul):
            operation = "mul"
        elif isinstance(expr, FloorDiv):
            operation = "floordiv"
        elif isinstance(expr, sympy.Min):
            operation = "min"
        elif isinstance(expr, sympy.Max):
            operation = "max"
        else:
            return None
        operands: list[int | ConfigValueExpression] = []
        for arg in expr.args:
            operand = self.config_value_expression(arg)
            if operand is None:
                return None
            operands.append(operand)
        return ConfigValueExpression(operation, tuple(operands))

    def config_value(self, value: object, config: Config) -> int | None:
        """``value`` as the integer ``config`` gives it, or None when it stays
        dynamic.  Every ``hl.register_tunable`` symbol and host helper over
        them takes its value from ``config`` (``config_value_expressions``),
        and every block-size symbol its block's configured size, itself
        resolved the same way (``block_size=[bs * 2]`` over
        ``bs = hl.register_block_size(...)``); any other symbol leaves the
        value dynamic: a dynamic input size, and a grid index or a tile's
        ``begin``, ``end``, ``count`` or ``id``, which name a block too
        (``get_block_id``) but take a value per tile at run time."""
        return self._config_value(value, config, frozenset())

    def config_may_fix(self, value: object) -> bool:
        """Whether some config gives ``value`` an integer (``config_value``):
        every symbol in it is a tunable or a host helper over them, or a
        block-size symbol whose block's size a config may fix in turn."""
        return self._config_may_fix(value, frozenset())

    def _config_may_fix(self, value: object, resolving: frozenset[int]) -> bool:
        expr = self._config_expr(value)
        if expr is None or isinstance(expr, int):
            return expr is not None
        sources = self._config_sources(expr, resolving)
        if sources is None:
            return False
        for source in sources.values():
            if isinstance(source, ConfigValueExpression):
                continue
            block_size_source = self.block_sizes[source].block_size_source
            if isinstance(
                block_size_source, FixedBlockSizeSource
            ) and not self._config_may_fix(
                block_size_source.value, resolving | {source}
            ):
                return False
        return True

    @staticmethod
    def _config_expr(value: object) -> int | sympy.Basic | None:
        """``value`` as an int or a sympy expression; None for a bool or a
        value of another type."""
        if isinstance(value, bool):
            return None
        if isinstance(value, int):
            return value
        if isinstance(value, torch.SymInt):
            return value._sympy_()
        if isinstance(value, sympy.Basic):
            return value
        return None

    def _config_sources(
        self, expr: sympy.Basic, resolving: frozenset[int]
    ) -> dict[sympy.Symbol, ConfigValueExpression | int] | None:
        """Each symbol in ``expr`` with what gives it a value under a config:
        the expression of a tunable or a host helper over them
        (``config_value_expressions``), or the id of a block-size symbol's
        block not in ``resolving``.  None when another symbol is in it."""
        sources: dict[sympy.Symbol, ConfigValueExpression | int] = {}
        for symbol in expr.free_symbols:
            if not isinstance(symbol, sympy.Symbol):
                return None
            if (expression := self.config_value_expressions.get(symbol)) is not None:
                sources[symbol] = expression
                continue
            block_id = self._block_size_block_id(symbol)
            if block_id is None or block_id in resolving:
                return None
            sources[symbol] = block_id
        return sources

    @staticmethod
    def _block_size_block_id(symbol: sympy.Symbol) -> int | None:
        """The block whose block-size symbol ``symbol`` is (``BlockSizeOrigin``,
        not a grid index or a tile's ``begin`` / ``end`` / ``id``)."""
        from .host_function import HostFunction

        origin_info = HostFunction.current().expr_to_origin.get(symbol)
        if origin_info is not None and isinstance(origin_info.origin, BlockSizeOrigin):
            return origin_info.origin.block_id
        return None

    def _config_value(
        self, value: object, config: Config, resolving: frozenset[int]
    ) -> int | None:
        expr = self._config_expr(value)
        if expr is None or isinstance(expr, int):
            return expr
        sources = self._config_sources(expr, resolving)
        if sources is None:
            return None
        substitutions: dict[sympy.Basic, sympy.Integer] = {}
        for symbol, source in sources.items():
            if isinstance(source, ConfigValueExpression):
                size = source.evaluate(config)
            else:
                size = self._config_value(
                    self.block_sizes[source].from_config(config),
                    config,
                    resolving | {source},
                )
                if size is None:
                    return None
            substitutions[symbol] = sympy.Integer(size)
        resolved = sympy.sympify(expr.xreplace(substitutions))
        if not isinstance(resolved, sympy.Integer):
            resolved = sympy.simplify(resolved)
        return int(resolved) if isinstance(resolved, sympy.Integer) else None

    def size_hint(self, n: int | torch.SymInt) -> int:
        if isinstance(n, torch.SymInt):
            expr = n._sympy_()
            if _has_unbacked(expr):
                var_hints = shape_env_var_hints(self.shape_env)
                # For unbacked symbols, try to use the hint we stored in var_to_val
                # when creating the symint (see create_unbacked_symint).
                # This preserves the original value passed to the kernel.
                if expr in var_hints:
                    return int(var_hints[expr])
                # A min or max over config values and sizes (``min(foo,
                # 32)``) takes the value their hints give it, as Python's min
                # would.
                if isinstance(expr, (sympy.Min, sympy.Max)) and (
                    free_unbacked_symbols(expr) <= self.config_value_expressions.keys()
                ):
                    hinted = expr.xreplace(
                        {
                            symbol: var_hints[symbol]
                            for symbol in expr.free_symbols
                            if symbol in var_hints
                        }
                    )
                    if isinstance(hinted, sympy.Integer):
                        return int(hinted)
                # Fall back to default hint if not found
                return 8192

            return shape_env_size_hint(self.shape_env, n._sympy_())
        assert isinstance(n, int)
        return n

    def codegen_facts(self) -> CodegenFacts:
        """The shape facts as they are, for ``restore_codegen_facts``."""
        assert isinstance(self.shape_env, _GuardedShapeEnv)
        return CodegenFacts(
            guards=self.shape_env.guard_state(),
            specialized_vars=frozenset(self.specialized_vars),
            singleton_vars=frozenset(self.singleton_vars),
            keyed_size_equalities=frozenset(self.keyed_size_equalities),
            specialized_strides=frozenset(self.specialized_strides),
        )

    def restore_codegen_facts(self, facts: CodegenFacts) -> bool:
        """Return the shape facts to ``facts``: the guards recorded since, and
        the sizes and strides they keyed (``resolve_broadcast_dim``'s size 1,
        ``is_singleton_size``), are forgotten.  Facts as they were are left
        alone, the ShapeEnv's caches with them.  Whether any were forgotten."""
        assert isinstance(self.shape_env, _GuardedShapeEnv)
        if not self.shape_env.learned_since(facts.guards) and (
            self.specialized_vars,
            self.singleton_vars,
            self.keyed_size_equalities,
            self.specialized_strides,
        ) == (
            facts.specialized_vars,
            facts.singleton_vars,
            facts.keyed_size_equalities,
            facts.specialized_strides,
        ):
            return False
        self.shape_env.restore_guard_state(facts.guards)
        self.specialized_vars = set(facts.specialized_vars)
        self.singleton_vars = set(facts.singleton_vars)
        self.keyed_size_equalities = set(facts.keyed_size_equalities)
        self.specialized_strides = set(facts.specialized_strides)
        return True

    def is_singleton_size(self, size: int | torch.SymInt) -> bool:
        """Specialize input singletons without fixing configurable tile extents.

        Backed input sizes need a binding-cache guard when collapsed. Allocation
        sizes involving unbacked tile symbols must remain valid across configs,
        even when their tracing hint happens to be one.
        """
        if not isinstance(size, torch.SymInt):
            return size == 1
        symbols = _symint_free_symbols(size)
        if _has_unbacked(size._sympy_()):
            return self.known_equal(size, 1)
        singleton = bool(size == 1)
        if singleton:
            # ShapeEnv equality guards alone are not part of BoundKernel's
            # cache key. Capture symbols before evaluating the equality, which
            # may replace the backed expression with the constant one.
            self.specialized_vars.update(symbols)
            self.singleton_vars.update(symbols)
        return singleton

    def known_equal(self, a: int | torch.SymInt, b: int | torch.SymInt) -> bool:
        if isinstance(a, torch.SymInt) or isinstance(b, torch.SymInt):
            sa = _symint_expr(a) if isinstance(a, torch.SymInt) else sympy.Integer(a)
            sb = _symint_expr(b) if isinstance(b, torch.SymInt) else sympy.Integer(b)
            if sa is None or sb is None:
                return False
            if sa == sb:
                return True
            res = self.shape_env._maybe_evaluate_static(sympy.Eq(sa, sb))
            if res is None:
                return False
            return bool(res)
        return a == b

    def resolve_broadcast_dim(
        self,
        size: int | torch.SymInt,
        block_id: int,
        offset: int | torch.SymInt = 0,
    ) -> None:
        """Settle whether a tensor dim indexed by block ``block_id`` is size 1.

        Indexing a size-1 dim with a tile over a larger extent broadcasts.  A
        dynamic size is compared with 1 under a guard unless it provably
        covers the tile's extent plus ``offset``: at size 1 such a tile is at
        most one wide there, where indexing equals broadcasting, so the
        tile's own dim (``x[tile]`` over ``x.size()``) records no guard.  A
        true comparison replaces the symbol by 1, which later
        ``known_equal(size, 1)`` checks see, and either outcome's guard,
        recorded during code generation, keys the bound kernel.
        """
        if not isinstance(size, torch.SymInt) or self.known_equal(size, 1):
            return
        if any(
            self.get_block_id(symbol) is not None
            for symbol in _to_sympy(size).free_symbols
        ):
            # A size computed from block sizes (``cdiv(n, block)`` partials)
            # is fixed by the config, not by the inputs: a guard would settle
            # it for whichever config compiled first.
            return
        if not self.covers_tiles(size, block_id, offset):
            bool(size == 1)

    def covers_tiles(
        self,
        size: int | torch.SymInt,
        block_id: int,
        offset: int | torch.SymInt = 0,
    ) -> bool:
        """Whether a tensor dim of ``size`` provably covers the extent that block
        ``block_id`` tiles, plus ``offset``."""
        extent = self.block_sizes[self.canonical_block_id(block_id)].size
        return isinstance(extent, (int, torch.SymInt)) and self.known_nonnegative(
            _to_sympy(size - extent - offset)
        )

    def known_nonnegative(self, expression: sympy.Expr) -> bool:
        """Prove ``expression >= 0`` without adding a specialization guard."""
        expression = self.shape_env.simplify(sympy.simplify(expression))
        if expression.is_nonnegative is True:
            return True
        if not expression.free_symbols.issubset(self.shape_env.var_to_range):
            return False
        result = self.shape_env._maybe_evaluate_static(sympy.Ge(expression, 0))
        return result is sympy.true

    def known_multiple(self, a: sympy.Expr, b: int | torch.SymInt) -> bool:
        a = self.specialize_expr(_to_sympy(a))
        b_expr = self.specialize_expr(_to_sympy(b))
        if isinstance(a, (int, sympy.Integer)) and isinstance(
            b_expr, (int, sympy.Integer)
        ):
            return (int(a) % int(b_expr)) == 0
        return False

    def specialized_multiple(self, value: object, divisor: int) -> bool:
        """Whether ``value`` (an int, SymInt or sympy expression) is a
        multiple of ``divisor`` for every input this bound kernel may see.

        A static value proves it directly.  A dynamic value is proven through
        the ``input_tensor_metadata`` specialization fact: the bound kernel is
        then keyed on the exact input sizes and strides, so the traced hint
        is the runtime value while that holds (``exact_input_metadata_holds``,
        ``keyed_hint``).  Unbacked symbols have no such hint.
        """
        if divisor <= 1:
            return True
        if isinstance(value, bool):
            return False
        if isinstance(value, int):
            return value % divisor == 0
        expr: sympy.Expr
        if isinstance(value, torch.SymInt):
            expr = typing.cast("sympy.Expr", value._sympy_())
        elif isinstance(value, sympy.Expr):
            expr = value
        else:
            return False
        if isinstance(expr, sympy.Integer):
            return int(expr) % divisor == 0
        if not self.exact_input_metadata_holds():
            return False
        hint = self.keyed_hint(expr)
        return hint is not None and hint % divisor == 0

    @property
    def backend(self) -> Backend:
        return self._backend

    @property
    def backend_name(self) -> str:
        return self._backend.name

    @property
    def codegen_name(self) -> str:
        return self._backend.codegen_name

    @property
    def ptx_capability(self) -> tuple[int, int] | None:
        """Compute capability when the kernel lowers to NVIDIA PTX, else None."""
        if not self.backend.uses_triton_compiler or is_hip():
            return None
        return self.config_spec.target_device_capability

    def index_type(self) -> str:
        """Backend-specific index type string based on Settings()."""
        return self._backend.index_type_str(self.index_dtype)

    def triton_index_type(self) -> str:
        """Deprecated alias for index_type()."""
        return self.index_type()

    def sympy_debug(self, expr: sympy.Basic) -> str:
        return str(expr.xreplace(self.active_debug_shape_renames))

    def __enter__(self) -> Self:
        assert tls.env is None, "CompileEnvironment already active"
        self.fake_mode.__enter__()
        tls.env = self
        return self

    @contextlib.contextmanager
    def suspend(self, *, owned: bool = True) -> typing.Iterator[None]:
        """Temporarily leave this environment while compiling an owned stage
        (``owners`` names it to the stage's environment), or (not ``owned``) a
        kernel whose own key answers for the calls that its code serves."""
        assert tls.env is self
        self.__exit__(None, None, None)
        outer = tls.suspended
        tls.suspended = (self, *outer) if owned else ()
        try:
            yield
        finally:
            tls.suspended = outer
            self.__enter__()

    @staticmethod
    def owners() -> tuple[CompileEnvironment, ...]:
        """The environments that were left for the current one
        (``suspend``), innermost first.  The code being generated is a
        stage of theirs and serves the calls that their code serves.  What
        an owner says of those calls (``storage_facts_enforced``,
        ``inputs_are_graph_buffers``, its config spec's
        ``unversioned_aot_code``) is not set on the stage's environment,
        which no call is dispatched to: a rule that reads it for the stage
        asks the owners."""
        return tls.suspended

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc_value: BaseException | None,
        traceback: TracebackType | None,
    ) -> None:
        tls.env = None
        self.fake_mode.__exit__(exc_type, exc_value, traceback)

    @staticmethod
    def current() -> CompileEnvironment:
        if (env := tls.env) is not None:
            return env
        raise NoCurrentEnvironment from None

    @staticmethod
    def has_current() -> bool:
        return tls.env is not None

    def fixed_block_id(self, size: sympy.Symbol) -> int | None:
        """The block whose fixed size is the host value ``size`` -- a tile
        loop over an int argument or a global, ``hl.tile(n,
        block_size=block)`` -- when exactly one block has it.

        The size of such a tile is its block's own symbol to the tracer,
        and PyTorch 2.16 hands the lowering the host value's symbol
        instead (its ``SymNode.expr`` replaces through the shape
        environment before caching): ``get_block_id`` knows the first
        alone.  Two blocks of one host value are not told apart here."""
        blocks = [
            info.block_id
            for info in self.block_sizes
            if isinstance(info.block_size_source, FixedBlockSizeSource)
            and isinstance(info.block_size_source.value, torch.SymInt)
            and _symint_expr(info.block_size_source.value) == size
        ]
        return blocks[0] if len(blocks) == 1 else None

    def get_block_id(self, size: int | torch.SymInt | sympy.Basic) -> int | None:
        """
        Get the block ID associated with a given size expression.

        This method determines if a size expression corresponds to a registered block size
        or grid index in the current compilation environment. It looks up the origin information of
        symbolic expressions to find their associated block IDs.

        Args:
            size: The size expression to check. Can be an integer, torch.SymInt, or sympy.Basic.

        Returns:
            The block ID if the size corresponds to a registered block size, None otherwise.
        """
        if isinstance(size, torch.SymInt):
            expr = _symint_expr(size)
            if isinstance(expr, sympy.Symbol):
                return self.get_block_id(expr)
            return None
        if isinstance(size, sympy.Symbol):
            from .host_function import HostFunction

            origin_info = HostFunction.current().expr_to_origin.get(size)
            if origin_info is not None and isinstance(
                origin_info.origin,
                BlockSizeOrigin,
            ):
                return origin_info.origin.block_id
            if origin_info is not None and isinstance(origin_info.origin, GridOrigin):
                return origin_info.origin.block_id
        return None

    def registered_extent_owner(self, block_id: int) -> int | None:
        """Return an untiled registered config axis behind an extent or its alias."""
        symbol = self.block_sizes[block_id].symbol()
        return next(
            (
                info.block_id
                for info in self.block_sizes
                if isinstance(info.size, AutoSize) and info.symbol() == symbol
            ),
            None,
        )

    def pin_unflattened_along(self, size: int | torch.SymInt) -> None:
        """For an op along a dim of extent ``size``: pin the loop of the tile
        it measures unflattened (``BlockSizeInfo.pin_unflattened``)."""
        if (block_id := self.resolve_block_id(size)) is not None:
            self.block_sizes[block_id].pin_unflattened()

    def resolve_block_id(self, size: object) -> int | None:
        """Resolve the block id carried by ``size``'s symbolic provenance."""

        if not isinstance(size, (int, torch.SymInt, sympy.Expr)):
            return None

        if isinstance(size, torch.SymInt):
            if (block_id := self.get_block_id(size)) is not None:
                return block_id
            expr = _symint_expr(size)
            if isinstance(expr, sympy.Symbol):
                from .host_function import HostFunction

                origin_info = HostFunction.current().expr_to_origin.get(expr)
                if origin_info is not None and isinstance(
                    origin_info.origin, GridOrigin
                ):
                    return origin_info.origin.block_id
            if isinstance(expr, sympy.Expr):
                expr = self.specialize_expr(expr)
                if expr is None or getattr(expr, "free_symbols", None):
                    block_id = self.get_block_id(expr)
                    if block_id is not None:
                        return block_id
                    if isinstance(expr, sympy.Symbol):
                        from .host_function import HostFunction

                        origin_info = HostFunction.current().expr_to_origin.get(expr)
                        if origin_info is not None and isinstance(
                            origin_info.origin, GridOrigin
                        ):
                            return origin_info.origin.block_id
                if (
                    expr is not None
                    and not getattr(expr, "free_symbols", None)
                    and hasattr(self, "block_sizes")
                ):
                    for info in reversed(self.block_sizes):
                        if info.reduction and info.size_matches(expr):
                            return info.block_id
            return None

        expr = _to_sympy(size)
        if isinstance(expr, sympy.Expr):
            expr = self.specialize_expr(expr)
        if expr is None or getattr(expr, "free_symbols", None):
            block_id = self.get_block_id(size)
            if block_id is not None:
                return block_id
            if isinstance(expr, sympy.Symbol):
                from .host_function import HostFunction

                origin_info = HostFunction.current().expr_to_origin.get(expr)
                if origin_info is not None and isinstance(
                    origin_info.origin, GridOrigin
                ):
                    return origin_info.origin.block_id
            return None
        if (block_id := self.get_block_id(size)) is not None:
            return block_id
        if hasattr(self, "block_sizes"):
            for info in reversed(self.block_sizes):
                if info.reduction and info.size_matches(expr):
                    return info.block_id
        return None

    def canonical_block_id(self, block_id: int) -> int:
        """Follow block-size aliases back to their canonical symbolic owner.

        Reduction lowering creates a separate output-range block even when
        that range is exactly an already-active tile block.  In that case
        ``allocate_reduction_dimension`` deliberately reuses the tile's
        symbolic variable, so preserve that identity here as well as for the
        explicit ``FixedBlockSizeSource`` aliases.
        """

        seen: set[int] = set()
        current = block_id
        while current not in seen:
            seen.add(current)
            info = self.block_sizes[current]
            source = info.block_size_source
            if isinstance(source, FixedBlockSizeSource):
                value = source.value
            elif self.backend.canonicalizes_reduction_loop_blocks() and isinstance(
                source, ReductionLoopBlockSizeSource
            ):
                value = info.size
            else:
                break
            if not isinstance(value, torch.SymInt):
                break
            value_expr = value._sympy_()
            # ``get_block_id`` intentionally prefers the newest matching
            # reduction block.  Canonicalization needs the opposite: locate
            # the earlier owner whose symbol was reused when this alias was
            # allocated.  This is also usable after HostFunction teardown.
            next_block_id = next(
                (
                    candidate.block_id
                    for candidate in self.block_sizes[:current]
                    if candidate.symbol() == value_expr
                ),
                None,
            )
            if next_block_id is None:
                next_block_id = self.get_block_id(value)
            if next_block_id is None or next_block_id == current:
                break
            current = next_block_id
        return current

    def resolve_codegen_block_id(
        self,
        block_id: int,
        codegen: object,
        graph: object | None = None,
    ) -> int:
        """Map an aliased block-size symbol back to the live loop block for codegen."""

        active_device_loops = getattr(codegen, "active_device_loops", {})
        if active_device_loops.get(block_id):
            return block_id

        canonical = self.canonical_block_id(block_id)

        def active_candidates(block_ids: list[int]) -> list[int]:
            return [
                candidate
                for candidate in block_ids
                if active_device_loops.get(candidate)
                and self.canonical_block_id(candidate) == canonical
            ]

        def pick_candidate(candidates: list[int]) -> int | None:
            if not candidates:
                return None
            if len(candidates) == 1:
                return candidates[0]
            return None

        if graph is not None:
            graph_block_ids = [
                graph_info.block_ids
                for graph_info in getattr(codegen, "codegen_graphs", [])
                if hasattr(graph_info, "block_ids") and graph_info.graph is graph
            ]
            if len(graph_block_ids) == 1:
                if (
                    candidate := pick_candidate(active_candidates(graph_block_ids[0]))
                ) is not None:
                    return candidate

        if (
            candidate := pick_candidate(
                active_candidates(list(active_device_loops.keys()))
            )
        ) is not None:
            return candidate
        return block_id

    def register_jagged_tile(self, block_id: int, parent_ids: list[int]) -> None:
        self.jagged_tile_parent_ids[block_id] = parent_ids

    def is_jagged_tile(self, block_id: int) -> bool:
        return block_id in self.jagged_tile_parent_ids

    def register_loop_start(
        self, block_id: int, begin: object, step: object = 1
    ) -> None:
        """Record where a loop over ``block_id`` starts and how it steps.

        ``hl.tile`` and ``hl.grid`` take a begin of either sign, and a
        loop's coordinates (``tile.begin``, ``tile.end``, ``tile.id``, a
        grid index) start there: what reads their sign asks this record.  A
        block that several loops run over (one registered block size) holds
        each loop's.  ``begin`` and ``step`` are the traced values: an int,
        a symbolic int, or a tensor for a bound that is loaded.
        """
        self.loop_starts.setdefault(block_id, []).append((begin, step))


class NoCurrentEnvironment(RuntimeError):
    pass


class AutoSize:
    """A marker used to delay setting the size of a block until it is known."""


@dataclasses.dataclass
class BlockSizeInfo:
    """
    Information about a block size.
    Used to track the block size for a given dimension.
    """

    block_id: int
    size: torch.SymInt | int | AutoSize | None
    var: torch.SymInt
    reduction: bool
    block_size_source: BlockSizeSource
    debug_names: set[str] = dataclasses.field(default_factory=set)
    # A reduction dim allocated for a literal tensor-factory size
    # (``allocate_reduction_dimension(..., guard=False)``): it unifies with
    # another size only when they are known equal, never by guarding a dynamic
    # input size to the literal.  Cleared once a known-equal non-literal size
    # (a full slice of a specialized dim) joins it.
    literal_size: bool = False
    # Merging can retire an axis while its stable ID must remain addressable.
    retired: bool = False

    @property
    def is_tile(self) -> bool:
        return not self.reduction and not self.retired

    def retire_reduction(self) -> None:
        assert self.reduction
        self.reduction = False
        self.retired = True

    def add_debug_name(self, name: str) -> None:
        if not name:
            return
        self.debug_names.add(name)

    @property
    def numel(self) -> sympy.Expr:
        assert isinstance(self.size, (int, torch.SymInt))
        return _to_sympy(self.size)

    def known_multiple(self, block_size: int | torch.SymInt) -> bool:
        if block_size == 1:
            return True
        if not isinstance(self.size, (int, torch.SymInt)):
            return False
        return CompileEnvironment.current().known_multiple(self.numel, block_size)

    def size_hint(self) -> int:
        size = self.size
        assert isinstance(size, (int, torch.SymInt))
        return CompileEnvironment.current().size_hint(size)

    def size_matches(self, numel: sympy.Expr | None) -> bool:
        """Check if a concrete numel value matches this block's concrete size.

        Both sides must be concrete (no free symbols) for this to return True.
        Used by resolve_block_id to match constant reduction dimensions.
        """
        if numel is None or not isinstance(self.size, (int, torch.SymInt)):
            return False
        return numel == self.numel

    def dim_matches(self, dim_symbol: sympy.Expr | None) -> bool:
        """Check if a symbolic tensor dimension corresponds to this block.

        Compares against the sympy Symbol underlying self.var, which is the
        same object as the symbol in kernel_tensor_sizes shape tuples (both
        originate from the same fake tensor .size() call during tracing).
        Used by adjust_block_size_constraints to map blocks to tensor dims.
        """
        if dim_symbol is None or not isinstance(self.size, (int, torch.SymInt)):
            return False
        return dim_symbol == _to_sympy(self.var)

    def mark_alternate_size(self, size: torch.SymInt | int | None) -> None:
        """If a block size is used with a different size, we need to clear the hint to enable masking."""
        if isinstance(self.size, AutoSize):
            # The block size was created by hl.register_block_size, and we didn't know the size yet.
            self.size = size
            if size is not None:
                env = CompileEnvironment.current()
                # Refresh the var_to_val hint to match the resolved block size
                hint = env.size_hint(size)
                # An empty logical extent cannot replace a registered physical
                # width: a later live tile may reuse this same block ID.
                if hint == 0:
                    return
                shape_env_var_hints(env.shape_env)[self.symbol()] = sympy.Integer(hint)
                with contextlib.suppress(KeyError):
                    # update the size hint now that we know the size
                    env.config_spec.block_sizes.block_id_lookup(
                        self.block_id
                    ).update_hint(hint)
        elif size is None or self.size is None or self.size != size:
            self.size = None

    def symbol(self) -> sympy.Symbol:
        expr = _symint_expr(self.var)
        if isinstance(expr, sympy.Symbol):
            return expr
        return _symint_sympy_symbol(self.var)

    def from_config(self, config: Config) -> int | torch.SymInt | None:
        value = self.block_size_source.from_config(config, self)
        if isinstance(value, torch.SymInt):
            env = CompileEnvironment.current()
            if (block_id := env.get_block_id(value)) is not None:
                canonical_block_id = env.canonical_block_id(block_id)
                if canonical_block_id != self.block_id:
                    return env.block_sizes[canonical_block_id].from_config(config)
        return value

    def from_config_assert(self, config: Config) -> int | torch.SymInt:
        val = self.from_config(config)
        assert val is not None
        return val

    def from_config_int(self, config: Config, *, key: bool = True) -> int:
        """The block's size under ``config`` as an integer, for code that
        needs one at compile time (task counts, module constexprs).

        A size the config fixes (a tunable, or a host helper over tunables
        such as ``block_k = next_power_of_2(cdiv(k, split_k))``) takes the
        value ``config_value`` gives it: its symbol is unbacked, with torch's
        fallback hint, and ``int()`` would pin it to that hint for every
        later config of the bound kernel.  Symbols ``hl.specialize`` keyed
        count as their values, and so do module-global ints and closure
        captures, as constants: the bound kernel does not rebind when one of
        those changes.  A size over input sizes takes their values, and the
        binding keys on each input size it reads; ``key=False``, for a
        heuristic whose answer need not hold for every call, keys nothing.
        Raises InvalidConfig for a size over a scalar argument, which the
        bound kernel does not key (``hl.specialize`` it), and for a size with
        no value at compile time (a config value beside a dynamic size)."""
        env = CompileEnvironment.current()
        size = self.from_config_assert(config)
        if isinstance(size, int):
            return size
        # hl.specialize keys its symbols' values, so they are constants here.
        expr = env.specialize_expr(typing.cast("sympy.Expr", size._sympy_()))
        sources = env.shape_env.var_to_sources
        unbacked = free_unbacked_symbols(expr)
        if any(
            _is_supported_tensor_input_source(source)
            for symbol in unbacked
            for source in sources.get(symbol, ())
        ):
            raise exc.InvalidConfig(
                f"block {self.block_id}'s size {expr} reads a scalar argument, "
                "whose value the bound kernel does not key; hl.specialize it"
            )
        expr = env.definition_constants(expr)
        value = env.config_value(expr, config)
        if value is not None:
            return value
        if free_unbacked_symbols(expr):
            raise exc.InvalidConfig(
                f"block {self.block_id}'s size {expr} has no value at compile "
                "time, as when a config value meets a dynamic size; use "
                "static_shapes=True or hl.specialize the size"
            )
        if key:
            # Each input size the block reads keys the binding, through the
            # symbol that stands for it where torch merged two sizes.
            for symbol in env.shape_env.replace(expr).free_symbols:
                symbol = typing.cast("sympy.Symbol", symbol)
                value = shape_env_size_hint(env.shape_env, symbol)
                env.keyed_size_equalities.add((symbol, sympy.Integer(value)))
        return int(shape_env_size_hint(env.shape_env, expr))

    def is_flattened(self, config: Config) -> bool:
        spec = CompileEnvironment.current().config_spec
        return spec.flatten_loops.config_get(config.flatten_loops, self.block_id, False)

    def pin_unflattened(self) -> None:
        """Pin this tile's loop unflattened for an op along its dim
        (``pin_unflattened_loops``): where a flattened tile's dims share one
        index (``Backend.flattened_tile_shares_one_index``), none of them is a
        dim of its own."""
        env = CompileEnvironment.current()
        if self.is_tile and env.backend.flattened_tile_shares_one_index():
            env.config_spec.pin_flatten_loop(self.block_id)

    def update_min_block(self, value: int, *, allow_flattened: bool = True) -> None:
        spec = CompileEnvironment.current().config_spec
        if not allow_flattened:
            spec.flatten_loops.disable_block_id(self.block_id)
        with contextlib.suppress(KeyError):
            spec.block_sizes.block_id_lookup(self.block_id).update_min(value)

    def update_max_block(self, value: int) -> None:
        spec = CompileEnvironment.current().config_spec
        with contextlib.suppress(KeyError):
            spec.block_sizes.block_id_lookup(self.block_id).update_max(value)

    def update_default_floor(self, value: int) -> None:
        spec = CompileEnvironment.current().config_spec
        with contextlib.suppress(KeyError):
            spec.block_sizes.block_id_lookup(self.block_id).update_default_floor(value)


class BlockSizeSource:
    def from_config(
        self, config: Config, block_size_info: BlockSizeInfo
    ) -> int | torch.SymInt | None:
        raise NotImplementedError

    def l2_grouping(self, config: Config) -> int:
        return 1


@dataclasses.dataclass
class FixedBlockSizeSource(BlockSizeSource):
    value: int | torch.SymInt
    # Whether ``value`` reads a symbol that no host variable names, a host
    # helper over tunables written inline (``inline_config_symbols``), so the
    # block varies with the config.  The type pass sets it once it knows
    # those symbols.
    varies_with_config: bool = dataclasses.field(default=False, compare=False)
    # Optional config key holding an integer widening multiplier (> 1) on a
    # static integer logical tile (e.g. a 128-row or 32-col logical tile
    # executed on a wider physical MMA tile without AST source rewriting).
    factor_config_key: str | None = dataclasses.field(default=None, compare=False)
    # Whether ``value`` is the step of an ``hl.grid``: the stride between two
    # iterations of its loop, and no number of elements of a tile.
    grid_step: bool = dataclasses.field(default=False, compare=False)

    def from_config(
        self, config: Config, block_size_info: BlockSizeInfo
    ) -> int | torch.SymInt:
        if (
            self.varies_with_config
            and isinstance(self.value, torch.SymInt)
            and (expr := _symint_expr(self.value)) is not None
        ):
            # A host helper over tunables written inline in ``block_size``
            # (``helion.next_power_of_2(foo)``) has no host variable to pass
            # its value in: the block takes the value under ``config`` and is
            # static, like a literal block size.
            resolved = CompileEnvironment.current().config_constants(expr, config)
            if isinstance(resolved, sympy.Integer):
                return int(resolved)
        if self.factor_config_key is not None and isinstance(self.value, int):
            factor = config.get(self.factor_config_key, 1)
            if isinstance(factor, int) and not isinstance(factor, bool) and factor > 1:
                return self.value * factor
        return self.value


@dataclasses.dataclass
class LoopSpecBlockSizeSource(BlockSizeSource):
    @staticmethod
    def tiles_by_one(block_size_info: BlockSizeInfo) -> bool:
        """Whether the tile is one element whatever block size a config gives it: a
        size-1 dimension, unless its block may overshoot (a matmul output dimension)
        and the backend's tiles may exceed it or the lowering that overshoots pads it
        (``pads_unit_extent``)."""
        env = CompileEnvironment.current()
        size = block_size_info.size
        specs = env.config_spec.block_sizes
        block_id = block_size_info.block_id
        return (
            isinstance(size, (int, torch.SymInt))
            and env.known_equal(size, 1)
            and (
                block_id not in specs.valid_block_ids()
                or (spec := specs.block_id_lookup(block_id)).max_size <= 1
                or not (env.backend.tiles_exceed_extents or spec.pads_unit_extent)
            )
        )

    def from_config(self, config: Config, block_size_info: BlockSizeInfo) -> int:
        if self.tiles_by_one(block_size_info):
            return 1
        specs = CompileEnvironment.current().config_spec.block_sizes
        return config.block_sizes[specs.block_id_to_index(block_size_info.block_id)]


@dataclasses.dataclass
class ReductionLoopBlockSizeSource(BlockSizeSource):
    def from_config(
        self, config: Config, block_size_info: BlockSizeInfo
    ) -> int | torch.SymInt | None:
        # ``config.reduction_loops`` holds one entry per *registered* rollable
        # dim (``config_spec.reduction_loops``), so look the dim up by block id
        # as the strategy selection does: an unregistered earlier dim would
        # shift a positional index onto another dim's chunk.
        env = CompileEnvironment.current()
        chunk = env.config_spec.reduction_loops.config_get(
            config.reduction_loops, block_size_info.block_id, None
        )
        if chunk is None:
            # Registered extents use their selected count, never the tracing
            # hint used to construct their symbolic full-slice reduction alias.
            if (
                owner := env.registered_extent_owner(block_size_info.block_id)
            ) is not None:
                return env.block_sizes[owner].from_config(config)
            size = max(1, block_size_info.size_hint())
            # Backends override static_rdim_size to control whether the
            # persistent-reduction extent is rounded up to a power of two
            # (Triton/CuTe) or kept exact (Pallas).
            return env.backend.static_rdim_size(size)
        return chunk


def warning(warning: exc.BaseWarning | type[exc.BaseWarning]) -> None:
    """Print a warning to stderr if it's not in the ignore list."""
    env = CompileEnvironment.current()
    if callable(warning):
        warning = warning()

    if not isinstance(warning, exc.BaseWarning):
        raise TypeError(f"expected BaseWarning, got {type(warning)}")

    # Check if this warning type should be ignored
    if isinstance(warning, tuple(env.settings.ignore_warnings)):
        return
    from .ast_extension import ExtendedAST

    if isinstance(warning, exc.TensorOperationInWrapper) and any(
        node._compiler_inserted for node in ExtendedAST.current()
    ):
        # A host tensor operation a backend rewrite inserted (e.g. the CuTe
        # operand staging copy), not one the user wrote.
        return
    print(f"WARNING[{type(warning).__name__}]: {warning.args[0]}", file=sys.stderr)


def warn_dropped(key: str, value: object, reason: str) -> None:
    """Warn (``exc.ConfigRequestDropped``) that codegen drops the config's
    explicit request ``key=value``, once per kernel and reason (an autotune
    search compiles its candidates into captured output).  Only in a kernel's
    environment: ``ConfigSpec.normalize`` also runs outside it, and again in
    it for codegen."""
    if not CompileEnvironment.has_current():
        return
    dropped = exc.ConfigRequestDropped(f"{key}={value!r}", reason)
    reported = CompileEnvironment.current().dropped_requests
    if str(dropped) not in reported:
        reported.add(str(dropped))
        warning(dropped)


def warn_oversized_thread_tensor(config: Config, threads: int, limit: int) -> None:
    """Warn (``exc.OversizedThreadTensor``), once per kernel, where a device
    tensor holds more than ``limit`` elements per thread under ``config``,
    ``threads`` threads holding it (``largest_thread_tensor``)."""
    env = CompileEnvironment.current()
    if env.thread_tensor_warned:
        return
    largest = env.largest_thread_tensor(config, threads)
    if largest is not None and largest[1] > limit:
        env.thread_tensor_warned = True
        shape, elements = largest
        warning(exc.OversizedThreadTensor(list(shape), elements, threads, limit))


def _symint_sympy_expr(x: torch.SymInt) -> sympy.Expr:
    """Narrow ``x._sympy_()`` to ``sympy.Expr``.

    A ``torch.SymInt`` is backed by a ``sympy.Expr`` at runtime, but for the one of a
    tunable that is a bool or a number (``EnumFragment((True, 2))``): its value is a
    condition, on which this raises.  Newer torch annotates ``_sympy_()`` as returning
    the wider ``sympy.Basic``, so this re-establishes the narrower type the rest of the
    compiler relies on.
    """
    expr = x._sympy_()
    assert isinstance(expr, sympy.Expr)
    return expr


def _symint_sympy_symbol(x: torch.SymInt) -> sympy.Symbol:
    """Narrow ``x._sympy_()`` to ``sympy.Symbol`` for sites keyed by a bare symbol."""
    sym = x._sympy_()
    assert isinstance(sym, sympy.Symbol)
    return sym


def _symint_free_symbols(
    x: torch.SymInt, *, original: bool = False
) -> set[sympy.Symbol]:
    """Layout reads need their original symbols even when an earlier
    guard has replaced one of them by a literal or another input."""
    expr = _symint_expr(x) if original else x._sympy_()
    if expr is None:
        return set()
    return {s for s in expr.free_symbols if isinstance(s, sympy.Symbol)}


def _storage_offset_is_symbolic(tensor: torch.Tensor) -> bool:
    """Whether ``tensor``'s traced storage offset is a symbolic expression
    (dynamic shapes) rather than a constant."""
    offset = tensor.storage_offset()
    return isinstance(offset, torch.SymInt) and bool(_symint_free_symbols(offset))


def _to_sympy(x: int | torch.SymInt | sympy.Expr) -> sympy.Expr:
    if isinstance(x, torch.SymInt):
        return _symint_sympy_expr(x)
    if isinstance(x, int):
        return sympy.Integer(x)
    if isinstance(x, sympy.Expr):
        return x
    # type: ignore [missing-attribute]
    return sympy.sympify(x)


def compute_symbolic_min_max(
    args: tuple[int | torch.SymInt, ...], op: object
) -> torch.SymInt | int:
    if any(isinstance(arg, (float, torch.SymFloat)) for arg in args):
        # The symbolic min and max are those of sizes and block sizes: a
        # SymInt with an integer hint, which a float scalar does not have.
        name = "min" if op is builtins.min else "max"
        raise exc.TypeInferenceError(
            f"{name}() of a float scalar is not supported in device code: it "
            "takes ints, block sizes and scalar tensors"
        )
    env = CompileEnvironment.current()
    # Fold keyed zeros in this expression only. A power may need the
    # extremum as a constant, while a loop still needs its symbolic extent.
    zeros = env.key_scalar_zero(*args)
    # Over config values, the argument every config picks is the value.
    if (position := env.picked_by_every_config(args, op)) is not None:
        return args[position]
    shape_env = env.shape_env
    sympy_op = sympy.Min if op is builtins.min else sympy.Max
    hint_fn = min if op is builtins.min else max

    expr = _to_sympy(args[0]).xreplace(zeros)
    hint = env.size_hint(args[0])

    for arg in args[1:]:
        rhs_expr = _to_sympy(arg).xreplace(zeros)
        rhs_hint = env.size_hint(arg)
        expr = sympy_op(expr, rhs_expr)  # type: ignore[call-arg]
        hint = hint_fn(hint, rhs_hint)  # type: ignore[arg-type]

    return shape_env.create_symintnode(expr, hint=hint)  # type: ignore[return-value]


def _symint_expr(x: torch.SymInt) -> sympy.Expr | None:
    expr = getattr(getattr(x, "node", None), "_expr", None)
    if isinstance(expr, sympy.Expr):
        return expr
    with contextlib.suppress(Exception):
        return _symint_sympy_expr(x)
    return None


def _has_unbacked(expr: sympy.Basic) -> bool:
    # pyrefly: ignore [missing-attribute]
    return any(n.name.startswith("u") for n in expr.free_symbols)


def format_shape(shape: tuple[object, ...]) -> str:
    def _format_dim(dim: object) -> str:
        if isinstance(dim, torch.SymInt):
            env = CompileEnvironment.current()
            block_id = env.get_block_id(dim)
            if block_id is not None and (
                names := sorted(env.block_sizes[block_id].debug_names)
            ):
                return f"{' or '.join(names)} (symbol: {dim})"
        return str(dim)

    return "(" + ", ".join(_format_dim(d) for d in shape) + ")"
