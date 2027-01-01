from __future__ import annotations

import ast
import builtins
import contextlib
import copy
import dataclasses
import functools
from inspect import getattr_static
from inspect import getsource
from itertools import starmap
import math
import operator
import re
from textwrap import dedent
import types
from typing import TYPE_CHECKING
from typing import Any
from typing import NoReturn
from typing import TypeVar
from typing import cast

import sympy
import torch
from torch._dynamo.source import TensorProperty
from torch._dynamo.source import TensorPropertySource
from torch._subclasses.fake_tensor import FakeTensor
from torch.fx.experimental import proxy_tensor
from torch.fx.experimental.symbolic_shapes import GuardOnDataDependentSymNode
from torch.fx.experimental.symbolic_shapes import free_symbols
from torch.fx.experimental.symbolic_shapes import free_unbacked_symbols
from torch.overrides import TorchFunctionMode
from torch.utils._python_dispatch import TorchDispatchMode
from torch.utils._pytree import tree_leaves
from torch.utils._pytree import tree_map_only
from torch.utils._sympy.functions import FloatTrueDiv
from torch.utils._sympy.functions import FloorDiv
from torch.utils._sympy.functions import IntTrueDiv
from torch.utils._sympy.functions import Max as TorchMax
from torch.utils._sympy.functions import Min as TorchMin
from torch.utils._sympy.functions import PythonMod
from torch.utils._sympy.functions import ToFloat

try:
    from torch._higher_order_ops.effects import _get_effect
except ImportError:  # older torch has no effect query: torch.ops calls stay opaque
    _get_effect = None

from .. import exc
from .._utils import _read_cell
from .._utils import cdiv
from .._utils import next_power_of_2
from ..autotuner.config_fragment import _BUILTIN_TUNABLE_FRAGMENTS
from ..autotuner.config_fragment import _FRAGMENT_CHANGED_MESSAGE
from ..autotuner.config_fragment import ConfigSpecFragment
from ..autotuner.config_fragment import _plain_builtin_fragment_key
from ..autotuner.config_fragment import _same_scalar
from ..autotuner.config_spec import BlockSizeSpec
from ..autotuner.config_spec import NumThreadsSpec
from ..language._decorators import _TENSOR_METHOD_REPLACEMENTS
from ..language._decorators import bind_compiler_api_call
from ..language._decorators import get_device_func_replacement
from ..language._decorators import is_api_func
from ..language.constexpr import ConstExpr
from ..language.stack_tensor import StackTensor
from ..language.tile_proxy import Tile
from ..language.tile_proxy import _CheckForIndexCalls
from .ast_extension import ExtendedAST
from .compile_environment import AutoSize
from .compile_environment import CompileEnvironment
from .compile_environment import ConfigValueExpression
from .compile_environment import FixedBlockSizeSource
from .compile_environment import LoopSpecBlockSizeSource
from .compile_environment import RuntimeInputSpecialization
from .compile_environment import _ContainerIdentity
from .compile_environment import _is_supported_tensor_input_source
from .compile_environment import _symint_expr
from .compile_environment import _symint_free_symbols
from .compile_environment import compute_symbolic_min_max
from .compile_environment import shape_env_var_hints
from .compile_environment import warning
from .container_identity import record_opaque_container_result
from .device_assertion import device_assertion_context
from .device_function import contains_only_block_size_symbols
from .fragment_call import guard_fragment_call_input
from .host_function import HostFunction
from .host_function import NoCurrentFunction
from .host_function import SymbolOrigin
from .lift_closures import lift_closures
from .symbolic_method_checks import checked_first
from .symbolic_method_checks import replaced_in_this_thread
from .tensor_utils import SHAPE_ATTRIBUTES
from .tensor_utils import host_dispatch_mode
from .tensor_utils import host_modes_trusted
from .tensor_utils import shape_attribute
from .tensor_utils import tensor_for_shape_read
from .utils import compute_slice_size
from .utils import host_subscript_geometry
from .utils import is_basic_host_subscript
from .utils import refuse_bool_index_entry
from .variable_origin import AttributeOrigin
from .variable_origin import BlockSizeOrigin
from .variable_origin import ConfiguredBlockSizeOrigin
from .variable_origin import GetItemOrigin
from .variable_origin import GridOrigin
from .variable_origin import Origin
from .variable_origin import ScalarArithmeticOrigin
from .variable_origin import ScalarRoundingOrigin
from .variable_origin import TensorSizeOrigin
from .variable_origin import TensorStrideOrigin
from .variable_origin import TileBeginOrigin
from .variable_origin import TileEndOrigin
from .variable_origin import guarded_arithmetic
from .variable_origin import integer_arithmetic

if TYPE_CHECKING:
    from collections.abc import Callable
    from collections.abc import Iterable
    from collections.abc import Iterator
    from collections.abc import Sequence
    from collections.abc import Sized
    from typing import SupportsInt
    from typing_extensions import Self

    from torch._guards import Source
    from torch._ops import OpOverload
    from torch._ops import OpOverloadPacket

    _T = TypeVar("_T")


# Ops not matching this emit a warning if they are used in a host function
regexp_allowed_host_ops: re.Pattern[str] = re.compile(
    r"like|new|broadcast|promote|view|reshape|expand|permute|strided|"
    r"transpose|contiguous|unsqueeze|squeeze|zero|rand|full|fill"
)


def _is_known_host_value(value: object) -> bool:
    """Whether Python protocols can only reach builtin or compiler proxy code.

    Do not flatten arbitrary pytrees or inspect user attributes here: those
    operations can themselves call Python that changes tensor storage.
    """
    active: set[int] = set()

    def known(item: object) -> bool:
        kind = type(item)
        if CompileEnvironment.has_current():
            original = CompileEnvironment.current().container_identity(item)
            if type(original) is not kind and not any(
                type(original) is container
                for container in (tuple, list, dict, set, frozenset, torch.Size, slice)
            ):
                # Declared-field records are represented by plain dictionaries
                # during tracing. Their runtime protocols are not dict's.
                return False
        if (
            any(
                kind is safe
                for safe in (
                    type(None),
                    bool,
                    int,
                    float,
                    complex,
                    str,
                    bytes,
                    range,
                    torch.SymInt,
                    torch.SymFloat,
                    torch.SymBool,
                    torch.dtype,
                    torch.device,
                    torch.layout,
                    torch.memory_format,
                    FakeTensor,
                )
            )
            or item is Ellipsis
        ):
            return True
        if not any(
            kind is container
            for container in (tuple, list, dict, set, frozenset, torch.Size, slice)
        ):
            return False
        identity = id(item)
        if identity in active:
            return False
        active.add(identity)
        try:
            if kind is dict:
                return all(
                    known(key) and known(value)
                    for key, value in cast("dict[object, object]", item).items()
                )
            if kind is slice:
                item = cast("slice", item)
                return all(known(part) for part in (item.start, item.stop, item.step))
            return all(known(part) for part in cast("Iterable[object]", item))
        finally:
            active.remove(identity)

    return known(value)


# Capture Python-library identities before user code can replace module attrs.
_NATIVE_TENSOR_CLASS = torch.Tensor
_NATIVE_OP_OVERLOAD = torch._ops.OpOverload
_NATIVE_OP_PACKET = torch._ops.OpOverloadPacket
_RESOLVE_PACKET = torch._C._jit_resolve_packet
_OPERATOR_HOOKS = (
    "__new__",
    "__init__",
    "__getattribute__",
    "__getattr__",
    "__setattr__",
    "__call__",
    "__eq__",
)
# ``torch.ops``, its namespaces and packets: an attribute lookup on one
# resolves the next (an overload's attributes are plain).
_TORCH_OPS_LOOKUP_TYPES = (torch._ops._Ops, torch._ops._OpNamespace, _NATIVE_OP_PACKET)
# The values such lookups yield. Their lookups, calls and equality run no user
# protocol while _registry_unpatched holds.
_TORCH_OPS_VALUE_TYPES = (*_TORCH_OPS_LOOKUP_TYPES, _NATIVE_OP_OVERLOAD)
# Each of them with the Python hooks it had at import (None where it has none).
_NATIVE_OPERATOR_HOOKS = tuple(
    (kind, tuple(getattr_static(kind, hook, None) for hook in _OPERATOR_HOOKS))
    for kind in _TORCH_OPS_VALUE_TYPES
)
# The pybind11 function record type native operator entries (like every
# pybind11 builtin) are bound to, and the dispatcher record torch.library
# operators dispatch through (torch 2.14+).
_PYBIND_RECORD = type(cast("Any", torch.ops.aten.clone.default._op).__self__)
_PYOBJ_DISPATCHER = getattr(torch._ops, "_PyObjectDispatcher", None)
_HEAP_TYPE_FLAG = 1 << 9  # Py_TPFLAGS_HEAPTYPE: every class Python code defines
_NO_ATTRIBUTE = object()
_KNOWN_HOST_CONSTRUCTORS = (
    abs,
    all,
    any,
    bool,
    complex,
    dict,
    divmod,
    float,
    frozenset,
    len,
    list,
    min,
    max,
    int,
    pow,
    range,
    repr,
    round,
    set,
    sorted,
    str,
    sum,
    tuple,
    torch.device,
    torch.finfo,
    torch.iinfo,
    ConstExpr,
    *_BUILTIN_TUNABLE_FRAGMENTS,
)
# torch's assertion helpers only raise or record a runtime assert on sizes.
_KNOWN_HOST_ASSERTIONS = (torch._check, torch._check_is_size)
_KNOWN_HOST_SPLITS = (torch.split, torch.Tensor.split)
_BROADCAST_TENSORS = torch.broadcast_tensors
_KNOWN_HOST_INT_METHODS = (int.bit_length, int.bit_count)
try:
    import triton as _host_triton
except ImportError:
    _KNOWN_HOST_SIZE_HELPERS = (cdiv, next_power_of_2)
else:
    _KNOWN_HOST_SIZE_HELPERS = (
        cdiv,
        next_power_of_2,
        _host_triton.cdiv,
        _host_triton.next_power_of_2,
    )


def _is_known_host_call(
    fn: object, args: Sequence[object], kwargs: dict[str, object]
) -> bool:
    """Recognize pure Python builtins and native effects the tracker can see."""
    if (
        any(fn is builtin for builtin in (len, bool, list, tuple))
        and len(args) == 1
        and not kwargs
    ):
        value = args[0]
        containers = (list, tuple, dict, set, frozenset, range, torch.Size)
        original = (
            CompileEnvironment.current().container_identity(value)
            if CompileEnvironment.has_current()
            else value
        )
        if any(type(value) is kind for kind in containers) and any(
            type(original) is kind for kind in containers
        ):
            # Native outer iteration/length/truth cannot invoke the elements'
            # protocols. A list containing a record is still a native list.
            return True
    if not _is_known_host_value((args, kwargs)):
        return False
    if any(fn is builtin for builtin in _KNOWN_HOST_CONSTRUCTORS):
        return True
    from .. import runtime

    if fn is runtime.get_num_sm or any(
        fn is helper for helper in (*_KNOWN_HOST_SIZE_HELPERS, *_KNOWN_HOST_ASSERTIONS)
    ):
        # Size arithmetic, assertions and the device's SM count reach no tensor.
        return True
    if any(fn is split for split in _KNOWN_HOST_SPLITS):
        return bool(args) and type(args[0]) is FakeTensor
    if fn is _BROADCAST_TENSORS:
        # The Python wrapper delegates to the native view operation.
        return not kwargs and all(type(arg) is FakeTensor for arg in args)
    if type(fn) is _NATIVE_OP_PACKET or type(fn) is _NATIVE_OP_OVERLOAD:
        # An operator reaches only its arguments, whose sizes, strides, offsets
        # and storages the tracker compares before and after the call, as for
        # a native Tensor method; a registered effect reaches beyond them. The
        # kernels registered for it (Python ones from torch.library too) are
        # trusted to honor its schema, as functionalization and torch.compile
        # trust them.
        # A module attribute can hold an operator, so the registry hooks are
        # checked here too, not only on torch.ops lookups.
        if (
            _get_effect is None
            or not _registry_unpatched(fn)
            or not _dispatches_natively(fn)
        ):
            return False
        # A torch mode's Python runs inside the call and may restride tensors
        # it does not take (or answer a call no schema matches). Modes change
        # between calls with the same arguments, so the binding's cache key
        # records this answer.
        if CompileEnvironment.has_current():
            CompileEnvironment.current().torch_mode_sensitive = True
        if not host_modes_trusted():
            return False
        if type(fn) is _NATIVE_OP_OVERLOAD:
            # The effect key from the schema (torch's C++ object), and the
            # instance's name must agree with it.
            overload = cast("OpOverload", fn)
            schema = overload._schema
            key = _effect_key(schema.name, schema.overload_name)
            return overload._name == key and _get_effect(key) is None
        # A packet's dispatcher entry picks the overload by the same schema
        # matching; effects are registered by overload name.
        name = cast("OpOverloadPacket", fn)._qualified_op_name
        resolved = _RESOLVE_PACKET(name, *args, **kwargs)
        return _get_effect(_effect_key(name, resolved)) is None
    if type(fn) is types.MethodType:
        return fn.__func__ is _KNOWN_HOST_SPLITS[1] and type(fn.__self__) is FakeTensor
    if type(fn) is types.MethodDescriptorType:
        if any(fn is method for method in _KNOWN_HOST_INT_METHODS):
            return bool(args) and type(args[0]) is int
        return (
            bool(args)
            and type(args[0]) is FakeTensor
            and getattr(torch.Tensor, fn.__name__, None) is fn
        )
    if type(fn) is not types.BuiltinFunctionType:
        return False
    receiver = fn.__self__
    if type(receiver) is int:
        # Both sides are native builtin methods: equality cannot invoke a
        # user protocol, unlike comparing an arbitrary callable by name.
        return any(fn == method.__get__(receiver) for method in _KNOWN_HOST_INT_METHODS)
    if type(receiver) is FakeTensor:
        return (
            type(getattr(torch.Tensor, fn.__name__, None)) is types.MethodDescriptorType
        )
    if fn.__module__ == "math" and getattr(math, fn.__name__, None) is fn:
        return True
    if receiver is not None and receiver is not torch._C:
        return False
    return (
        getattr(torch._C._VariableFunctions, fn.__name__, None) is fn
        or getattr(torch._C, fn.__name__, None) is fn
    )


def _registry_unpatched(value: object) -> bool:
    """Whether every ``torch.ops`` class keeps the Python hooks it had at import
    and ``value`` has no instance ``__getattr__``.

    A lookup on one registry class constructs the next (namespace, packet,
    overload), so all of them count. This guards the objects host code holds;
    torch's registry code behind those hooks is trusted like any other torch
    call.
    """
    return "__getattr__" not in vars(value) and all(
        getattr_static(kind, hook, None) is original
        for kind, hooks in _NATIVE_OPERATOR_HOOKS
        for hook, original in zip(_OPERATOR_HOOKS, hooks, strict=True)
    )


def _dispatches_natively(op: OpOverload | OpOverloadPacket) -> bool:
    """Whether calling a packet or overload enters torch's dispatcher for that
    operator, by the links torch keeps: a packet's entry is a pybind11 builtin
    named after the operator, with its namespace's module; an overload's is its
    own C++ dispatch handle (a pybind11 builtin, kept apart from the entry
    since torch 2.14; before, nothing links an overload to its entry, so its
    calls stay opaque), or, for a torch.library operator, the callable of its
    PyObject dispatcher record, an instance of a static (not heap) torch._C
    type, which no Python class can be. Swapping in another operator's native
    entries everywhere torch links them is not detected."""
    target = op._op
    if type(op) is _NATIVE_OP_PACKET:
        namespace, _, name = cast("OpOverloadPacket", op)._qualified_op_name.partition(
            "::"
        )
        return (
            _is_pybind_builtin(target)
            and target.__name__ == name
            and target.__module__ == f"torch._ops.{namespace}"
        )
    # Before torch 2.14 nothing links an overload to its entry: opaque there.
    handle = getattr(op, "_cpp_dispatch_handle", None)
    if not _is_pybind_builtin(handle):
        return False
    if target is handle:
        return True
    dispatcher = op._pyobj_dispatcher
    kind = type(target)
    return (
        dispatcher is not None
        and type(dispatcher) is _PYOBJ_DISPATCHER
        and target is dispatcher.dispatch
        and f"{kind.__module__}.{kind.__qualname__}" == "torch._C._PyObjectDispatchFunc"
        and not kind.__flags__ & _HEAP_TYPE_FLAG
    )


def _effect_key(qualified_name: str, overload_name: str) -> str:
    """The name torch registers an overload's effect under."""
    if overload_name in ("", "default"):
        return qualified_name
    return f"{qualified_name}.{overload_name}"


def _is_pybind_builtin(value: object) -> bool:
    return (
        type(value) is types.BuiltinFunctionType
        and type(cast("Any", value).__self__) is _PYBIND_RECORD
    )


def _is_native_operator_lookup(value: object, attr: str) -> bool:
    """Whether ``value.attr`` is a stock ``torch.ops`` registry lookup: it
    resolves (and caches) a registered operator and runs none of its kernels."""
    # Without a class attribute of that name (descriptors come before the
    # instance dict), the lookup reads the cached entry or runs the class's
    # import-time __getattr__.
    kind = type(value)
    return (
        any(kind is native for native in _TORCH_OPS_LOOKUP_TYPES)
        and _registry_unpatched(value)
        and getattr_static(kind, attr, _NO_ATTRIBUTE) is _NO_ATTRIBUTE
    )


@contextlib.contextmanager
def _track_host_storage_effects(inputs: object, origin: Origin) -> Iterator[None]:
    """Guard existing storage proofs around host protocols and operators."""
    if CompileEnvironment.has_current() and origin.is_host():
        with CompileEnvironment.current().track_runtime_layout_mutations(
            inputs, opaque=not _is_known_host_value(inputs)
        ):
            yield
    else:
        yield


def _is_known_host_format_value(value: TypeInfo) -> bool:
    """Prove formatting cannot invoke user-defined conversion protocols."""
    if type(value) is StringType:
        return True
    if isinstance(value, (LiteralType, NumericType, TensorType)):
        return _is_known_host_value(value.proxy())
    if type(value) not in (SequenceType, DictType, SliceType):
        # ClassType's proxy is a dictionary of fields, but the runtime object
        # can have its own __format__, __str__ or __repr__ implementation.
        return False
    assert isinstance(value, CollectionType)
    if not value.contents_exact:
        return False
    if value._original_identity is not None and not _is_known_host_value(
        value._original_identity.value
    ):
        return False
    elements = value.element_types
    if isinstance(elements, dict):
        children = elements.values()
    elif isinstance(elements, slice):
        children = (elements.start, elements.stop, elements.step)
    else:
        children = elements
    return all(_is_known_host_format_value(child) for child in children)


def _has_untraced_host_protocol(value: TypeInfo, *, nested: bool = True) -> bool:
    """A structural proxy cannot stand in for a record's Python methods."""
    if not isinstance(value, CollectionType):
        return False
    if type(value) not in (SequenceType, DictType, SliceType):
        return True
    identity = value._original_identity
    if (
        identity is not None
        and identity.value is not None
        and not any(
            type(identity.value) is kind
            for kind in (list, tuple, dict, slice, torch.Size)
        )
    ):
        return True
    # An uncertain builtin collection is not a known structural record. Its
    # existing projection checks decide whether it can be read on the device;
    # preserve their error contract instead of classifying it as a custom hook.
    if not nested:
        return False
    elements = value.element_types
    if isinstance(elements, dict):
        children = elements.values()
    elif isinstance(elements, slice):
        children = (elements.start, elements.stop, elements.step)
    else:
        children = elements
    return any(_has_untraced_host_protocol(child) for child in children)


def _reject_untraced_host_protocol(operation: str | None = None) -> NoReturn:
    context = f" ({operation})" if operation is not None else ""
    raise exc.TypeInferenceError(
        f"Host operations with custom record or container protocols are unsupported{context} "
        "because tracing their structural proxies cannot track tensor mutations; "
        "pass declared fields explicitly"
    )


def _native_record_length(value: TypeInfo, *, truth: bool) -> int | None:
    """Preserve the native tuple protocols of ordinary namedtuple records."""
    if type(value) is not ClassType or value._original_identity is None:
        return None
    original = value._original_identity.value
    if (
        isinstance(original, tuple)
        and getattr_static(type(original), "__len__", None) is tuple.__len__
        and (not truth or getattr_static(type(original), "__bool__", None) is None)
    ):
        return tuple.__len__(original)
    return None


def _native_record_call(
    fn: object, args: tuple[TypeInfo, ...], kwargs: dict[str, TypeInfo], origin: Origin
) -> TypeInfo | None:
    if not args or kwargs or type(args[0]) is not ClassType:
        return None
    value = args[0]
    if value._original_identity is None:
        return None
    original = value._original_identity.value
    kind = type(original)
    if fn is type and len(args) == 1:
        return CallableType(origin, kind)
    if any(fn is constructor for constructor in (tuple, list)) and len(args) == 1:
        if (
            _native_record_length(value, truth=False) is not None
            and getattr_static(kind, "__iter__", None) is tuple.__iter__
            and value.contents_exact
        ):
            assert isinstance(original, tuple)
            items = tuple(tuple.__iter__(original))
            return TypeInfo.from_example(items if fn is tuple else list(items), origin)
        return None
    # Ordinary attribute lookup is needed even for isinstance: Python can
    # consult an object's custom __class__ when the concrete type differs.
    if (
        getattr_static(kind, "__getattribute__", None) is not object.__getattribute__
        or getattr_static(kind, "__getattr__", None) is not None
        or getattr_static(kind, "__class__", None) is not object.__dict__["__class__"]
    ):
        return None
    if fn is isinstance and len(args) == 2 and isinstance(args[1], LiteralType):
        classes = args[1].value
        if type(classes) is type:
            return LiteralType(origin, isinstance(original, classes))
    if (
        fn is hasattr
        and len(args) == 2
        and isinstance(args[1], LiteralType)
        and type(args[1].value) is str
        and args[1].value in value.element_types
    ):
        descriptor = getattr_static(kind, args[1].value, None)
        missing_descriptor = object()
        if (
            descriptor is None
            or type(descriptor) is types.MemberDescriptorType
            or getattr_static(type(descriptor), "__get__", missing_descriptor)
            is missing_descriptor
        ):
            # Declared fields were already read to construct this structural
            # proxy. Arbitrary missing attributes have no such dispatch guard.
            # Ordinary class defaults are values, not attribute lookup hooks.
            return LiteralType(origin, True)
    return None


def _guard_host_membership_protocol(left: TypeInfo, right: TypeInfo) -> None:
    """Membership may invoke container hooks or equality on its elements."""
    native_tuple_length = None
    if _has_untraced_host_protocol(right, nested=False):
        native_tuple_length = _native_record_length(right, truth=False)
        if native_tuple_length is None:
            _reject_untraced_host_protocol()
        assert isinstance(right, ClassType) and right._original_identity is not None
        original = right._original_identity.value
        assert isinstance(original, tuple)
        if (
            getattr_static(type(original), "__contains__", None)
            is not tuple.__contains__
            or not right.contents_exact
            or not all(_is_known_host_value(item) for item in tuple.__iter__(original))
        ):
            _reject_untraced_host_protocol()
    # Empty native sequences do not compare the query. Dictionary membership
    # still hashes it, even when empty; dictionary values are never compared.
    if native_tuple_length == 0 or (
        type(right) is SequenceType and right.contents_exact and not right.element_types
    ):
        return
    if _has_untraced_host_protocol(left) or (
        isinstance(right, SequenceType) and _has_untraced_host_protocol(right)
    ):
        _reject_untraced_host_protocol()


def _register_host_operator_allocation(inputs: object, result: object) -> None:
    """Native operators require exact arguments, without user flatten hooks."""
    if not _is_known_host_value(inputs):
        return
    tensors: list[FakeTensor] = []

    def collect(value: object) -> None:
        if type(value) is FakeTensor:
            tensors.append(value)
        elif type(value) is dict:
            for key, item in value.items():
                collect(key)
                collect(item)
        elif type(value) in (tuple, list, set, frozenset, torch.Size):
            for item in cast("Iterable[object]", value):
                collect(item)
        elif type(value) is slice:
            collect((value.start, value.stop, value.step))

    collect(inputs)
    CompileEnvironment.current().register_host_tensor_allocation(tensors, result)


@functools.cache
def _non_out_schemas(name: str) -> tuple[torch.FunctionSchema, ...]:
    return tuple(
        schema
        for schema in torch._C._jit_get_schemas_for_operator(f"aten::{name}")
        if not any(argument.is_out for argument in schema.arguments)
    )


@functools.cache
def _native_schema_allocates(name: str) -> bool:
    # Exclude conditional-copy/view schemas even when their traced result copied.
    schemas = _non_out_schemas(name)
    return bool(schemas) and all(
        result.alias_info is None for schema in schemas for result in schema.returns
    )


def _tensor_updates_only_self(fn: object) -> bool:
    """A native update whose other operands are read without escaping."""
    if type(fn) is not types.MethodDescriptorType:
        return False
    name = fn.__name__
    # set_ writes only self in the schema but can install the source
    # operand's storage. Later writes would then reach that operand.
    if name == "set_" or getattr(_NATIVE_TENSOR_CLASS, name, None) is not fn:
        return False
    schemas = _non_out_schemas(name)
    return bool(schemas) and all(
        schema.arguments
        and (receiver := schema.arguments[0].alias_info) is not None
        and receiver.is_write
        and all(arg.alias_info is None for arg in schema.arguments[1:])
        for schema in schemas
    )


def _tensor_call_reads(fn: object, *, result_read: bool) -> bool:
    """A native call without out= that cannot mutate or expose its inputs.

    If only the result's value is used, views and conditional copies are
    safe too. Otherwise every possible overload must return fresh storage.
    """
    if fn is abs:
        return True
    if type(fn) is _NATIVE_OP_OVERLOAD:
        op = cast("OpOverload", fn)
        if not _registry_unpatched(op) or not _dispatches_natively(op):
            return False
        schemas = (op._schema,)
    else:
        if type(fn) is types.BuiltinFunctionType:
            if getattr(torch._C._VariableFunctions, fn.__name__, None) is not fn:
                return False
        elif type(fn) is types.MethodDescriptorType:
            if getattr(_NATIVE_TENSOR_CLASS, fn.__name__, None) is not fn:
                return False
            if result_read and fn.__name__ in HOST_DTYPE_CASTS:
                return True
        else:
            return False
        schemas = _non_out_schemas(fn.__name__)
    return bool(schemas) and all(
        not schema.is_mutable
        and (result_read or all(r.alias_info is None for r in schema.returns))
        for schema in schemas
    )


def _held_symbols(
    value: object,
    holders: tuple[type, ...] = (torch.Tensor, *proxy_tensor.py_sym_types),
) -> set[sympy.Symbol]:
    """The symbols of the tensors and the symbolic numbers that ``value``
    holds (of the ``holders`` among them): itself, in a container that
    ``tree_leaves`` opens (a ``torch.Size`` is one) or in a dataclass, which
    it leaves closed and which a value of a kernel can be."""
    held: set[sympy.Symbol] = set()
    for leaf in tree_leaves(value):
        if isinstance(leaf, holders):
            held |= free_symbols(leaf)
        elif dataclasses.is_dataclass(leaf) and not isinstance(leaf, type):
            fields = dataclasses.fields(leaf)
            held |= _held_symbols(
                [getattr(leaf, field.name) for field in fields], holders
            )
    return held


def host_tensor_stride(
    tensor: torch.Tensor,
    origin: Origin | None,
    source: Source | None,
    dim: int | None = None,
) -> int | torch.SymInt | tuple[int | torch.SymInt, ...]:
    host = HostFunction.current()
    env = CompileEnvironment.current()

    def symbolic(value: int | torch.SymInt, axis: int) -> int | torch.SymInt:
        known = env.known_stride(tensor, axis)
        if known is not None:
            # A stride that every call has stays the literal that type
            # propagation gave it (``stride_type``).
            return known
        result = (
            env.input_symint(
                value, TensorPropertySource(source, TensorProperty.STRIDE, axis)
            )
            if source is not None
            else env.cached_create_unbacked_symint(
                ("host_tensor_stride", id(tensor), axis), env.size_hint(value)
            )
        )
        # A host helper can run before the first grid, when the locals
        # (including its result) have not yet been given host names.
        if origin is not None and isinstance(result, torch.SymInt):
            host.expr_to_origin[result._sympy_()] = SymbolOrigin(
                TensorStrideOrigin(origin, axis), fake_value=tensor
            )
        return result

    if dim is None:
        return tuple(
            symbolic(value, axis) for axis, value in enumerate(tensor.stride())
        )
    value = tensor.stride(dim)
    return symbolic(value, dim % tensor.ndim)


_HELPER_METADATA = frozenset(
    {"stride", "size", "numel", "storage_offset", "shape", "ndim"}
)


@functools.lru_cache(maxsize=256)
def _helper_body(code: types.CodeType) -> tuple[ast.AST, ...]:
    """Inspect the code we call, without following user __wrapped__ attributes."""
    try:
        tree = ast.parse(dedent(getsource(code)))
    except (OSError, TypeError, SyntaxError):
        return ()
    if code.co_name == "<lambda>":
        lambdas = [node for node in ast.walk(tree) if isinstance(node, ast.Lambda)]
        return (lambdas[0].body,) if len(lambdas) == 1 else ()
    match tree.body:
        case [ast.FunctionDef(name=name, body=body)] if name == code.co_name:
            return tuple(body)
    return ()


def _torch_global(
    fn: types.FunctionType, local_names: set[str], node: ast.expr
) -> object:
    """Resolve a global or a torch attribute without invoking user code."""
    if isinstance(node, ast.Name) and node.id not in local_names:
        return fn.__globals__.get(node.id, fn.__builtins__.get(node.id))
    if isinstance(node, ast.Attribute):
        owner = _torch_global(fn, local_names, node.value)
        if (
            owner is torch
            or owner is _NATIVE_TENSOR_CLASS
            or any(type(owner) is cls for cls in _TORCH_OPS_LOOKUP_TYPES)
        ):
            return getattr_static(owner, node.attr, None)
    return None


def _is_metadata_arithmetic(fn: types.FunctionType, *, sizes: bool = False) -> bool:
    """Allow arithmetic on known operands and direct metadata reads.

    Check each callee separately. Passing a stride to an unknown call can
    expose its type even in a helper that also calls native tensor methods.
    """
    code = fn.__code__
    body = _helper_body(code)
    if (
        not body
        or type(fn.__globals__) is not dict
        or type(fn.__builtins__) is not dict
    ):
        return False

    local_names = {*code.co_varnames, *code.co_freevars}

    def dimension(node: ast.expr) -> bool:
        if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.USub):
            node = node.operand
        return isinstance(node, ast.Constant) and type(node.value) is int

    def arithmetic(node: ast.AST) -> bool:
        match node:
            case ast.Constant(value=value):
                return type(value) in (int, float, bool)
            case ast.Name(id=name):
                return name in local_names
            case ast.Subscript(value=value, slice=index):
                return arithmetic(value) and dimension(index)
            case ast.Attribute(value=value, attr="nbytes") if sizes:
                return arithmetic(value)
            case ast.Attribute(value=value, attr="shape" | "ndim"):
                return arithmetic(value)
            case ast.Call(func=func, args=args, keywords=keywords):
                callee = _torch_global(fn, local_names, func)
                if sizes:
                    if callee is min or callee is max:
                        return (
                            isinstance(func, ast.Name)
                            and func.id == callee.__name__
                            and len(args) >= 2
                            and not keywords
                            and all(map(arithmetic, args))
                        )
                    if isinstance(func, ast.Name) and (
                        (func.id == "len" and callee is len)
                        or (func.id == "int" and callee is int)
                    ):
                        return not keywords and len(args) == 1 and arithmetic(args[0])
                    if callee is getattr:
                        return (
                            len(args) == 2
                            and not keywords
                            and arithmetic(args[0])
                            and isinstance(args[1], ast.Constant)
                            and args[1].value in SHAPE_ATTRIBUTES
                        )
                    if any(callee is op for op in _SHAPE_FUNCTIONS):
                        return all(map(arithmetic, args)) and all(
                            arithmetic(kw.value) for kw in keywords
                        )
                if any(callee is op for op in (min, max, abs, sum)):
                    return not keywords and all(map(arithmetic, args))
                if args and any(callee is read for read in _STRIDE_READS):
                    receiver, *dims = args
                elif isinstance(func, ast.Attribute) and (
                    func.attr in _HELPER_METADATA
                    or (sizes and func.attr in SHAPE_ATTRIBUTES)
                ):
                    receiver, dims = func.value, args
                else:
                    return False
                return (
                    arithmetic(receiver)
                    and all(map(dimension, dims))
                    and all(kw.arg == "dim" and dimension(kw.value) for kw in keywords)
                )
            case ast.Assign(targets=[ast.Name()], value=value):
                return arithmetic(value)
            case ast.Expr(value=ast.Constant(value=str())):
                return True  # docstring
            case ast.Return(value=ast.expr() as value):
                return arithmetic(value)
            case ast.Compare() | ast.If() | ast.IfExp() | ast.BoolOp() if sizes:
                return False
            case ast.Compare(ops=ops) if any(
                isinstance(op, (ast.Is, ast.IsNot, ast.In, ast.NotIn)) for op in ops
            ):
                return False
            case (
                ast.BinOp()
                | ast.UnaryOp()
                | ast.BoolOp()
                | ast.Compare()
                | ast.If()
                | ast.IfExp()
            ):
                return all(
                    arithmetic(child)
                    for child in ast.iter_child_nodes(node)
                    if isinstance(child, (ast.expr, ast.stmt))
                )
            case _:
                return False

    return all(map(arithmetic, body))


_STRIDE_READS = (
    torch._C.TensorBase.__dict__["stride"],
    torch.ops.aten.stride,
    torch.ops.aten.stride.default,
    torch.ops.aten.stride.int,
    torch.ops.aten.sym_stride,
    torch.ops.aten.sym_stride.default,
    torch.ops.aten.sym_stride.int,
)


_OFFSET_READS = (
    torch._C.TensorBase.__dict__["storage_offset"],
    torch.ops.aten.storage_offset,
    torch.ops.aten.storage_offset.default,
    torch.ops.aten.sym_storage_offset,
    torch.ops.aten.sym_storage_offset.default,
)


def storage_offset_receiver(
    func: object, args: Sequence[_T], kwargs: dict[str, _T] | dict[str | int, _T]
) -> _T | None:
    # aten.storage_offset calls a concrete-only C++ accessor, which fails
    # even on a scalar once its offset is symbolic. Trace all spellings
    # with the tensor method, which also accepts a symbolic layout.
    if any(func is read for read in _OFFSET_READS):
        if len(args) == 1 and not kwargs:
            return args[0]
        if (
            not args
            and kwargs.keys() == {"self"}
            and func is not torch.Tensor.storage_offset
        ):
            return kwargs["self"]
    return None


# The concrete ATen overloads would specialize a live length to its hint,
# including in other reads that share the same symbol.
_SYMBOLIC_SHAPE_OPS: dict[Callable[..., Any], Callable[..., Any]] = {
    torch.ops.aten.size: torch.ops.aten.sym_size,
    torch.ops.aten.size.default: torch.ops.aten.sym_size.default,
    torch.ops.aten.size.int: torch.ops.aten.sym_size.int,
    torch.ops.aten.numel: torch.ops.aten.sym_numel,
    torch.ops.aten.numel.default: torch.ops.aten.sym_numel.default,
}
_SHAPE_FUNCTIONS = frozenset(
    {
        torch.numel,
        torch.Tensor.size,
        torch.Tensor.numel,
        torch.Tensor.nelement,
        torch.Tensor.__len__,
        *_SYMBOLIC_SHAPE_OPS,
        *_SYMBOLIC_SHAPE_OPS.values(),
    }
)


class LogicalShapeReads(TorchFunctionMode):
    """Catch size queries inside a device helper or through an unbound op.

    Only substitute the receiver for metadata reads. Tensor operations
    inside the very same call must still see the physical backing.
    """

    def __init__(self, fn: Callable[..., object]) -> None:
        super().__init__()
        self.fn = fn

    @functools.cached_property
    def _symbolic(self) -> bool:
        # Arbitrary Python can concretize a length (including implicitly
        # via len), which would specialize every use of the same symbol.
        return any(self.fn is op for op in _SHAPE_FUNCTIONS) or (
            type(self.fn) is types.FunctionType
            and _is_metadata_arithmetic(self.fn, sizes=True)
        )

    def shape_function(self, *, scan: bool = False) -> Callable[..., object]:
        """Keep simple len and int arithmetic symbolic in the helper's scope."""
        fn = self.fn
        if (
            type(fn) is types.FunctionType
            and not {"len", "int", "min", "max"}.isdisjoint(fn.__code__.co_names)
            and (scan or CompileEnvironment.current().logical_widths)
            and self._symbolic
        ):
            # len and int insist on concrete Python integers. A helper
            # consisting of metadata arithmetic can use the same symbolic
            # reads as the kernel. Keep the helper's own globals intact.
            scope = fn.__globals__.copy()
            if scope.get("len", fn.__builtins__.get("len")) is len:
                scope["len"] = functools.partial(_logical_len, scan=scan)
            if scope.get("int", fn.__builtins__.get("int")) is int:
                scope["int"] = functools.partial(_logical_int, scan=scan)
            if not scan:
                # The scan's private ShapeEnv can split cases at a
                # comparison. A device-selected width must stay symbolic.
                for op in (min, max):
                    name = op.__name__
                    if scope.get(name, fn.__builtins__.get(name)) is op:
                        scope[name] = functools.partial(_logical_extreme, op)
            local = types.FunctionType(
                fn.__code__, scope, fn.__name__, fn.__defaults__, fn.__closure__
            )
            local.__kwdefaults__ = fn.__kwdefaults__
            return local
        return fn

    def __call__(self, /, *args: object, **kwargs: object) -> object:
        fn = self.shape_function()
        with self:
            return fn(*args, **kwargs)

    def __torch_function__(
        self,
        func: Callable[..., Any],
        types: tuple[type, ...],
        args: tuple[Any, ...] = (),
        kwargs: dict[str, Any] | None = None,
    ) -> object:
        kwargs = kwargs or {}
        descriptor = getattr(func, "__self__", None)
        if (
            func in _SHAPE_FUNCTIONS
            or descriptor is torch.Tensor.shape
            or descriptor is torch.Tensor.nbytes
        ):
            key = "input" if func is torch.numel else "self"
            value = args[0] if args else kwargs.get(key)
            tensor = tensor_for_shape_read(value)
            if (
                tensor is not value
                and isinstance(tensor, torch.Tensor)
                and (all(isinstance(d, int) for d in tensor.shape) or self._symbolic)
            ):
                if descriptor is torch.Tensor.nbytes:
                    return tensor.numel() * tensor.element_size()
                func = _SYMBOLIC_SHAPE_OPS.get(func, func)
                if args:
                    args = (tensor, *args[1:])
                else:
                    kwargs = {**kwargs, key: tensor}
        return func(*args, **kwargs)


def _logical_len(value: Sized, *, scan: bool) -> int | torch.SymInt:
    if isinstance(value, torch.Tensor) and value.ndim:
        size = value.size(0)
        if scan or _live_size(size):
            return size
    return len(value)


def _live_size(value: object) -> bool:
    return (
        isinstance(value, torch.SymInt)
        and bool(widths := CompileEnvironment.current().logical_widths)
        and not value._sympy_().free_symbols.isdisjoint(widths)
    )


def _logical_int(value: SupportsInt, *, scan: bool) -> int | torch.SymInt:
    return (
        value
        if isinstance(value, torch.SymInt) and (scan or _live_size(value))
        else int(value)
    )


def _logical_extreme(op: Callable[..., object], *args: object) -> object:
    if any(map(_live_size, args)) and all(
        isinstance(arg, (int, torch.SymInt)) for arg in args
    ):
        return compute_symbolic_min_max(
            cast("tuple[int | torch.SymInt, ...]", args), op
        )
    return op(*args)


class _HelperTensorProperties(TorchFunctionMode):
    """Watch Python helpers' metadata reads, including lifted captures."""

    def __init__(
        self,
        env: CompileEnvironment,
        helper: types.FunctionType,
        args: list[object],
        kwargs: dict[str, object],
    ) -> None:
        super().__init__()
        self.env = env
        self.helper = helper
        self.args = args
        self.kwargs = kwargs
        self.strides = env.helper_stride_symbols
        self.read_offset = False
        self.layout_reads: list[sympy.Symbol] = []
        self.zero_tests: set[sympy.Symbol] = set()

    def compare(self, value: torch.SymInt, other: object) -> None:
        if not self.layout_reads or self.env.lifting_capture:
            return
        # A positive size's comparison with zero can fold before the
        # SymBool carries any record of its operand.
        if (
            type(other) is int
            and other == 0
            and value.node.shape_env is self.env.shape_env
            and isinstance(symbol := value.node.expr, sympy.Symbol)
            and symbol in self.layout_reads
        ):
            self.zero_tests.add(symbol)
            self.env.key_scalar_zero(value, offsets=True)
            return
        # Comparing two aliases can fold to a constant too, even after
        # a zero test of the very same read. Observe both operands first.
        self.use_number(value)
        if isinstance(other, torch.SymInt):
            self.use_number(other)

    def use_number(self, value: torch.SymInt) -> None:
        # A helper can both test a value and use it as an integer.
        if self.layout_reads and value.node.shape_env is self.env.shape_env:
            self.env.helper_layout_reads.update(
                _symint_free_symbols(value, original=True).intersection(
                    self.layout_reads
                )
            )

    def observe_layout(self, *values: object) -> None:
        self.env.key_scalar_zero(*values)
        for value in values:
            if isinstance(value, torch.SymInt):
                self.layout_reads.extend(_symint_free_symbols(value, original=True))

    def guard_layout(self, result: object) -> None:
        # A lone read used to return a flag needs the zero checks on
        # both paths, not equality of two positive values. In arithmetic
        # even a constant SymInt can be the difference of two aliases.
        if (
            len(self.layout_reads) == 1
            and self.layout_reads[0] in self.zero_tests
            and type(result) in (bool, int, torch.SymBool)
            # An argument carrying the same symbol can cancel the read
            # before any comparison sees it, as in m - n == 0.
            and self.layout_reads[0]
            not in _held_symbols((self.args, self.kwargs), proxy_tensor.py_sym_types)
        ):
            return
        self.env.helper_layout_reads.update(self.layout_reads)

    def check_truth(self, value: torch.SymBool) -> None:
        # Compound comparisons can leave no replacement for any single
        # symbol. A profiler can also suppress guards entirely.
        self.env.key_scalar_zero(value)
        if value.node.shape_env is not self.env.shape_env:
            return
        expr = value.node.expr
        if (
            isinstance(expr, (sympy.Eq, sympy.Ne, sympy.Gt, sympy.Le))
            and expr.rhs == 0
            or isinstance(expr, (sympy.Lt, sympy.Ge))
            and expr.rhs == 1
        ) and isinstance(expr.lhs, sympy.Symbol):
            # The zero key is sufficient, including for max(stride, 1).
            self.zero_tests.add(expr.lhs)
            return
        if self.layout_reads and not expr.free_symbols.isdisjoint(self.layout_reads):
            self.env.key_helper_layout_condition(expr)
        for symbol in self.strides.intersection(expr.free_symbols):
            self.env.specialize_helper_stride(symbol)

    @functools.cached_property
    def _symbolic_strides(self) -> bool:
        # Keep simple metadata arithmetic symbolic. An opaque Python use
        # can observe even type(stride) or f"{stride}", neither of which a
        # SymInt can intercept. Give it a guarded int. Inspect only helpers
        # that actually read a stride, looking through our own lift wrapper.
        fn = self.helper
        if fn.__globals__ is lift_closures.__globals__:
            fn = vars(fn).get("__wrapped__", fn)
        # Even an exact Tensor can shadow a method on the instance. Check
        # the descriptors without invoking them, including on defaults and
        # the original cells of a lifted closure.
        used = _HELPER_METADATA.intersection(fn.__code__.co_names)

        def known(value: object) -> bool:
            if type(value) is tuple:
                return all(known(item) for item in value)
            if type(value) is _NATIVE_TENSOR_CLASS or type(value) is FakeTensor:
                return all(
                    getattr_static(value, name, None)
                    is torch._C.TensorBase.__dict__[name]
                    for name in used
                )
            return any(
                type(value) is cls
                for cls in (torch.SymInt, int, float, bool, type(None))
            )

        return all(
            known(arg)
            for arg in (
                *self.args,
                *self.kwargs.values(),
                *(fn.__defaults__ or ()),
                *(fn.__kwdefaults__ or {}).values(),
                *(_read_cell(cell)[1] for cell in fn.__closure__ or ()),
            )
        ) and _is_metadata_arithmetic(fn)

    def stride_argument(self, value: object, *, index: bool = False) -> object:
        # A helper can pass its stride to another helper. The consumer
        # determines whether this is still arithmetic or needs an int.
        if (
            self.strides
            and isinstance(value, torch.SymInt)
            and value.node.shape_env is self.env.shape_env
            and (symbols := _symint_free_symbols(value))
            and symbols <= self.strides
            and (index or not self._symbolic_strides)
        ):
            for symbol in symbols:
                self.env.specialize_helper_stride(symbol)
            return self.env.size_hint(value)
        return value

    def __torch_function__(
        self,
        func: Callable[..., Any],
        types: tuple[type, ...],
        args: tuple[Any, ...] = (),
        kwargs: dict[str, Any] | None = None,
    ) -> object:
        kwargs = kwargs or {}
        if self.env.lifting_capture:
            return func(*args, **kwargs)
        tensor = storage_offset_receiver(func, args, kwargs)
        if (
            isinstance(tensor, torch.Tensor)
            and self.env.fake_mode.is_our_fake(tensor)
            and tensor.layout == torch.strided
        ):
            self.read_offset = True
            named = HostFunction.current().compiler_state.named_tensor(tensor)
            result = named.storage_offset()
        else:
            result = func(*args, **kwargs)
        reads_stride = any(func is read for read in _STRIDE_READS)
        # An empty shape or stride and a plain integer rank leave no
        # symbols to observe. Remember a direct read of a helper's cell
        # even when the helper receives no tensor arguments.
        if reads_stride or isinstance(result, (torch.Size, torch.SymInt, int, list)):
            receiver = args[0] if args else kwargs.get("self", kwargs.get("input"))
            if (
                isinstance(receiver, torch.Tensor)
                and not isinstance(receiver, Tile)
                and (source := self.env.input_sources.get(receiver)) is not None
            ):
                self.env.rank_checked_sources.add(source)
        if reads_stride:
            tensor = args[0] if args else kwargs["self"]
            dim = args[1] if len(args) > 1 else kwargs.get("dim")
            env = self.env
            if not env.fake_mode.is_our_fake(tensor) or tensor.layout != torch.strided:
                return result
            host = HostFunction.current()
            tensor = host.compiler_state.named_tensor(tensor)
            # Use the same independent stride as an explicit x.stride(i) in
            # the kernel. The fake can have a literal stride of one, or a
            # stride expressed in terms of an unrelated size.
            if (
                (dim is None or type(dim) is int)
                and (source := env.input_sources.get(tensor)) is not None
                and not env.tensor_has_runtime_layout(tensor)
            ):
                strides = host_tensor_stride(
                    tensor, host.tensor_to_origin.get(tensor), source, dim
                )
                values = strides if isinstance(strides, tuple) else (strides,)
                env.key_scalar_zero(*values)
                for value in values:
                    if isinstance(value, torch.SymInt) and isinstance(
                        symbol := _symint_expr(value), sympy.Symbol
                    ):
                        self.strides.add(symbol)
                if not isinstance(strides, tuple):
                    return self.stride_argument(strides)
                items = map(self.stride_argument, strides)
                return list(items) if isinstance(result, list) else tuple(items)
            env.key_helper_view_strides(tensor)
        elif isinstance(result, torch.SymInt):
            self.observe_layout(result)
        elif isinstance(result, torch.Size) or (
            type(result) is list
            and (
                func is torch.ops.aten.sym_size
                or func is torch.ops.aten.sym_size.default
            )
        ):
            # x.shape and x.size() return a Size, aten.sym_size a list.
            self.observe_layout(*result)
        return result


@contextlib.contextmanager
def helper_zero_guards(
    env: CompileEnvironment,
    helper: types.FunctionType,
    args: list[object],
    kwargs: dict[str, object],
    leaves: Sequence[object] | None = None,
) -> Iterator[tuple[list[object], dict[str, object], _HelperTensorProperties]]:
    # A Python helper can do scalar arithmetic on its arguments, including
    # sizes it reads from a tensor itself.
    if leaves is None:
        leaves = tree_leaves((args, kwargs))
    env.key_scalar_zero(*leaves)
    for leaf in leaves:
        if isinstance(leaf, torch.Tensor) and not isinstance(leaf, Tile):
            env.key_scalar_zero(*leaf.size())
            if (source := env.input_sources.get(leaf)) is not None:
                env.rank_checked_sources.add(source)

    with contextlib.ExitStack() as stack:
        reads = stack.enter_context(_HelperTensorProperties(env, helper, args, kwargs))
        # Even arithmetic can implicitly call __index__ (sequence * stride).
        # Install the check before the call, alongside the truth checks.
        # Preserve the type pass's refusal for every other symbol.
        original_index = torch.SymInt.__index__

        def index(value: torch.SymInt) -> int:
            reads.use_number(value)
            result = reads.stride_argument(value, index=True)
            return result if type(result) is int else original_index(value)

        stack.enter_context(replaced_in_this_thread(torch.SymInt, "__index__", index))
        if reads.strides:
            # A previous helper may have returned a stride inside a record.
            # Rebuild only containers with a converted leaf, once per object
            # even when several arguments share it.
            memo: dict[int, object] = {}

            def convert(arg: object) -> object:
                if id(arg) not in memo:
                    memo[id(arg)] = rebuild(arg)
                return memo[id(arg)]

            def changed(items: tuple[object, ...]) -> tuple[object, ...] | None:
                converted = tuple(map(convert, items))
                if any(
                    old is not new for old, new in zip(items, converted, strict=True)
                ):
                    return converted
                return None

            def rebuild(arg: object) -> object:
                if type(arg) is slice:
                    if parts := changed((arg.start, arg.stop, arg.step)):
                        return slice(*parts)
                elif type(arg) is dict:
                    if values := changed(tuple(arg.values())):
                        return dict(zip(arg, values, strict=True))
                elif type(arg) is list:
                    if values := changed(tuple(arg)):
                        return list(values)
                elif type(arg) is torch.Size:
                    if values := changed(tuple(arg)):
                        return torch.Size(cast("tuple[int, ...]", values))
                elif type(arg) is tuple:
                    return changed(arg) or arg
                elif isinstance(arg, tuple) and hasattr(type(arg), "_fields"):
                    if values := changed(tuple(tuple.__iter__(arg))):
                        return tuple.__new__(type(arg), values)
                elif dataclasses.is_dataclass(arg) and not isinstance(arg, type):
                    fields = dataclasses.fields(arg)
                    if values := changed(tuple(getattr(arg, f.name) for f in fields)):
                        # As in to_fake, preserve frozen and init=False fields
                        # without re-running the record's constructor.
                        result = object.__new__(type(arg))
                        for field, item in zip(fields, values, strict=True):
                            object.__setattr__(result, field.name, item)
                        return result
                else:
                    return reads.stride_argument(arg)
                return arg

            args = [convert(arg) for arg in args]
            kwargs = {k: convert(v) for k, v in kwargs.items()}
        # Lifting can discover aliases inside the call. Install the checks
        # before entering user contexts, and restore them in reverse order.
        for name in ("__eq__", "__ne__", "__gt__", "__le__", "__lt__", "__ge__"):
            method = getattr(torch.SymInt, name)
            stack.enter_context(
                replaced_in_this_thread(
                    torch.SymInt, name, checked_first(method, reads.compare)
                )
            )
        stack.enter_context(
            replaced_in_this_thread(
                torch.SymInt,
                "__int__",
                checked_first(torch.SymInt.__int__, reads.use_number),
            )
        )
        for name in ("__bool__", "__int__"):
            method = getattr(torch.SymBool, name)
            stack.enter_context(
                replaced_in_this_thread(
                    torch.SymBool, name, checked_first(method, reads.check_truth)
                )
            )
        yield args, kwargs, reads


# The ops that lay a tensor out by strides, or by steps, of the caller's.
_RESTRIDES = frozenset(
    {
        torch.ops.aten.as_strided,
        torch.ops.aten.as_strided_,
        torch.ops.aten.empty_strided,
        torch.ops.aten.new_empty_strided,
        torch.ops.aten.set_,
        torch.ops.aten.unfold,
    }
)


class _TensorWrites(TorchDispatchMode):
    """Collect actual mutable operands, including out= and Python wrappers, and the
    storages of the tensors that a call restrides."""

    def __init__(
        self, written: set[torch.Tensor], restrided: set[torch.UntypedStorage]
    ) -> None:
        super().__init__()
        self.written = written
        self.restrided = restrided

    def __torch_dispatch__(
        self,
        func: OpOverload,
        types: tuple[type, ...],
        args: tuple[Any, ...] = (),
        kwargs: dict[str, Any] | None = None,
    ) -> object:
        if func._schema.is_mutable:
            for index, arg in enumerate(func._schema.arguments):
                if arg.alias_info is not None and arg.alias_info.is_write:
                    value = (
                        args[index]
                        if index < len(args)
                        else (kwargs or {}).get(arg.name)
                    )
                    self.written.update(
                        v for v in tree_leaves(value) if isinstance(v, torch.Tensor)
                    )
        result = func(*args, **(kwargs or {}))
        if func.overloadpacket in _RESTRIDES and isinstance(result, torch.Tensor):
            self.restrided.add(result.untyped_storage())
        return result


class _TensorsReadAsNumbers(TorchDispatchMode):
    """Notes the tensors that PyTorch reads as numbers (``Tensor.item()``)
    while a call runs."""

    def __init__(self) -> None:
        super().__init__()
        self.tensors: list[torch.Tensor] = []

    def __torch_dispatch__(
        self,
        func: OpOverload,
        types: tuple[type, ...],
        args: tuple[Any, ...] = (),
        kwargs: dict[str, Any] | None = None,
    ) -> object:
        if func is torch.ops.aten._local_scalar_dense.default:
            self.tensors.append(args[0])
        return func(*args, **(kwargs or {}))


def _host_tensors(
    args: Sequence[TypeInfo], kwargs: dict[str, TypeInfo]
) -> list[torch.Tensor]:
    """The host tensors among a call's operands."""
    found: list[torch.Tensor] = []

    def note(operand: TypeInfo) -> None:
        if isinstance(operand, TensorType) and operand.origin.is_host():
            found.append(operand.fake_value)

    for operand in (*args, *kwargs.values()):
        operand.tree_map(note)
    return found


def _called_on_proxies(
    fn: Callable[..., object],
    proxy_args: Sequence[object],
    proxy_kwargs: dict[str, object],
    origin: Origin,
    name: Callable[[], str],
    host_tensors: Sequence[torch.Tensor] = (),
) -> object:
    """The result of ``fn`` on the proxies of a call's operands; ``name``
    gives the call's name for a refusal, and ``host_tensors`` are the host
    tensors among the operands of a device call.

    PyTorch reads a tensor that is passed where an operation takes a number
    with ``Tensor.item()``: the value of ``torch.full_like(x, y[0])``.  On a
    fake tensor that read makes a fresh unbacked symbol, which the operation
    consumes and no result holds.  PyTorch keeps it pending for the next
    traced graph to bind, and the first device loop that is traced
    afterwards fails for it (``PendingUnbackedSymbolNotFound``), whichever
    statement the read is in.  So the symbol is dropped here.  A host
    statement runs as it is written.  Device code has no such read, as it
    has no ``Tensor.item()``, and the call is refused at its statement.

    PyTorch also keeps the symbol on the tensor that it read
    (``FakeTensor.item_memo``), and hands it to the next call that reads
    the same tensor, which then makes no fresh symbol.  The fake mode's
    epoch ends every such memo, as PyTorch ends them where it discards the
    symbols of a trace, so a later read by a host statement is a fresh one.

    A device call is not judged by its symbols alone.  A host tensor that
    it reads as a number is refused whatever PyTorch kept or knows of that
    tensor: the memo of an earlier read, or the value of a tensor that it
    made from a number (``torch.tensor(2.5)``), which it reads without a
    symbol.  The read itself is seen (``_TensorsReadAsNumbers``).

    A fresh symbol that the result holds (``_held_symbols``) is a value
    that depends on a tensor's data: the size of ``torch.nonzero(y)`` or of
    ``torch.arange(y[2])``, or a number read otherwise than by
    ``Tensor.item()`` (``y[0].tolist()``).  No later graph binds it either,
    wherever its statement stands: the first node that is traced holds no
    symbol.  A host statement is refused by name (by the size of a tensor
    that it returns, where that holds the symbol), and so is a device call
    that returns such a number.  A device call that returns such a tensor
    is left to the refusal of its allocation
    (``ShapeSpecializingAllocation``).

    Left as it was: a device call that reads a tensor of its own statement
    whose value PyTorch knows
    (``torch.full_like(x[tile], torch.tensor(2.5))``)."""
    env = CompileEnvironment.current()
    if (
        origin.is_device()
        and (rounded := device_scalar_conversion(fn, proxy_args, proxy_kwargs))
        is not None
    ):
        return rounded
    pending = env.shape_env.pending_fresh_unbacked_symbols
    before = len(pending)
    reads = _TensorsReadAsNumbers() if host_tensors else None
    with (
        reads or contextlib.nullcontext(),
        _TensorWrites(env.host_written_tensors, env.restrided_storages)
        if origin.is_host()
        else contextlib.nullcontext(),
    ):
        if origin.is_device() and env.logical_factory_shapes:
            fn = LogicalShapeReads(fn)
        result = _CheckForIndexCalls.retry_call(fn, proxy_args, proxy_kwargs)
    read = set(pending[before:])
    held = read & _held_symbols(result) if read else set()
    if held and origin.is_host():
        tensors = [t for t in tree_leaves(result) if isinstance(t, torch.Tensor)]
        if read & _held_symbols([tensor.size() for tensor in tensors]):
            raise exc.DataDependentOutputShapeNotSupported(op_desc=f"{name()}()")
        raise exc.TypeInferenceError(
            f"{name()}() returns a value that depends on a tensor's data, which "
            "is not supported (Tensor.item() reads a tensor's element as a "
            "number)"
        )
    if held and not read & _held_symbols(result, (torch.Tensor,)):
        raise exc.NotAllowedOnDevice(f"{name()}()")
    dropped = bool(read) and not held
    if dropped:
        del pending[before:]
        env.fake_mode.epoch += 1
    if origin.is_device() and (
        dropped
        or (
            reads is not None
            and any(tensor is host for tensor in reads.tensors for host in host_tensors)
        )
    ):
        raise exc.NotAllowedOnDevice(
            f"{name()}() with a tensor where it takes a number (PyTorch reads "
            "the tensor with Tensor.item(); hl.full fills with a tensor's "
            "element)"
        )
    return result


# Native casts whose result can be the receiver at the same dtype.
HOST_DTYPE_CASTS = frozenset(
    {
        "float",
        "double",
        "half",
        "bfloat16",
        "bool",
        "byte",
        "char",
        "short",
        "int",
        "long",
        "cfloat",
        "cdouble",
        "to",
        "type_as",
    }
)


def _register_native_host_allocation(
    fn: object, args: list[object], kwargs: dict[str, object], result: object
) -> None:
    receiver = None
    if type(fn) is types.MethodDescriptorType:
        if getattr(torch.Tensor, fn.__name__, None) is not fn:
            return
        # Unbound Tensor methods receive their receiver as the first argument.
        receiver = args[0] if args else None
    elif type(fn) is types.BuiltinFunctionType:
        owner = fn.__self__
        if type(owner) is FakeTensor:
            descriptor = getattr(torch.Tensor, fn.__name__, None)
            if type(descriptor) is not types.MethodDescriptorType:
                return
            receiver = owner
        elif getattr(torch._C._VariableFunctions, fn.__name__, None) is not fn:
            return
    else:
        return
    if receiver is not None and type(receiver) is not FakeTensor:
        return
    if not _native_schema_allocates(fn.__name__):
        # These native casts can alias for an unchanged dtype. A changed dtype
        # necessarily allocates; it supplies no exact-layout or zero-fill fact.
        if not (
            type(receiver) is FakeTensor
            and type(result) is FakeTensor
            and receiver.dtype != result.dtype
            and fn.__name__ in HOST_DTYPE_CASTS
        ):
            return
    _register_host_operator_allocation((receiver, args, kwargs), result)


def _is_symbolic_numeric(value: object) -> bool:
    return isinstance(value, (torch.SymInt, torch.SymFloat, torch.SymBool)) and bool(
        value._sympy_().free_symbols
    )


def _is_discarded_host_result(origin: Origin) -> bool:
    nodes = ExtendedAST.current()
    return (
        origin.is_host()
        and len(nodes) > 1
        and isinstance(nodes[-2], ast.Expr)
        and nodes[-2].value is nodes[-1]
    )


def tile_spanned_by_slice(lower: object, upper: object) -> torch.SymInt | None:
    """The tile ``lower:upper`` spans when they are its ``begin`` and ``end``.

    Such a slice indexes what the tile does, with the tile's size; as a range
    its length would be a value only the device knows.
    """
    if not isinstance(lower, torch.SymInt) or not isinstance(upper, torch.SymInt):
        return None
    origins = HostFunction.current().expr_to_origin
    begin = origins.get(lower._sympy_())
    end = origins.get(upper._sympy_())
    if (
        begin is None
        or end is None
        or not isinstance(begin.origin, TileBeginOrigin)
        or not isinstance(end.origin, TileEndOrigin)
        or begin.origin.block_id != end.origin.block_id
    ):
        return None
    block_size = CompileEnvironment.current().block_sizes[begin.origin.block_id].var
    assert isinstance(block_size, torch.SymInt)
    return block_size


class TypeInfo:
    origin: Origin

    def __init__(self, origin: Origin) -> None:
        assert isinstance(origin, Origin)
        self.origin = origin

    @classmethod
    def from_example(cls, value: object, origin: Origin) -> TypeInfo:
        if isinstance(value, ConstExpr):
            # hl.constexpr(...) used inside a kernel body marks its argument as a
            # compile-time constant.  It is transparent to control flow and
            # arithmetic, so represent it by its wrapped value's type.  Without
            # this, ConstExpr (a NamedTuple, incl. subclasses like
            # ProcessGroupName) becomes a ClassType whose truth_value() is
            # bool(element_types) -- always True, since the wrapper always has its
            # single 'value' field -- so an `if hl.constexpr(cond):` ignores cond
            # and always takes the body.
            return cls.from_example(value.value, origin)
        if isinstance(value, torch.Tensor):
            # TODO(jansel): need to wrap this in a fake tensor
            # TODO(jansel): tensor subclass support
            return TensorType(origin, fake_value=value)
        if isinstance(value, torch.SymBool):
            return SymBoolType(origin, value)
        if isinstance(value, torch.SymInt):
            return SymIntType(origin, value)
        if isinstance(value, torch.SymFloat):
            return SymFloatType(origin, value)
        from ..language.distributed_ops import AsyncCopyDescriptor

        if isinstance(value, AsyncCopyDescriptor):
            return AsyncCopyDescriptorType(origin=origin, element_types={})
        if type(value) in (int, float, bool, type(None), range):
            return LiteralType(origin, value)
        if type(value) in (str, torch.dtype, torch.device):
            # TODO(jansel): track specializations
            return LiteralType(origin, value)
        if isinstance(value, types.ModuleType):
            return PythonModuleType(origin, value)
        if callable(value):
            # TODO(jansel): track specializations
            return CallableType(origin, value)
        if type(value) is list:
            # TODO(jansel): track specializations
            return SequenceType(
                origin,
                cls._unpack_example(enumerate(value), origin),
                original_value=value,
            )
        if type(value) is _GeneratorTuple:
            return GeneratorType(
                origin,
                tuple(cls._unpack_example(enumerate(value), origin)),
                value._identity,
            )
        if type(value) is tuple:
            # TODO(jansel): track specializations
            return SequenceType(
                origin,
                tuple(cls._unpack_example(enumerate(value), origin)),
                original_value=value,
            )
        if type(value) is torch.Size:
            return cls.from_example(tuple(value), origin)
        if type(value) is dict:
            # TODO(jansel): track specializations
            if not all(type(key) in (str, int) for key in value):
                raise exc.TypeInferenceError(
                    "Only int/string keys are supported in dict"
                )
            items: list[tuple[int | str, object]] = [*value.items()]
            return DictType(
                origin,
                dict(
                    zip(value.keys(), cls._unpack_example(items, origin), strict=False)
                ),
                original_value=value,
            )
        if isinstance(value, tuple) and hasattr(type(value), "__match_args__"):
            # namedtuple or torch.return_types structseq (e.g., sort, topk)
            # __match_args__ gives field names in positional order, so
            # unpacking `vals, idx = torch.sort(x)` assigns correct types.
            field_names = list(
                type(value).__match_args__  # pyrefly: ignore [missing-attribute]
            )
            return ClassType(
                origin,
                dict(
                    zip(
                        field_names,
                        cls._unpack_example(
                            [(name, getattr(value, name)) for name in field_names],
                            origin,
                            attributes=True,
                        ),
                        strict=False,
                    )
                ),
                original_value=value,
            )
        if isinstance(value, ConfigSpecFragment):
            return ConfigFragmentType(origin, value)
        if dataclasses.is_dataclass(value):
            keys = [field.name for field in dataclasses.fields(value)]
            return ClassType(
                origin,
                dict(
                    zip(
                        keys,
                        cls._unpack_example(
                            tuple((k, getattr(value, k)) for k in keys),
                            origin,
                            attributes=True,
                        ),
                        strict=False,
                    )
                ),
                original_value=value,
            )
        if isinstance(value, zip):
            # Handle zip objects by converting to tuple of tuples
            # This allows zip to work in list comprehensions
            zipped_tuples = tuple(tuple(items) for items in value)
            return cls.from_example(zipped_tuples, origin)
        if isinstance(
            value, (torch.cuda._CudaDeviceProperties, torch.xpu._XpuDeviceProperties)
        ):
            attrs = {}
            env = CompileEnvironment.current()

            compute_unit_literal = (
                "gpu_subslice_count"
                if torch.xpu.is_available()
                else "multi_processor_count"
            )

            # Only `multi_processor_count` attribute is supported for now
            # TODO(yf225): support other torch.cuda._CudaDeviceProperties attributes
            attr_origin = AttributeOrigin(origin, compute_unit_literal)
            # Create a symbolic integer that can be passed as kernel argument
            sym = env.create_unbacked_symint()
            HostFunction.current().expr_to_origin[sym._sympy_()] = SymbolOrigin(
                origin=attr_origin
            )
            attrs[compute_unit_literal] = SymIntType(attr_origin, sym)

            # pyrefly: ignore [bad-argument-type]
            return ClassType(origin, attrs)
        raise exc.UnsupportedPythonType(type(value).__name__)

    @staticmethod
    def _unpack_example(
        values: Sequence[tuple[int | str, object]] | enumerate[object],
        origin: Origin,
        *,
        attributes: bool = False,
    ) -> list[TypeInfo]:
        result = []
        for key, value in values:
            if attributes:
                assert isinstance(key, str)
                item_origin = AttributeOrigin(origin, key)
            else:
                item_origin = GetItemOrigin(origin, key)
            result.append(TypeInfo.from_example(value, item_origin))
        return result

    def __str__(self) -> str:
        return type(self).__name__

    def __repr__(self) -> str:
        return str(self)

    def debug_annotations(self, *, origins: bool) -> list[str]:
        return [f"{self!s} {self.origin!r}" if origins else str(self)]

    def merge(self, other: TypeInfo, var_name: str | None = None) -> TypeInfo:
        """Combine two types at a join point in control flow."""
        if isinstance(other, NoType) or self == other:
            return self
        raise exc.TypeInferenceError(
            f"Can't combine types from control flow: {self!s} and {other!s}"
        )

    def propagate_unary(self, op: ast.unaryop, origin: Origin) -> TypeInfo:
        raise exc.TypeInferenceError(f"{type(op).__name__} not supported on {self!s}")

    def propagate_call(
        self, args: tuple[TypeInfo, ...], kwargs: dict[str, TypeInfo], origin: Origin
    ) -> TypeInfo:
        raise exc.TypeInferenceError(f"Function calls are not supported on {self!s}")

    def propagate_attribute(self, attr: str, origin: AttributeOrigin) -> TypeInfo:
        raise exc.TypeInferenceError(f"Attributes are not supported on {self!s}")

    def propagate_setitem(
        self, key: TypeInfo, value: TypeInfo, origin: Origin
    ) -> TypeInfo:
        """Should return updated type of self after running `self[key] = value`"""
        raise exc.TypeInferenceError(
            f"Subscript assignment not supported with self={self!s} key={key!s} value={value!s}"
        )

    def propagate_getitem(self, key: TypeInfo, origin: Origin) -> TypeInfo:
        """Should return updated type of self after running `self[key] = value`"""
        raise exc.TypeInferenceError(
            f"Subscript not supported with self={self!s} key={key!s}"
        )

    def iterates_nothing(self) -> bool:
        """Whether a loop over a value of this type is known to take no
        step: its elements are all known, there are none, and the value
        cannot gain any (``hl.static_range(0)``, ``()``, ``range(0)``,
        ``x.shape[1:]`` of a 1-D ``x``).  Such a loop never reaches its
        body, and a comprehension over it never reaches its element.

        An empty list or dict is not such a value: a call that fills one in
        place runs on stand-ins when the kernel is typed, and the type keeps
        it empty (KNOWN_GAPS.md, container-changed-in-place).  The answer
        comes from the type without iterating the value."""
        return False

    def propagate_iter(self, origin: Origin) -> TypeInfo:
        try:
            values = self.unpack()
        except NotImplementedError:
            pass
        else:
            if not values:
                # The body of a loop is typed with the type of an element.
                # A sequence whose contents only the run knows may have
                # some, of a type that is not known here, and so may a list
                # or a dict that a call fills in place; a loop over a value
                # known to have none takes no step and is not typed with
                # this (``iterates_nothing``).
                if isinstance(self, CollectionType) and not self.contents_exact:
                    reason = "the type of its elements is not known"
                elif type(self) in (SequenceType, DictType):
                    reason = (
                        "it has no elements, but a call may add some in "
                        "place, which the compiler does not see (a loop over "
                        "an empty tuple, range or hl.static_range takes no "
                        "step)"
                    )
                else:
                    reason = "it has no elements"
                raise exc.TypeInferenceError(
                    f"Iteration over {self!s} is not supported: {reason}"
                )
            return functools.reduce(lambda x, y: x.merge(y), values)
        raise exc.TypeInferenceError(f"Iteration over {self!s} is not supported")

    def unpack(self) -> list[TypeInfo]:
        raise NotImplementedError

    def proxy(self) -> object:
        raise NotImplementedError

    def truth_value(self) -> bool:
        return len(self.unpack()) > 0

    def as_literal(self) -> object:
        raise NotImplementedError

    def is_literal(self) -> bool:
        try:
            self.as_literal()
        except NotImplementedError:
            return False
        return True

    def populate_symbol_origins(self, origin: Origin) -> None:
        pass

    def tree_map(self, fn: Callable[[TypeInfo], object]) -> object:
        """Apply fn to all non-Collection TypeInfos in the tree"""
        return fn(self)

    def contains_type(self, cls: type[TypeInfo] | tuple[type[TypeInfo], ...]) -> bool:
        def visit(n: TypeInfo) -> None:
            if isinstance(n, cls):
                nonlocal found
                found = True

        found = False
        self.tree_map(visit)
        return found

    def contains_tensor(self) -> bool:
        return self.contains_type((TensorType, TensorAttributeType))


def _is_scaled_block_extent(expr: sympy.Basic) -> bool:
    """A tile width scaled only by positive integer constants.

    Preserve the relation needed by unpack/reshape/dot without exposing
    partition counts (division by a block size) to singleton specialization.
    The caller additionally requires a bounded slice and block-only symbols.
    """
    if isinstance(expr, sympy.Symbol):
        return True
    if isinstance(expr, sympy.Mul):
        coefficient, extent = expr.as_coeff_Mul()
        return (
            coefficient.is_Integer is True
            and coefficient > 0
            and coefficient != 1
            and _is_scaled_block_extent(extent)
        )
    if isinstance(expr, FloorDiv):
        extent, divisor = expr.args
        return (
            divisor.is_Integer is True
            and divisor > 0
            and _is_scaled_block_extent(extent)
        )
    return False


class TensorType(TypeInfo):
    fake_value: torch.Tensor

    def __init__(self, origin: Origin, fake_value: torch.Tensor) -> None:
        super().__init__(origin)
        if origin.is_host() and CompileEnvironment.has_current():
            env = CompileEnvironment.current()
            # The host code holds the tensor it was given and, in its place
            # from here on, the one of the runtime layout.
            env.register_host_tensor(fake_value)
            if env.tensor_has_runtime_layout(fake_value):
                fake_value = env.runtime_layout_tensor(fake_value)
                env.register_host_tensor(fake_value)
        self.fake_value = fake_value
        if origin.is_device():
            CompileEnvironment.current().add_kernel_tensor_size(
                fake_value.size(), fake_value.dtype
            )

    def __str__(self) -> str:
        env = CompileEnvironment.current()
        shape: list[str] = []
        for s in self.fake_value.size():
            if isinstance(s, torch.SymInt):
                shape.append(env.sympy_debug(s._sympy_()))
            else:
                shape.append(str(s))
        dtype = self.fake_value.dtype
        return f"{type(self).__name__}([{', '.join(shape)}], {dtype})"

    def proxy(self) -> torch.Tensor:
        return self.fake_value

    def propagate_unary(self, op: ast.unaryop, origin: Origin) -> TypeInfo:
        if origin.is_host():
            warning(exc.TensorOperationInWrapper)
        if isinstance(op, ast.Not):
            # Host code runs as Python, where PyTorch raises this itself.
            if origin.is_device() and tensor_may_have_many_elements(self.fake_value):
                raise exc.TypeInferenceError(
                    f"Boolean value of {self!s} with more than one value is ambiguous"
                )
            return SymBoolType.new_unbacked(origin)
        try:
            with _track_host_storage_effects(self.fake_value, origin):
                result = _eval_unary(op, self.fake_value)
            if origin.is_host():
                CompileEnvironment.current().propagate_runtime_tensor_layout(
                    self.fake_value, result
                )
                _register_host_operator_allocation(self.fake_value, result)
            return TypeInfo.from_example(result, origin)
        except exc.Base:
            raise
        except Exception as e:
            raise exc.TorchOpTracingError(e) from e

    def propagate_attribute(self, attr: str, origin: AttributeOrigin) -> TypeInfo:
        assert origin.key == attr
        if (
            attr in ("shape", "nbytes")
            and self.origin.is_device()
            and CompileEnvironment.current().codegen_name == "triton"
        ):
            return TypeInfo.from_example(shape_attribute(self.fake_value, attr), origin)
        if attr in {"dtype", "device", "ndim", "shape", "T", "mT"}:
            return TypeInfo.from_example(getattr(self.fake_value, attr), origin)
        return TensorAttributeType(origin, self)

    def _device_indexing_size(self, key: TypeInfo) -> list[int | torch.SymInt]:
        if isinstance(key, SequenceType):
            keys = key.unpack()
        else:
            keys = [key]
        inputs_consumed = 0
        output_sizes: list[int | torch.SymInt] = []
        env = CompileEnvironment.current()
        group = env.tensor_indexer_broadcast_group(keys)
        env.refuse_repeated_first_indexer_beside_a_zero_dim_index(keys)
        env.refuse_repeated_first_indexer_beside_one_tile_at_two_dims(keys)
        for position, k in enumerate(keys):
            # A bool is an int to isinstance and a mask is a tensor, but
            # neither is an index.
            if isinstance(k, (LiteralType, SymBoolType)):
                refuse_bool_index_entry(k.value)
            elif isinstance(k, TensorType):
                refuse_bool_index_entry(k.fake_value)
            if isinstance(k, LiteralType):
                if isinstance(k.value, (int, torch.SymInt)):
                    inputs_consumed += 1
                elif k.value is None:
                    output_sizes.append(1)
                else:
                    raise exc.InvalidIndexingType(k)
            elif isinstance(k, SymIntType):
                inputs_consumed += 1
            elif isinstance(k, SliceType):
                # Handle slices - including those with steps
                slice_obj = k.proxy()
                size = self.fake_value.size(inputs_consumed)
                inputs_consumed += 1

                tile = tile_spanned_by_slice(slice_obj.start, slice_obj.stop)
                if tile is not None and slice_obj.step in (None, 1):
                    output_sizes.append(tile)
                    continue

                # For slices with steps, we need to calculate the output size differently
                output_size = compute_slice_size(slice_obj, size)

                if self.origin.is_device():
                    output_sizes.append(output_size)
                elif not env.is_singleton_size(output_size):
                    # Explicit tile windows must retain their block-size
                    # algebra (e.g. packed loads followed by reshape/dot).
                    # Full/stepped allocation slices and partition counts keep
                    # a reduction variable: their expression can have hint 1
                    # while another config needs several elements, so exposing
                    # it directly can specialize contiguity to a singleton.
                    if isinstance(output_size, torch.SymInt):
                        expr = output_size._sympy_()
                        if (
                            isinstance(expr, sympy.Expr)
                            and expr.free_symbols
                            and contains_only_block_size_symbols(expr)
                            and (
                                isinstance(expr, sympy.Symbol)
                                or (
                                    slice_obj.stop is not None
                                    and _is_scaled_block_extent(expr)
                                )
                            )
                        ):
                            output_sizes.append(output_size)
                            continue
                    # On backends that don't pad factory ops to power-of-2,
                    # concrete dims must stay concrete so subsequent shape
                    # inference can prove equality with other concretely-sized
                    # buffers (e.g. host-allocated accumulators via hl.zeros).
                    # Allocating a reduction-dim block here would introduce a
                    # fresh unbacked symbol that does not unify with the int
                    # even when the hint matches.  A tunable extent has no
                    # int to unify with and needs a reduction dim like below.
                    if (
                        not env.backend.pad_factory_tensors_to_power_of_2
                        and not env.is_tunable_extent(output_size)
                    ):
                        output_sizes.append(env.try_concretize_symint(output_size))
                        continue
                    rdim = CompileEnvironment.current().allocate_reduction_dimension(
                        output_size
                    )
                    env.record_full_slice_dim(rdim.block_id)
                    output_sizes.append(rdim.var)
                else:
                    output_sizes.append(1)
            elif isinstance(k, TileIndexType):
                inputs_consumed += 1
                output_sizes.append(env.block_sizes[k.block_id].var)
            elif isinstance(k, TensorType) and k.fake_value.dtype == torch.bool:
                # A zero-dimensional bool tensor, which the check above
                # leaves to its reader: a subscript's is a mask too.
                raise exc.DataDependentOutputShapeNotSupported(
                    op_desc="Boolean mask indexing (tensor[boolean_mask])"
                )
            elif isinstance(k, TensorType):
                inputs_consumed += 1
                if group is None:
                    output_sizes.extend(env.tensor_indexer_dims(k.fake_value))
                elif position == group[0]:
                    output_sizes.extend(env.tensor_indexer_broadcast_shape(group[1]))
            elif k.contains_type(TileIndexType):
                # Unwrap single-element containers so hl.tile([m]) works
                # with multi-dim indexing (e.g. x[tile, :]).
                if (
                    isinstance(k, SequenceType)
                    and len(k.element_types) == 1
                    and isinstance(k.element_types[0], TileIndexType)
                ):
                    inputs_consumed += 1
                    output_sizes.append(
                        env.block_sizes[k.element_types[0].block_id].var
                    )
                else:
                    raise exc.OverpackedTile(k)
            else:
                raise exc.InvalidIndexingType(k)
        if inputs_consumed != self.fake_value.ndim:
            raise exc.RankMismatch(
                self.fake_value.ndim,
                inputs_consumed,
                f"tensor shape: {tuple(self.fake_value.shape)}",
            )
        return output_sizes

    def propagate_setitem(
        self, key: TypeInfo, value: TypeInfo, origin: Origin
    ) -> TypeInfo:
        if origin.is_host():
            warning(exc.TensorOperationInWrapper)
            CompileEnvironment.current().host_subscript_stores.add(self.fake_value)
        else:
            lhs_shape = self._device_indexing_size(key)
            lhs_rank = len(lhs_shape)
            if isinstance(value, TensorType):
                rhs_rank = value.fake_value.ndim
                # Allow scalar tensors (rank 0) to be assigned to any rank (broadcasts)
                if rhs_rank != 0 and lhs_rank != rhs_rank:
                    env = CompileEnvironment.current()
                    can_squeeze = rhs_rank > lhs_rank and all(
                        env.known_equal(value.fake_value.size(d), 1)
                        for d in range(rhs_rank - lhs_rank)
                    )
                    if not can_squeeze:
                        raise exc.RankMismatch(
                            lhs_rank,
                            rhs_rank,
                            f"LHS shape: {tuple(lhs_shape)}, RHS shape: {tuple(value.fake_value.shape)}",
                        )
            elif isinstance(value, (NumericType, LiteralType)):
                # Allow scalar assignment to tensor (broadcasts to tensor shape)
                pass
            else:
                raise exc.RequiresTensorInAssignment(value)
        return self

    def propagate_getitem(
        self, key: TypeInfo, origin: Origin, *, sample_index: bool = False
    ) -> TypeInfo:
        if origin.is_host():
            try:
                # Suppress shape guards to prevent symbolic variables from
                # being specialized to concrete values during type inference.
                env = CompileEnvironment.current()
                with env.shape_env.suppress_guards():
                    index = key.proxy()
                    with _track_host_storage_effects((self.fake_value, index), origin):
                        if (
                            isinstance(index, (tuple, list))
                            and sum(item is Ellipsis for item in index) > 1
                        ):
                            raise exc.TypeInferenceError(
                                "Host tensor indexing supports at most one ellipsis"
                            )

                        def example_index(item: object) -> object:
                            if sample_index and isinstance(item, torch.SymBool):
                                # Both choices add an axis. Its actual size
                                # (zero or one) is read from the host result.
                                return True
                            if sample_index and isinstance(item, torch.SymInt):
                                # An unbacked integer can have a hint of 8192.
                                # Zero is in bounds on any nonempty axis. Keep
                                # the original index for the actual geometry.
                                return 0
                            if isinstance(item, slice) and isinstance(
                                item.step, torch.SymInt
                            ):
                                # aten.slice takes a concrete step. Passing the
                                # original SymInt would specialize it through
                                # __index__; only its example execution needs a hint.
                                return slice(
                                    item.start, item.stop, env.size_hint(item.step)
                                )
                            return item

                        example = index
                        if is_basic_host_subscript(index) or sample_index:
                            if type(index) is tuple:
                                example = tuple(map(example_index, index))
                            elif type(index) is list:
                                example = list(map(example_index, index))
                            else:
                                example = example_index(index)

                        def unknown() -> exc.TypeInferenceError:
                            return exc.TypeInferenceError(
                                f"Subscript not supported on {self!s} with "
                                f"key={key!s}: its result depends on a value "
                                "that is not known when the kernel is compiled"
                            )

                        def refused(error: Exception) -> exc.TypeInferenceError:
                            return exc.TypeInferenceError(
                                f"{error} (subscript of {self!s} with key={key!s})"
                            )

                        pending = env.shape_env.pending_fresh_unbacked_symbols
                        before = len(pending)
                        try:
                            # pyrefly: ignore [bad-index]
                            result = self.fake_value[example]
                        except IndexError as e:
                            # What PyTorch refuses in a subscript is the
                            # kernel's error, as where type propagation
                            # writes out an `...` and counts the entries
                            # itself: too many entries, an index outside
                            # the tensor, a mask of another shape.
                            # A number that ``Tensor.item()`` read (``x[v]``)
                            # is another case: it has no value that PyTorch
                            # could place in the tensor, which reports the
                            # index as out of bounds.
                            numbers = [
                                entry
                                for entry in tree_leaves(index)
                                if isinstance(entry, proxy_tensor.py_sym_types)
                            ]
                            counted = "too many indices" in str(e)
                            if not counted and free_unbacked_symbols(numbers):
                                raise unknown() from None
                            raise refused(e) from None
                        except GuardOnDataDependentSymNode:
                            # A slice bound that is a tensor's element
                            # (``x[: n[2]]``) or a 0-dim mask: PyTorch reads
                            # the number and cannot go on without its value.
                            raise unknown() from None
                        except RuntimeError as e:
                            # PyTorch refuses some subscripts with this
                            # class itself: a slice of a 0-dim tensor, and
                            # in some of its versions a float tensor as the
                            # index.  A class derived from it is another
                            # matter (a limit of PyTorch's fake tensors, an
                            # error of Helion's own) and passes as it did.
                            if type(e) is not RuntimeError:
                                raise
                            raise refused(e) from None
                        fresh = set(pending[before:])
                        if fresh & free_symbols(result.size()):
                            # A mask selects as many elements as it holds
                            # true ones: a size that depends on data, which
                            # no later graph binds (``_called_on_proxies``).
                            # Device code refuses the same subscript.
                            raise exc.DataDependentOutputShapeNotSupported(
                                op_desc="Boolean mask indexing (tensor[boolean_mask])"
                            )
                        if fresh:
                            # An index that is a tensor's element
                            # (``x[n[2]]``): PyTorch reads it as a number,
                            # and the result stands where that number says.
                            # (Older PyTorch raises
                            # ``GuardOnDataDependentSymNode`` for it, above.)
                            raise unknown()
                        geometry = host_subscript_geometry(self.fake_value, index)
                        if geometry is not None:
                            with torch.no_grad():
                                result = torch.as_strided(result, *geometry)
                        # Advanced indexing can allocate instead of sharing the
                        # source storage, so its result needs the same provenance.
                        env.propagate_runtime_tensor_layout(
                            (self.fake_value, index), result
                        )
                        return TypeInfo.from_example(result, origin)
            except NotImplementedError:
                raise exc.TypeInferenceError(
                    f"Subscript not supported on {self!s} with key={key!s}"
                ) from None
        new_sizes = self._device_indexing_size(key)
        env = CompileEnvironment.current()
        new_fake = env.new_index_result(
            self.fake_value, new_sizes, keep_static_extents=self.origin.is_device()
        )
        if env.logical_factory_shapes and not self.origin.is_device():
            from .indexing_strategy import SubscriptIndexing

            keys = key.unpack() if isinstance(key, SequenceType) else [key]
            if any(
                isinstance(k, TensorType) and k.fake_value in env.logical_factory_shapes
                for k in keys
            ):
                SubscriptIndexing.with_index_lengths(
                    new_fake,
                    [
                        slice(None) if isinstance(k, TileIndexType) else k.proxy()
                        for k in keys
                    ],
                )
        elif (
            env.logical_factory_shapes
            and (logical := env.logical_factory_shapes.get(self.fake_value)) is not None
        ):
            # A device subscript that inserts unit axes is traced as
            # hl.subscript and does not pass through ATen's view kernels.
            keys = key.unpack() if isinstance(key, SequenceType) else [key]
            sizes = iter(logical)
            shape = []
            for entry in keys:
                if isinstance(entry, LiteralType) and entry.value is None:
                    shape.append(1)
                elif isinstance(entry, SliceType) and entry.proxy() == slice(None):
                    shape.append(next(sizes))
                else:
                    break
            else:
                env.logical_factory_shapes[new_fake] = torch.Size([*shape, *sizes])

        return TensorType(origin, new_fake)

    def merge(self, other: TypeInfo, var_name: str | None = None) -> TypeInfo:
        if isinstance(other, TensorType):
            if self.fake_value is other.fake_value:
                return self
            if self.fake_value.device != other.fake_value.device:
                raise exc.ControlFlowTensorMismatch(
                    var=var_name,
                    details=f"device {self.fake_value.device} != {other.fake_value.device}",
                )
            if self.fake_value.dtype != other.fake_value.dtype:
                raise exc.ControlFlowTensorMismatch(
                    var=var_name,
                    details=f"dtype {self.fake_value.dtype} != {other.fake_value.dtype}",
                )
            if self.fake_value.dim() != other.fake_value.dim():
                raise exc.ControlFlowTensorMismatch(
                    var=var_name,
                    details=f"rank {self.fake_value.dim()} != {other.fake_value.dim()}",
                )
            shape = self.fake_value.size()
            same_shape = shape == other.fake_value.size()
            if not same_shape:
                # A static size and the reduction dimension allocated for it
                # later (e.g. by a ``:`` slice) name the same dim; compare the
                # shapes in their block-variable form.
                env = CompileEnvironment.current()
                shape = env._normalize_shape_to_block_vars([*shape])
                if shape != env._normalize_shape_to_block_vars(
                    [*other.fake_value.size()]
                ):
                    raise exc.ControlFlowTensorMismatch(
                        var=var_name,
                        details=f"size {self.fake_value.size()} != {other.fake_value.size()}",
                    )
            host = other.origin.is_host()
            env = CompileEnvironment.current()
            common_strides = False
            if host:
                common_strides = all(
                    starmap(
                        env.known_equal,
                        zip(
                            self.fake_value.stride(),
                            other.fake_value.stride(),
                            strict=True,
                        ),
                    )
                )
            if common_strides:
                # empty_like compacts non-dense layouts. Preserve a proven
                # common stride tuple on synthetic fake storage, without
                # selecting either branch's alias or origin as the join.
                merged = torch.empty_strided(
                    shape,
                    self.fake_value.stride(),
                    dtype=self.fake_value.dtype,
                    device=self.fake_value.device,
                )
            elif same_shape:
                merged = torch.empty_like(self.fake_value)
            else:
                merged = self.fake_value.new_empty(shape)
            if not host and env.logical_factory_shapes and same_shape:
                logical = env.logical_factory_shapes
                if self.fake_value in logical or other.fake_value in logical:
                    left = logical.get(self.fake_value, self.fake_value.shape)
                    right = logical.get(other.fake_value, other.fake_value.shape)
                    # Type both branches of a test on a merged size. The FX
                    # trace will supply the actual scalar on the taken path.
                    # Reuse the symbol across typing passes. Otherwise
                    # v and v.size(0) can name different unknown lengths
                    # at the same view of a branch result.
                    sizes = [
                        env.cached_create_unbacked_symint(
                            (
                                "logical_size",
                                ExtendedAST.current()[-1],
                                var_name,
                                i,
                                width,
                            ),
                            hint=width,
                        )
                        if isinstance(width, int) and not env.known_equal(a, b)
                        else a
                        for i, (width, a, b) in enumerate(
                            zip(shape, left, right, strict=True)
                        )
                    ]
                    for length, width, a, b in zip(
                        sizes, shape, left, right, strict=True
                    ):
                        if isinstance(length, torch.SymInt) and isinstance(width, int):
                            env.logical_widths[length._sympy_()] = width
                            if isinstance(a, int) and isinstance(b, int):
                                env.logical_choices[length._sympy_()] = (a, b)
                    logical[merged] = torch.Size(cast("list[int]", sizes))
            if host:
                env.register_tensor_storage_join(
                    merged,
                    (self.fake_value, other.fake_value),
                    same_origin=self.origin == other.origin,
                )
                if not common_strides:
                    # A host branch may select different layouts even when
                    # both inputs have statically known shapes and strides.
                    env.mark_runtime_tensor_layout(merged)
                env.propagate_runtime_tensor_layout(
                    (self.fake_value, other.fake_value), merged
                )
            return TensorType(other.origin, merged)
        return super().merge(other, var_name=var_name)

    def populate_symbol_origins(self, origin: Origin) -> None:
        shape_env = CompileEnvironment.current().shape_env
        host = HostFunction.current()
        expr_to_origin = host.expr_to_origin
        tensor_to_origin = host.tensor_to_origin
        explicit = self.origin.is_argument() and not self.origin.needs_rename()
        if explicit:
            # Keep the live input name even if a host assignment has
            # rebound the parameter itself.
            host.compiler_state.input_layout_origins.setdefault(self.fake_value, origin)
        # A cell can be lifted before the first grid names the inputs.
        # Its operand is resolved in the helper. Even a deeply nested
        # input must supply the ordinary device operand outside it.
        current = tensor_to_origin.get(self.fake_value)
        if (
            current is None
            or origin.depth() < current.depth()
            or (explicit and current.is_argument() and current.needs_rename())
        ):
            tensor_to_origin[self.fake_value] = origin
        for i, size in enumerate(self.fake_value.size()):
            if isinstance(size, torch.SymInt):
                expr = shape_env.simplify(size._sympy_())
                sub_origin = TensorSizeOrigin(origin, i)
                if (
                    expr not in expr_to_origin
                    or sub_origin.depth() < expr_to_origin[expr].depth()
                ):
                    expr_to_origin[expr] = SymbolOrigin(
                        sub_origin, fake_value=self.fake_value
                    )
        for i, stride in enumerate(self.fake_value.stride()):
            if isinstance(stride, torch.SymInt):
                expr = shape_env.simplify(stride._sympy_())
                sub_origin = TensorStrideOrigin(origin, i)
                if (
                    expr not in expr_to_origin
                    or sub_origin.depth() < expr_to_origin[expr].depth()
                ):
                    expr_to_origin[expr] = SymbolOrigin(
                        sub_origin, fake_value=self.fake_value
                    )


class TensorAttributeType(TypeInfo):
    # pyrefly: ignore [bad-override]
    origin: AttributeOrigin
    tensor: TensorType

    def __init__(self, origin: AttributeOrigin, tensor: TensorType) -> None:
        super().__init__(origin)
        self.tensor = tensor

    def attr(self) -> str:
        return self.origin.key

    def proxy(self) -> object:
        return getattr(self.tensor.proxy(), self.attr())

    def merge(self, other: TypeInfo, var_name: str | None = None) -> TypeInfo:
        if isinstance(other, TensorAttributeType) and self.attr() == other.attr():
            combined_tensor = self.tensor.merge(other.tensor, var_name=var_name)
            if isinstance(combined_tensor, TensorType):
                return TensorAttributeType(self.origin, combined_tensor)
        return super().merge(other, var_name=var_name)

    def propagate_call(
        self, args: tuple[TypeInfo, ...], kwargs: dict[str, TypeInfo], origin: Origin
    ) -> TypeInfo:
        attr = self.attr()
        if (
            origin.is_device()
            and attr in _TENSOR_METHOD_REPLACEMENTS
            and (
                replacement := get_device_func_replacement(getattr(torch.Tensor, attr))
            )
        ):
            result = CallableType(origin, replacement).propagate_call(
                (self.tensor, *args), kwargs, origin
            )
            assert result is not None
            return result
        return self._propagate_method(
            self.tensor.fake_value, self.tensor.origin, attr, args, kwargs, origin
        )

    @staticmethod
    def _propagate_method(
        tensor: torch.Tensor,
        tensor_origin: Origin,
        attr: str,
        args: tuple[TypeInfo, ...],
        kwargs: dict[str, TypeInfo],
        origin: Origin,
        *,
        bound: Callable[..., object] | None = None,
    ) -> TypeInfo:
        if attr in SHAPE_ATTRIBUTES and tensor_origin.is_device():
            logical_tensor = tensor_for_shape_read(tensor)
            if logical_tensor is not tensor:
                assert isinstance(logical_tensor, torch.Tensor)
                tensor = logical_tensor
                bound = None
        if attr in {"dim", "ndimension"} and not (args or kwargs):
            return TypeInfo.from_example(tensor.ndim, origin)
        stride_dim_kwarg = attr == "stride" and not args and set(kwargs) == {"dim"}
        if (attr in {"shape", "size", "stride"} and not kwargs) or stride_dim_kwarg:
            fn = bound if bound is not None else getattr(tensor, attr)
            try:
                literal_args = [x.as_literal() for x in args]
                literal_kwargs = {
                    key: value.as_literal() for key, value in kwargs.items()
                }
                with _track_host_storage_effects(
                    (tensor, literal_args, literal_kwargs), origin
                ):
                    result = fn(*literal_args, **literal_kwargs)
            except NotImplementedError:
                raise exc.TypeInferenceError(
                    f"Tensor.{attr}() args must be literals"
                ) from None
            if attr == "stride":

                def stride_type(value: int | torch.SymInt, dim: int) -> TypeInfo:
                    stride_origin = TensorStrideOrigin(tensor_origin, dim)
                    env = CompileEnvironment.current()
                    if not env.settings.static_shapes:
                        known = env.known_stride(tensor, dim)
                        if known is not None:
                            # Every call has this stride (the wrapper
                            # allocates the layout, or the stride is
                            # specialized): a literal, as with static shapes.
                            return TypeInfo.from_example(known, stride_origin)
                        try:
                            source = stride_origin.to_source()
                        except NotImplementedError:
                            # Host-created layouts can also vary between
                            # calls. Their stride is replayed by the host,
                            # rather than extracted from a kernel argument.
                            value = env.host_layout_field(
                                value, key=("host_tensor_stride", id(tensor), dim)
                            )
                        else:
                            value = env.input_symint(value, source)
                    return TypeInfo.from_example(value, stride_origin)

                if literal_args or literal_kwargs:
                    dim = cast(
                        "int",
                        literal_args[0] if literal_args else literal_kwargs["dim"],
                    )
                    if dim < 0:
                        dim += tensor.ndim
                    assert isinstance(result, (int, torch.SymInt))
                    return stride_type(result, dim)
                assert isinstance(result, tuple)
                return SequenceType(
                    origin,
                    tuple(
                        stride_type(stride, dim) for dim, stride in enumerate(result)
                    ),
                )
            return TypeInfo.from_example(result, origin)
        if attr == "item" and not (args or kwargs):
            if origin.is_device():
                raise exc.NotAllowedOnDevice("Tensor.item()")
            if tensor.numel() != 1:
                raise exc.TypeInferenceError("Tensor.item() requires numel() == 1")
            dtype = tensor.dtype
            if dtype.is_complex:
                raise exc.TypeInferenceError("Complex tensors not supported")
            if dtype.is_floating_point:
                return SymFloatType.new_unbacked(origin)
            if dtype == torch.bool:
                return SymBoolType.new_unbacked(origin)
            return SymIntType.new_unbacked(origin)

        if origin.is_host() and any(
            isinstance(arg, CollectionType) and arg.contains_approximate_contents()
            for arg in (*args, *kwargs.values())
        ):
            raise exc.TracedArgNotSupported(
                f"Tensor.{attr} with representative collection contents"
            )
        proxy_args = [x.tree_map(_to_proxy) for x in args]
        proxy_kwargs = {k: v.tree_map(_to_proxy) for k, v in kwargs.items()}
        try:
            fn = bound if bound is not None else getattr(tensor, attr)
            with (
                CompileEnvironment.current().track_runtime_layout_mutations(
                    (tensor, proxy_args, proxy_kwargs),
                    opaque=not _is_known_host_call(fn, proxy_args, proxy_kwargs),
                )
                if origin.is_host()
                else contextlib.nullcontext()
            ):
                result = _called_on_proxies(
                    fn,
                    proxy_args,
                    proxy_kwargs,
                    origin,
                    lambda: f"Tensor.{attr}",
                    _host_tensors(args, kwargs) if origin.is_device() else (),
                )
            if origin.is_host():
                if attr.endswith("_") and not attr.endswith("__"):
                    # An indirect method call can hide the receiver
                    # from the AST's set of in-place writes.
                    CompileEnvironment.current().host_written_tensors.add(tensor)
                # ``Tensor.new_*`` allocate like the ``torch.*`` factories;
                # the receiver is the method's first argument.
                CompileEnvironment.current().propagate_runtime_tensor_layout(
                    (tensor, proxy_args, proxy_kwargs), result
                )
                CompileEnvironment.current().register_tensor_factory_layout(
                    getattr(torch.Tensor, attr, None),
                    (tensor, *proxy_args),
                    proxy_kwargs,
                    result,
                )
                _register_native_host_allocation(fn, proxy_args, proxy_kwargs, result)
            output_type = TypeInfo.from_example(result, origin)
        except exc.Base:
            raise
        except Exception as e:
            # TODO(jansel): point to other tracing modes
            raise exc.TorchOpTracingError(e) from e
        if origin.is_host() and output_type.contains_tensor():
            if not regexp_allowed_host_ops.search(attr):
                warning(exc.TensorOperationInWrapper(attr))
        return output_type


class LiteralType(TypeInfo):
    value: object

    def __init__(self, origin: Origin, value: object) -> None:
        super().__init__(origin)
        self.value = value

    def __str__(self) -> str:
        return f"{type(self).__name__}({self.value!r})"

    @property
    def python_type(self) -> type[object]:
        return type(self.value)

    def proxy(self) -> object:
        return self.value

    def propagate_unary(self, op: ast.unaryop, origin: Origin) -> TypeInfo:
        with _track_host_storage_effects(self.value, origin):
            result = _eval_unary(op, self.value)
        return TypeInfo.from_example(result, origin)

    def propagate_attribute(self, attr: str, origin: AttributeOrigin) -> TypeInfo:
        if type(self.value) is types.ModuleType and attr in vars(self.value):
            # An existing exact-module entry cannot call module __getattr__.
            result = vars(self.value)[attr]
        elif (
            self.value is _NATIVE_TENSOR_CLASS
            and type(descriptor := getattr_static(self.value, attr, None))
            is types.MethodDescriptorType
        ):
            # Native Tensor method lookup does not invoke a user descriptor.
            # Python replacements still go through opaque effect tracking.
            result = descriptor
        elif _is_native_operator_lookup(self.value, attr):
            # ``torch.ops.<namespace>.<op>.<overload>`` resolves a registered
            # operator: torch's own lookup, which runs no user protocol and
            # touches no tensor, so the storage proofs survive it.
            result = getattr(self.value, attr)
        else:
            with _track_host_storage_effects(self.value, origin):
                result = getattr(self.value, attr)
        return TypeInfo.from_example(result, origin)

    def propagate_getitem(self, key: TypeInfo, origin: Origin) -> TypeInfo:
        try:
            literal_key = key.as_literal()
            with _track_host_storage_effects((self.value, literal_key), origin):
                try:
                    # pyrefly: ignore [bad-index]
                    result = self.value[literal_key]
                except (TypeError, IndexError, KeyError) as e:
                    # A value that has no items (None, a number), or no item
                    # at this index: Python's error for the subscript.
                    raise exc.TypeInferenceError(f"{type(e).__name__}: {e}") from None
            return TypeInfo.from_example(result, origin)
        except NotImplementedError:
            pass
        return super().propagate_getitem(key, origin)

    def truth_value(self) -> bool:
        with _track_host_storage_effects(self.value, self.origin):
            return bool(self.value)

    def merge(self, other: TypeInfo, var_name: str | None = None) -> TypeInfo:
        compared = other.value if isinstance(other, LiteralType) else None
        # Native function/module/Tensor-class equality has no user hook, nor
        # does an unpatched torch.ops registry value's. Keep them forbidden as
        # call arguments, where they could be callbacks.
        inputs = tuple(
            value
            for value in (self.value, compared)
            if value is not _NATIVE_TENSOR_CLASS
            and not any(
                type(value) is kind
                for kind in (
                    types.FunctionType,
                    types.BuiltinFunctionType,
                    types.MethodDescriptorType,
                    types.ModuleType,
                    type,
                )
            )
            and not (
                any(type(value) is kind for kind in _TORCH_OPS_VALUE_TYPES)
                and _registry_unpatched(value)
            )
        )
        with _track_host_storage_effects(inputs, self.origin):
            if type(other) is type(self) and (
                self.value is _NATIVE_TENSOR_CLASS
                and other.value is _NATIVE_TENSOR_CLASS
                or self.value == other.value
            ):
                if (
                    type(self.value) in (bool, int, float)
                    and type(other.value) in (bool, int, float)
                    and not _same_scalar(self.value, other.value)
                ):
                    # Python equality alone cannot prove a declared domain across
                    # branches: zero signs and equal int/float/bool values differ.
                    # Keep the runtime branch valid without certifying either arm.
                    kind = (
                        float if float in (self.python_type, other.python_type) else int
                    )
                    return NumericType.subtype(kind).new_unbacked(self.origin)
                return self
            if isinstance(other, (LiteralType, NumericType)):
                if NumericType.known_equal(other.value, self.value):
                    if isinstance(other, NumericType):
                        captured = CompileEnvironment.current().resolve_fragment_global(
                            other.value
                        )
                        if (
                            captured is None
                            and other.python_type is float
                            or captured is not None
                            and not _same_scalar(captured, self.value)
                        ):
                            # A symbolic float can have rounded differently from
                            # its simplified expression. Do not let a literal arm
                            # certify the other runtime branch's domain value.
                            return NumericType.subtype(other.python_type).new_unbacked(
                                self.origin
                            )
                    return self
                if self.python_type == other.python_type and self.python_type in (
                    int,
                    float,
                    bool,
                ):
                    # pyrefly: ignore [bad-argument-type]
                    return NumericType.subtype(self.python_type).new_unbacked(
                        self.origin
                    )
            return super().merge(other, var_name=var_name)

    def unpack(self) -> list[TypeInfo]:
        try:
            with _track_host_storage_effects(self.value, self.origin):
                # pyrefly: ignore [no-matching-overload]
                values = list(iter(self.value))
        except TypeError:
            return super().unpack()
        return [TypeInfo.from_example(x, self.origin) for x in values]

    def iterates_nothing(self) -> bool:
        return type(self.value) in (range, str) and not self.value

    def as_literal(self) -> object:
        return self.value


class StringType(TypeInfo):
    """TypeInfo for unknown strings (e.g., from f-strings)."""

    def __str__(self) -> str:
        return "str"


def _iter_body_excluding_nested_defs(node: ast.AST) -> Iterator[ast.AST]:
    for child in ast.iter_child_nodes(node):
        if isinstance(child, (ast.FunctionDef, ast.AsyncFunctionDef, ast.Lambda)):
            continue
        yield child
        yield from _iter_body_excluding_nested_defs(child)


class NestedFunctionType(TypeInfo):
    func_node: ast.FunctionDef

    def __init__(
        self,
        origin: Origin,
        func_node: ast.FunctionDef,
    ) -> None:
        super().__init__(origin)
        self.func_node = func_node

    def __str__(self) -> str:
        return f"NestedFunctionType({self.func_node.name})"

    def find_effective_return(self) -> ast.Return | None:
        func_node = self.func_node
        for stmt in func_node.body:
            for desc in _iter_body_excluding_nested_defs(stmt):
                if isinstance(desc, ast.Return):
                    raise exc.StatementNotSupported(
                        f"Early return inside control flow is not supported "
                        f"in nested function '{func_node.name}'"
                    )
        for stmt in func_node.body:
            if isinstance(stmt, ast.Return):
                return stmt
        return None


class ConfigFragmentType(LiteralType):
    """TypeInfo for config fragments are treated as constant literals during compilation."""

    # pyrefly: ignore [bad-override]
    value: ConfigSpecFragment

    def __init__(self, origin: Origin, fragment: ConfigSpecFragment) -> None:
        assert isinstance(fragment, ConfigSpecFragment)
        super().__init__(origin, fragment)
        self._captured_domain = self._revisit_domain()

    def propagate_attribute(self, attr: str, origin: AttributeOrigin) -> TypeInfo:
        with _track_host_storage_effects(self.value, origin):
            value = getattr(self.value, attr)
        if (
            self.origin.is_global()
            and dataclasses.is_dataclass(self.value)
            and any(field.name == attr for field in dataclasses.fields(self.value))
        ):
            # A captured declaration is literal metadata, but ordinary reads of
            # its dataclass fields retain the original runtime scalar behavior.
            value = CompileEnvironment.current().to_fake(value, origin)
        return TypeInfo.from_example(value, origin)

    def _revisit_domain(self) -> tuple[object, ...] | None:
        # These two built-ins compare by identity, but their complete domain
        # can be snapshotted immutably. The original fields remain mutable and
        # are rechecked on merge. Exclude subclasses and opaque search state.
        value = self.value

        def resolve(field: object) -> object:
            if isinstance(field, torch.SymInt):
                # A helper can store a traced literal global before registration
                # normalizes its snapshot. Use the same exact recorded value for
                # this private key, without mutating the original or using hints.
                return CompileEnvironment.current().resolve_fragment_global(field)
            return field

        key = _plain_builtin_fragment_key(
            value, resolve=resolve, for_identity_equality=True
        )
        return (type(value), key) if key is not None else None

    def merge(self, other: TypeInfo, var_name: str | None = None) -> TypeInfo:
        for value in (self, other):
            if (
                isinstance(value, ConfigFragmentType)
                and value._captured_domain is not None
                and value._captured_domain != value._revisit_domain()
            ):
                # An identical object may have changed since the first visit.
                # LiteralType's identity/equality fallback must not erase that.
                raise exc.TypeInferenceError(_FRAGMENT_CHANGED_MESSAGE)
        if (
            isinstance(other, ConfigFragmentType)
            and self._captured_domain is not None
            and self._captured_domain == other._captured_domain
        ):
            return self
        return super().merge(other, var_name=var_name)


def _starts_symmetric_allocation(values: Sequence[object]) -> bool:
    """Runtime guard: get_remote_tensors views start at the allocation base."""
    (local,) = values
    if cast("torch.Tensor", local).storage_offset() != 0:
        raise exc.InvalidAPIUsage(
            "get_remote_tensors views start at the symmetric allocation, so the "
            "tensor passed to it must too"
        )
    return True


def _offset_expr(tensor: torch.Tensor) -> object:
    """A tensor's storage offset as an int or a sympy expression."""
    offset = tensor.storage_offset()
    return offset if isinstance(offset, int) else _symint_expr(offset)


@host_dispatch_mode
class _PeerViewCapture(TorchDispatchMode):
    """Record get_remote_tensors views, also when a host helper calls it."""

    def __torch_dispatch__(
        self,
        func: OpOverload,
        types: tuple[type, ...],
        args: tuple[Any, ...] = (),
        kwargs: dict[str, Any] | None = None,
    ) -> object:
        result = func(*args, **(kwargs or {}))
        if func is torch.ops.symm_mem.get_remote_tensors.default:
            local, group_name = args
            env = CompileEnvironment.current()
            storage = local.untyped_storage()
            owners = [t for t in env.input_sources if t.untyped_storage() == storage]
            source = env.tensor_input_source(owners[0]) if len(owners) == 1 else None
            # Peer views start at the allocation base, as does the guarded owner;
            # static fakes drop input offsets, symbolic ones are exact.
            mapped = (
                group_name == env.process_group_name
                and source is not None
                and _offset_expr(local) in (0, _offset_expr(owners[0]))
                and local.is_contiguous()
            )
            HostFunction.current().compiler_state.symmetric_locals.add(storage)
            if mapped:
                HostFunction.current().compiler_state.symmetric_bases[storage] = (
                    _offset_expr(owners[0])
                )
                env.register_runtime_input_specialization(
                    f"symmetric_allocation_base:{source!r}",
                    RuntimeInputSpecialization(
                        sources=(source,),
                        classifier_identity="symmetric_allocation_base",
                        classifier=_starts_symmetric_allocation,
                        reusable_tensor_properties=frozenset(
                            ("data_ptr", "storage_span")
                        ),
                    ),
                )
            if all(
                isinstance(size, int)
                or isinstance(env.shape_env.replace(size._sympy_()), sympy.Integer)
                for size in local.shape[1:]
            ):
                HostFunction.current().compiler_state.static_peer_layouts.update(
                    peer.untyped_storage() for peer in result
                )
            HostFunction.current().compiler_state.peer_views.update(
                (
                    peer.untyped_storage(),
                    (local.untyped_storage(), rank) if mapped else None,
                )
                for rank, peer in enumerate(result)
            )
        return result


class CallableType(LiteralType):
    # pyrefly: ignore [bad-override]
    value: Callable[..., object]

    def __init__(self, origin: Origin, value: Callable[..., object]) -> None:
        super().__init__(origin, value)
        self.value = value

    def __str__(self) -> str:
        return f"{type(self).__name__}({self.name})"

    @property
    def name(self) -> str:
        try:
            return self.value.__qualname__
        except AttributeError:
            try:
                return self.value.__name__
            except AttributeError:
                # A callable object: name it by its type. ``str()`` can span
                # lines (an fx.GraphModule prints its code), and the name is
                # printed into one-line type annotations.
                return type(self.value).__name__

    def _name_in_torch(self) -> str:
        """``torch.full_like`` for a function that ``torch`` has under its
        name, whose own name is that of the class or of the wrapper that
        holds it (``_VariableFunctionsClass.full_like``,
        ``boolean_dispatch.<locals>.fn``); the name of any other."""
        name = getattr(self.value, "__name__", "")
        if getattr(torch, name, None) is self.value:
            return f"torch.{name}"
        return self.name

    # pyrefly: ignore [bad-override]
    def propagate_call(
        self, args: tuple[TypeInfo, ...], kwargs: dict[str, TypeInfo], origin: Origin
    ) -> TypeInfo | None:
        if self.value is breakpoint:
            # special handling to prevent breakpoint() from being called during host-code type propagation
            return LiteralType(origin, None)
        if (
            self.value is len
            and origin.is_device()
            and len(args) == 1
            and not kwargs
            and isinstance(args[0], TensorType)
            and (
                shape := CompileEnvironment.current().logical_factory_shapes.get(
                    args[0].fake_value
                )
            )
            is not None
        ):
            # Python's len coerces the answer to a concrete index.
            return TypeInfo.from_example(shape[0], origin)
        if self.value in (torch.nonzero, torch.Tensor.nonzero) and origin.is_device():
            raise exc.DataDependentOutputShapeNotSupported(op_desc="torch.nonzero")
        if self.value in (torch.split, torch.Tensor.split) and origin.is_device():
            raise exc.UnsupportedSplitOperation(op="torch.split")
        if (
            self.value in (torch.tensor_split, torch.Tensor.tensor_split)
            and origin.is_device()
        ):
            raise exc.UnsupportedSplitOperation(op="torch.tensor_split")
        if isinstance(
            receiver := storage_offset_receiver(self.value, args, kwargs), TensorType
        ):
            return TypeInfo.from_example(receiver.fake_value.storage_offset(), origin)
        if (
            self.value is torch.Tensor.stride
            and args
            and isinstance(args[0], TensorType)
        ):
            # ``torch.Tensor.stride(x, 0)`` is ``x.stride(0)``: without static
            # shapes a symbol of the layout that a call has, or the literal
            # that every call has, where the fake tensor's stride is that of
            # the layout the kernel was bound with.
            tensor = args[0]
            return tensor.propagate_attribute(
                "stride", AttributeOrigin(tensor.origin, "stride")
            ).propagate_call(args[1:], kwargs, origin)
        if (
            self.value is getattr
            and len(args) in (2, 3)
            and not kwargs
            and isinstance(args[0], TensorType)
            and isinstance(args[1], LiteralType)
            and isinstance(attr := args[1].value, str)
            and (
                (attr == "stride" and len(args) == 2)
                or (
                    attr in SHAPE_ATTRIBUTES
                    and args[0].origin.is_device()
                    and CompileEnvironment.current().codegen_name == "triton"
                )
            )
        ):
            # As for x.stride, keep a saved method tied to its tensor
            # across typing passes, even with a default argument.
            tensor = args[0]
            return tensor.propagate_attribute(
                attr, AttributeOrigin(tensor.origin, attr)
            )
        if is_api_func(fn := self.value):
            if fn._is_device_only and origin.is_host():
                raise exc.DeviceAPIOnHost(fn.__qualname__)
            if "origin" in kwargs:
                bind_compiler_api_call(fn, args, kwargs)
            if fn._cache_type and ExtendedAST.current()[-1]._type_info is not None:
                return ExtendedAST.current()[-1]._type_info
            assert fn._type_function is not None
            try:
                return fn._type_function(*args, **kwargs, origin=origin)
            except TypeError:
                # Preserve the handler's own diagnostic for a correctly bound
                # call. A Python binding error on the public API is user input.
                bind_compiler_api_call(fn, args, kwargs)
                raise
        if origin.is_host():
            native_record_result = _native_record_call(self.value, args, kwargs, origin)
            if native_record_result is not None:
                return native_record_result
            if (
                any(self.value is fn for fn in (len, bool))
                and len(args) == 1
                and not kwargs
            ):
                length = _native_record_length(args[0], truth=self.value is bool)
                if length is not None:
                    return LiteralType(
                        origin, bool(length) if self.value is bool else length
                    )
            if any(self.value is fn for fn in (str, repr, ascii, format)):
                if any(
                    not _is_known_host_format_value(arg)
                    for arg in (*args, *kwargs.values())
                ):
                    _reject_untraced_host_protocol(
                        self.value.__name__
                        if type(self.value)
                        in (types.BuiltinFunctionType, types.FunctionType)
                        else "host call"
                    )
            else:
                # These operations inspect only the outer collection. In
                # particular, len([record]) need not invoke record.__bool__.
                # Other calls can invoke arbitrary record protocols, including
                # str.format or a Python helper that performs the conversion.
                nested = not any(self.value is fn for fn in (len, bool, list, tuple))
                if any(
                    _has_untraced_host_protocol(arg, nested=nested)
                    for arg in (*args, *kwargs.values())
                ):
                    _reject_untraced_host_protocol(
                        self.value.__name__
                        if type(self.value)
                        in (types.BuiltinFunctionType, types.FunctionType)
                        else "host call"
                    )
            if (
                isinstance(
                    self.value,
                    (
                        types.BuiltinMethodType,
                        types.MethodWrapperType,
                        types.MethodType,
                    ),
                )
                and type(receiver := self.value.__self__) is FakeTensor
                and (
                    not isinstance(self.value, types.MethodType)
                    or getattr(torch.Tensor, self.value.__name__, None)
                    is self.value.__func__
                )
            ):
                # getattr, a descriptor's __get__, or a helper can return a
                # bound method. Track the exact receiver even if the call
                # has no tensor arguments. Constructing another TensorType
                # here could replace the receiver with a runtime-layout view.
                receiver_origin = HostFunction.current().tensor_to_origin.get(
                    receiver, AttributeOrigin(self.origin, "__self__")
                )
                return TensorAttributeType._propagate_method(
                    receiver,
                    receiver_origin,
                    self.value.__name__,
                    args,
                    kwargs,
                    origin,
                    bound=self.value,
                )
        if self.value is slice:
            if kwargs or not (1 <= len(args) <= 3):
                raise exc.TypeInferenceError(
                    "slice() expects 1 to 3 positional arguments"
                )
            none = LiteralType(origin, None)
            if len(args) == 1:
                elements = slice(none, args[0], none)
            elif len(args) == 2:
                elements = slice(args[0], args[1], none)
            else:
                elements = slice(args[0], args[1], args[2])
            return SliceType(origin, elements)
        if (
            any(self.value is builtin for builtin in (len, bool))
            and len(args) == 1
            and not kwargs
            and isinstance(args[0], CollectionType)
            and type(args[0]) in (SequenceType, DictType)
            and args[0].contains_approximate_contents()
        ):
            collection = args[0]
            if not collection.contents_exact:
                if self.value is bool:
                    return SymBoolType.new_unbacked(origin)
                length_hint = None
                if isinstance(collection, SequenceType) and collection.record_choices:
                    # A slice of the longest record can be the shortest
                    # choice. Size fixed layouts for the widest result.
                    lengths = {len(r.element_types) for r in collection.record_choices}
                    length_hint = max(lengths)
                    if len(lengths) == 1:
                        return LiteralType(origin, length_hint)
                # A length used as a reduction width can change between
                # launches. Filtered collections can lack a length hint.
                return SymIntType(
                    origin, CompileEnvironment.current().host_layout_field(length_hint)
                )
            if collection.length_projection_safe:
                # Filtered children do not change the length of a proved
                # outer builtin collection. Do not inspect their proxies.
                return LiteralType(origin, self.value(collection.element_types))
        # TODO(jansel): add no-tracing mode

        def warn_wrong_device(arg: TypeInfo) -> None:
            if (
                isinstance(arg, TensorType)
                and arg.fake_value.device.type != env.device.type
            ):
                warning(exc.WrongDevice(self.value, arg.fake_value.device, env.device))

        fragment_constructor = isinstance(self.value, type) and issubclass(
            self.value, ConfigSpecFragment
        )
        host_tensors: list[torch.Tensor] = []

        def to_proxy(arg: TypeInfo) -> object:
            if isinstance(arg, TensorType):
                nonlocal input_contains_tensor
                input_contains_tensor = True
                warn_wrong_device(arg)
            value = _to_proxy(arg)
            # The proxy exposes the same receiver for x.fill_, getattr(x,
            # "fill_") and a method returned by a helper. An opaque call can
            # invoke it only on reuse, leaving no dispatched write in the trace.
            receiver = (
                value.__self__
                if isinstance(
                    value,
                    (
                        types.BuiltinMethodType,
                        types.MethodWrapperType,
                        types.MethodType,
                    ),
                )
                else value
            )
            if isinstance(receiver, torch.Tensor) and arg.origin.is_host():
                host_tensors.append(receiver)
            if fragment_constructor and isinstance(
                value, (torch.SymInt, torch.SymFloat, torch.SymBool)
            ):
                literal = env.resolve_fragment_global(value)
                if literal is not None:
                    return literal
            return value

        input_contains_tensor: bool = False
        env: CompileEnvironment = CompileEnvironment.current()
        proxy_args = [x.tree_map(to_proxy) for x in args]
        proxy_kwargs = {k: v.tree_map(to_proxy) for k, v in kwargs.items()}
        leaves = tree_leaves((proxy_args, proxy_kwargs))
        # The function is given a loop symbol, a bool of one or a tile: it can
        # convert a comparison of the symbol, one it is handed or one it makes.
        given_loop_symbol = any(
            _names_loop_symbol(leaf) or isinstance(leaf, Tile) for leaf in leaves
        )
        # ... or a symbolic number or bool: it can ask a ``==`` of it that
        # sympy decides.
        given_symbol = given_loop_symbol or any(
            isinstance(leaf, (torch.SymBool, torch.SymInt, torch.SymFloat))
            for leaf in leaves
        )
        dynamic_helper = (
            not env.settings.static_shapes and type(self.value) is types.FunctionType
        )
        if self.value is float and any(map(_compares_loop_symbol, leaves)):
            # ``float()`` of a SymBool is torch's TypeError; raise the error
            # of the other conversions.
            _refuse_conversion_of_loop_symbol_bool("float()")
        selected_record = None
        record_key = proxy_kwargs.get("key")
        exact_keys = False
        call_kwargs = proxy_kwargs
        if (
            origin.is_host()
            and (self.value is min or self.value is max)
            and record_key is not len
            and (given_symbol or record_key is not None)
            and kwargs.keys() <= ({"key", "default"} if len(args) == 1 else {"key"})
        ):
            records = args
            if len(args) == 1 and isinstance(args[0], SequenceType):
                records = tuple(args[0].element_types)
            selected_record = SequenceType.extremum(records, origin)
            if (
                selected_record is not None
                and record_key is None
                and not input_contains_tensor
                and _is_known_host_value(proxy_args)
            ):
                # A differing literal prefix or an exhausted record can
                # settle the comparison before any symbolic field is read.
                winner = selected_record.literal_extremum(self.value is max)
                if winner is not None:
                    return winner
                # Only a shape sample needs a representative. Never use
                # that sample to type individual fields or fold a choice.
                if all(
                    all(
                        isinstance(field, SymIntType)
                        or isinstance(field, LiteralType)
                        and type(field.value) is int
                        for field in record.element_types
                    )
                    for record in selected_record.record_choices
                ):
                    selected_record.shape_sample = self.value(
                        selected_record.record_choices,
                        key=lambda record: tuple(
                            env.size_hint(field.proxy())
                            for field in record.element_types
                        ),
                    )
                return selected_record
            if selected_record is not None and callable(record_key):
                # Observe the keys as min/max calls them. Replaying a key
                # can repeat user effects, and symbolic fields need not
                # participate in the comparison at all.
                # Even a numeric key can inspect the type of a symbolic
                # field, which differs between tracing and execution.
                exact_keys = not given_symbol and not input_contains_tensor

                def observe_key(record: object) -> object:
                    nonlocal exact_keys
                    value = record_key(record)
                    if exact_keys and (
                        not _is_known_host_value(value)
                        or any(
                            isinstance(
                                item,
                                (
                                    torch.SymInt,
                                    torch.SymFloat,
                                    torch.SymBool,
                                    torch.Tensor,
                                ),
                            )
                            for item in tree_leaves(value)
                        )
                    ):
                        exact_keys = False
                    return value

                call_kwargs = {**proxy_kwargs, "key": observe_key}
        if self.value in (builtins.min, builtins.max) and not proxy_kwargs:
            values = proxy_args
            if len(values) == 1 and isinstance(values[0], (list, tuple)):
                # ``min([a, b])`` compares like ``min(a, b)``.
                values = [*values[0]]
            if (
                len(values) > 1
                and all(isinstance(value, (int, torch.SymInt)) for value in values)
                and _config_value_symbol(env, values) is not None
            ):
                # Python's min and max would compare a config value at its
                # hint.  Take what device code computes instead: the argument
                # every config picks, else the symbolic min or max
                # (``Min(128, foo)``, beside config values or a dynamic size),
                # which code generation evaluates under each config.
                return TypeInfo.from_example(
                    compute_symbolic_min_max(
                        cast("tuple[int | torch.SymInt, ...]", tuple(values)),
                        op=self.value,
                    ),
                    origin,
                )

        if (
            origin.is_host()
            and self.value is int
            and len(proxy_args) == 1
            and not proxy_kwargs
            and _is_size_backed_float(proxy_args[0])
        ):
            # Python int(SymFloat) guards and specializes its current hint.
            # Keep truncation symbolic so a reused binding computes its size.
            return TypeInfo.from_example(
                torch.sym_int(cast("torch.SymFloat", proxy_args[0])), origin
            )

        if fragment_constructor and any(
            _is_symbolic_numeric(value)
            for value in tree_leaves((proxy_args, proxy_kwargs))
        ):
            env.warn_symbolic_fragment_domain()

        # special handling for symint arguments
        if any(
            isinstance(x, torch.SymInt) and _is_symbolic_numeric(x) for x in proxy_args
        ):
            if self.value in self._new_symint_on_host_fns():
                operation = self._config_value_operation()
                derived_args: list[int | str | ConfigValueExpression] = []
                for arg in proxy_args:
                    if isinstance(arg, int):
                        derived_args.append(arg)
                    elif isinstance(arg, torch.SymInt):
                        expr = _symint_expr(arg)
                        if expr is None:
                            break
                        # A recorded config value, or arithmetic over them
                        # (``next_power_of_2(foo * 2)``).
                        expression = env.config_value_expression(expr)
                        if expression is None:
                            break
                        derived_args.append(expression)
                    else:
                        break
                else:
                    if (
                        operation is not None
                        and not proxy_kwargs
                        # ``cdiv`` in device code stays arithmetic (``(foo +
                        # 1) // 2``), which code generation evaluates under each
                        # config and a shape compares equal to.
                        and not (operation == "cdiv" and origin.is_device())
                    ):
                        # The config fixes the value, in device code as on the
                        # host: tracing the helper there would specialize the
                        # tunables to their hints instead, whatever the config.
                        return SymIntType(
                            origin,
                            env.config_value_symint(
                                ConfigValueExpression(operation, tuple(derived_args))
                            ),
                        )
                if origin.is_host():
                    result = SymIntType.new_unbacked(origin)
                    if operation is not None and not proxy_kwargs:
                        env.record_host_helper_call(result.value, operation, proxy_args)
                    return result
                # In device code ``next_power_of_2`` would run on the tunables'
                # hints (``next_power_of_2(foo + n)`` beside a dynamic ``n``),
                # or on the hint of a value a helper computes from them;
                # ``cdiv`` stays symbolic arithmetic.
                if operation == "next_power_of_2" and (
                    symbol := _config_value_symbol(env, proxy_args)
                ):
                    raise env.tunable_specialized(symbol)
        try:
            with (
                replaced_in_this_thread(
                    torch.SymInt, "__index__", _raise_shape_specializing
                ),
                _PeerViewCapture()
                if env.process_group_name is not None
                else contextlib.nullcontext(),
            ):
                # Exit before constructing result provenance: a resized input
                # must already have its runtime strides if the result aliases it.
                with (
                    env.track_runtime_layout_mutations(
                        (proxy_args, proxy_kwargs),
                        opaque=not _is_known_host_call(
                            self.value, proxy_args, proxy_kwargs
                        ),
                    )
                    if origin.is_host()
                    else device_assertion_context(self.value, proxy_args, proxy_kwargs),
                    _loop_symbol_bool_conversions_refused(f"{self.name}()")
                    if given_loop_symbol
                    else contextlib.nullcontext(),
                    _decided_bool_comparisons_refused(f"{self.name}()")
                    if given_symbol
                    else contextlib.nullcontext(),
                    (
                        helper_zero_guards(
                            env, self.value, proxy_args, call_kwargs, leaves
                        )
                        if dynamic_helper
                        else contextlib.nullcontext((proxy_args, call_kwargs, None))
                    ) as (call_args, call_kw, reads),
                ):
                    result = _called_on_proxies(
                        self.value,
                        call_args,
                        call_kw,
                        origin,
                        self._name_in_torch,
                        host_tensors if origin.is_device() else (),
                    )
                    if reads is not None:
                        reads.guard_layout(result)
                        if origin.is_host() and reads.read_offset:
                            ExtendedAST.current()[-1]._reads_storage_offset = True
                if given_symbol and isinstance(
                    result, (int, float, torch.SymInt, torch.SymFloat, torch.SymBool)
                ):
                    env.key_scalar_zero(*leaves, offsets=isinstance(result, bool))
                if origin.is_host():
                    if not isinstance(
                        self.value,
                        (
                            types.BuiltinFunctionType,
                            types.MethodDescriptorType,
                            type,
                            torch._ops.OpOverload,
                            torch._ops.OpOverloadPacket,
                        ),
                    ) and not _is_known_host_call(self.value, proxy_args, proxy_kwargs):
                        # A closure or bound method can inspect a tensor
                        # through its receiver even without a tensor operand.
                        if (
                            host_tensors
                            or type(self.value) is not types.FunctionType
                            or self.value.__closure__
                        ):
                            ExtendedAST.current()[-1]._observes_host_tensors = True
                        env.host_written_tensors.update(host_tensors)
                    env.propagate_runtime_tensor_layout(
                        (proxy_args, proxy_kwargs), result
                    )
                    env.register_tensor_factory_layout(
                        self.value,
                        proxy_args,
                        proxy_kwargs,
                        result,
                    )
                    _register_native_host_allocation(
                        self.value, proxy_args, proxy_kwargs, result
                    )
                output_origin = origin
                if (
                    self.value is tuple
                    and len(proxy_args) == 1
                    and not proxy_kwargs
                    and type(result) is tuple
                    and result is proxy_args[0]
                ):
                    # tuple(exact_tuple) preserves the operand's identity and
                    # provenance, including a capture aliased by this input.
                    output_origin = args[0].origin
                if exact_keys:
                    selected_record = None
                elif (
                    selected_record is not None
                    and (type(result) is tuple or type(result) is list)
                    and all(
                        type(dim) is int or isinstance(dim, torch.SymInt)
                        for dim in result
                    )
                ):
                    # A factory can still use the selected rank as an
                    # example if its launch checks the actual geometry.
                    selected_record.shape_sample = SequenceType(
                        origin,
                        tuple(TypeInfo.from_example(dim, origin) for dim in result),
                    )
                output_type = selected_record or TypeInfo.from_example(
                    result, output_origin
                )
                if any(
                    isinstance(arg, CollectionType)
                    and arg.contains_approximate_contents()
                    for arg in (*args, *kwargs.values())
                ):
                    if isinstance(output_type, CollectionType):
                        # Host calls execute with representative proxy elements;
                        # their result cannot establish exact collection contents.
                        output_type.mark_approximate_contents(
                            length_projection_safe=False
                        )
                        output_type.length_projection_safe = any(
                            self.value is builtin
                            for builtin in (list, tuple, dict, sorted)
                        )
                        if (
                            (self.value is tuple or self.value is list)
                            and len(args) == 1
                            and isinstance(output_type, SequenceType)
                            and isinstance(args[0], SequenceType)
                        ):
                            # list() and tuple() retain field order and arity.
                            # A later tensor method still needs the sampled
                            # shape and the runtime geometry check.
                            output_type.record_choices = tuple(
                                SequenceType(origin, self.value(record.element_types))
                                for record in args[0].record_choices
                            )
                            output_type.shape_sample = args[0].shape_sample
                        elif (
                            self.value is sorted
                            and len(args) == 1
                            and isinstance(output_type, SequenceType)
                            and isinstance(args[0], SequenceType)
                            and (sample := args[0].shape_sample) is not None
                            and record_key is None
                            and type(reverse := proxy_kwargs.get("reverse", False))
                            is bool
                        ):
                            # Sort the sampled dimensions by their hints, without
                            # specializing their order or replaying a user's key.
                            # The wrapper still observes the actual shape.
                            output_type.shape_sample = SequenceType(
                                origin,
                                sorted(
                                    sample.element_types,
                                    key=lambda dim: env.size_hint(dim.proxy()),
                                    reverse=reverse,
                                ),
                            )
                    else:
                        numeric_type = (
                            type(output_type)
                            if isinstance(output_type, NumericType)
                            else _numeric_types.get(type(result))
                        )
                        if _is_discarded_host_result(origin):
                            # The original host call still executes. Its unused
                            # representative result cannot affect device code.
                            output_type = NoType(origin)
                        elif not origin.is_host() or numeric_type is None:
                            raise exc.TracedArgNotSupported(
                                "a non-numeric result from representative collection contents"
                            )
                        # The host computes this scalar from the actual collection.
                        # A fresh symbol passes that value instead of specializing
                        # the representative result or its symbolic expression.
                        else:
                            output_type = numeric_type.new_unbacked(origin)
                if not any(self.value is cls for cls in _BUILTIN_TUNABLE_FRAGMENTS):
                    if not any(self.value is fn for fn in (tuple, list, dict)):
                        record_opaque_container_result(result)
                    guard_fragment_call_input(self.origin)

                    def guard_input(arg: TypeInfo) -> TypeInfo:
                        if isinstance(arg, (ConfigFragmentType, CallableType)):
                            guard_fragment_call_input(arg.origin)
                        return arg

                    for arg in (*args, *kwargs.values()):
                        arg.tree_map(guard_input)
            output_type.tree_map(warn_wrong_device)
            if (
                origin.is_host()
                and input_contains_tensor
                and output_type.contains_tensor()
            ):
                if (getattr(self.value, "__module__", None) or "").startswith(
                    "torch"
                ) and not regexp_allowed_host_ops.search(self.name):
                    warning(exc.TensorOperationInWrapper(self.name))
            return output_type
        except exc.ShapeSpecializingCall:
            if origin.is_host() and not input_contains_tensor:
                proxy_args, proxy_kwargs = tree_map_only(
                    torch.SymInt, env.size_hint, (proxy_args, proxy_kwargs)
                )
                with env.track_runtime_layout_mutations(
                    (proxy_args, proxy_kwargs),
                    opaque=not _is_known_host_call(
                        self.value, proxy_args, proxy_kwargs
                    ),
                ):
                    example = self.value(*proxy_args, **proxy_kwargs)
                # We can handle many functions like math.sqrt by introducing unbacked values
                if isinstance(example, bool):
                    return SymBoolType.new_unbacked(origin)
                if isinstance(example, int):
                    return SymIntType.new_unbacked(origin)
                if isinstance(example, float):
                    return SymFloatType.new_unbacked(origin)
            raise
        except exc.Base:
            raise
        except Exception as e:
            note = ""
            for arg in (*args, *kwargs.values()):
                if (
                    isinstance(arg, CollectionType)
                    and not arg.contents_exact
                    and not arg.element_types
                ):
                    # The call ran on a stand-in for contents that only the
                    # run knows, and the stand-in holds nothing.  The call
                    # may have failed for that alone, where the kernel's
                    # values would not fail it: the error says what it ran on.
                    note = (
                        f" (the call ran on a stand-in for {arg!s} that holds "
                        "no elements: the contents of that collection are not "
                        "known when the kernel is compiled)"
                    )
                    break
            # TODO(jansel): point to other tracing modes
            raise exc.TorchOpTracingError(e, note) from e

    @staticmethod
    @functools.cache
    def _new_symint_on_host_fns() -> dict[object, None]:
        """The helpers the type pass handles over a symint argument: over
        config values it records them (``config_value_symint``; ``cdiv`` in
        device code stays arithmetic), and ``WalkDeviceAST.visit_Call`` reads
        that symbol instead of calling them again; a host call over another
        value takes a new unbacked symint."""
        from .._utils import cdiv
        from .._utils import next_power_of_2

        fns: list[object] = [cdiv, next_power_of_2]
        # Also register the triton versions if available so callers using
        # triton.cdiv / triton.next_power_of_2 are handled transparently.
        try:
            import triton as _triton

            fns.extend([_triton.cdiv, _triton.next_power_of_2])
        except ImportError:
            pass
        return cast("dict[object, None]", dict.fromkeys(fns))

    def _config_value_operation(self) -> str | None:
        from .._utils import cdiv
        from .._utils import next_power_of_2

        if self.value in (cdiv, next_power_of_2):
            return self.value.__name__
        try:
            import triton as _triton

            if self.value is _triton.cdiv:
                return "cdiv"
            if self.value is _triton.next_power_of_2:
                return "next_power_of_2"
        except ImportError:
            pass
        return None


def _raise_shape_specializing(*args: object) -> None:
    raise exc.ShapeSpecializingCall


def _config_value_symbol(
    env: CompileEnvironment, values: Sequence[object]
) -> sympy.Symbol | None:
    """The first symbol of ``config_value_expressions`` (by name) in the
    SymInts among ``values``."""
    for value in values:
        if not isinstance(value, torch.SymInt):
            continue
        for symbol in sorted(value._sympy_().free_symbols, key=str):
            if (
                isinstance(symbol, sympy.Symbol)
                and symbol in env.config_value_expressions
            ):
                return symbol
    return None


class PythonModuleType(LiteralType):
    # pyrefly: ignore [bad-override]
    value: types.ModuleType

    def __init__(self, origin: Origin, value: types.ModuleType) -> None:
        super().__init__(origin, value)
        self.value = value

    def __str__(self) -> str:
        return f"{type(self).__name__}({self.value.__name__})"


class NumericType(TypeInfo):
    value: torch.SymInt | torch.SymBool | torch.SymFloat

    def __init__(
        self, origin: Origin, value: torch.SymInt | torch.SymBool | torch.SymFloat
    ) -> None:
        super().__init__(origin)
        self.value = value

    def to_sympy(self) -> sympy.Expr:
        # value may be a SymBool whose `_sympy_()` is a boolean rather than Expr.
        # pyrefly: ignore [bad-return]
        return self.value._sympy_()

    @property
    def python_type(self) -> type[float | int | bool]:
        raise NotImplementedError

    def __str__(self) -> str:
        env = CompileEnvironment.current()
        # Preserve the existing debug/golden rendering except while semantic
        # fingerprinting supplies canonical symbolic-shape names.
        value = (
            env.sympy_debug(self.value._sympy_())
            if env.has_debug_shape_rename_override
            else self.value
        )
        return f"{type(self).__name__}({value})"

    def proxy(self) -> torch.SymInt | torch.SymBool | torch.SymFloat | int:
        return self.value

    def propagate_unary(self, op: ast.unaryop, origin: Origin) -> TypeInfo:
        return TypeInfo.from_example(_eval_unary(op, self.value), self.origin)

    def merge(self, other: TypeInfo, var_name: str | None = None) -> TypeInfo:
        if isinstance(other, (LiteralType, NumericType)):
            if NumericType.known_equal(self.value, other.value):
                env = CompileEnvironment.current()
                left = env.resolve_fragment_global(self.value)
                right = (
                    env.resolve_fragment_global(other.value)
                    if isinstance(other, NumericType)
                    else other.value
                )
                if left is not None and not _same_scalar(left, right):
                    # Equal simplified symbols do not prove equal captured
                    # values across a runtime branch (notably -0 versus +0).
                    # Keep the ordinary symbolic type but drop domain proof.
                    return self.new_unbacked(self.origin)
                return self
            if self.python_type == other.python_type:
                if isinstance(self, (BlockSizeType, GridIndexType)):
                    # Each is the value of one block and is built with its
                    # block id: a merged value has none.
                    raise exc.TypeInferenceError(
                        f"Can't combine types from control flow: {self!s} and "
                        f"{other!s}. A block size or a grid index is the value "
                        "of its own block: a loop over several of them, or a "
                        "name that branches bind to different ones, has no "
                        "single value when the kernel is compiled."
                    )
                return self.new_unbacked(self.origin)
        return super().merge(other, var_name=var_name)

    @staticmethod
    def subtype(
        python_type: type[float | int | bool],
    ) -> type[NumericType]:
        return _numeric_types[python_type]

    @staticmethod
    def known_equal(left: object, right: object) -> bool:
        """Check if two are equal without introducing guards"""
        if isinstance(left, (NumericType, LiteralType)):
            left = left.value
        if isinstance(right, (NumericType, LiteralType)):
            right = right.value

        if isinstance(left, (int, float, bool)) and isinstance(
            right, (int, float, bool)
        ):
            return left == right

        if isinstance(left, (torch.SymInt | torch.SymBool | torch.SymFloat)):
            vleft = left._sympy_()
        elif isinstance(left, int | float | bool):
            vleft = sympy.sympify(left)
        else:
            return False

        if isinstance(right, (torch.SymInt | torch.SymBool | torch.SymFloat)):
            vright = right._sympy_()
        elif isinstance(right, int | float | bool):
            vright = sympy.sympify(right)
        else:
            return False

        try:
            static_expr = CompileEnvironment.current().shape_env._maybe_evaluate_static(
                sympy.Eq(vleft, vright)
            )
            if static_expr is not None:
                return bool(static_expr)
        except TypeError:
            pass
        return False

    @classmethod
    def new_unbacked(cls, origin: Origin) -> Self:
        raise NotImplementedError

    def populate_symbol_origins(self, origin: Origin) -> None:
        expr_to_origin = HostFunction.current().expr_to_origin
        expr = CompileEnvironment.current().shape_env.simplify(self.value._sympy_())
        if expr not in expr_to_origin or origin.depth() < expr_to_origin[expr].depth():
            expr_to_origin[expr] = SymbolOrigin(origin)


class SymIntType(NumericType):
    # pyrefly: ignore [bad-override]
    value: torch.SymInt

    @classmethod
    def new_unbacked(cls, origin: Origin) -> Self:
        return cls(
            origin,
            CompileEnvironment.current().create_unbacked_symint(),
        )

    @property
    def python_type(self) -> type[int]:
        return int

    def proxy(self) -> torch.SymInt | int:
        if isinstance(self.value._sympy_(), sympy.Integer):
            return self.value.__int__()
        return self.value


class SymFloatType(NumericType):
    # pyrefly: ignore [bad-override]
    value: torch.SymFloat

    @classmethod
    def new_unbacked(cls, origin: Origin) -> Self:
        shape_env = CompileEnvironment.current().shape_env
        with shape_env.ignore_fresh_unbacked_symbols():
            return cls(
                origin,
                shape_env.create_unbacked_symfloat(),
            )

    @property
    def python_type(self) -> type[float]:
        return float


class SymBoolType(NumericType):
    # pyrefly: ignore [bad-override]
    value: torch.SymBool

    @classmethod
    def new_unbacked(cls, origin: Origin) -> Self:
        shape_env = CompileEnvironment.current().shape_env
        with shape_env.ignore_fresh_unbacked_symbols():
            return cls(
                origin,
                shape_env.create_unbacked_symbool(),
            )

    @property
    def python_type(self) -> type[bool]:
        return bool


_numeric_types: dict[type[object], type[NumericType]] = {
    int: SymIntType,
    float: SymFloatType,
    bool: SymBoolType,
}


def _get_hint(numel: int | torch.SymInt | AutoSize | None) -> int:
    """Get the size hint for the block size, or 8192 if not specified."""
    if numel is None or isinstance(numel, AutoSize):
        # For data-dependent sizes, use arbitrary hint of 8192
        return 8192
    return CompileEnvironment.current().size_hint(numel)


def _detect_outer_block_bound(
    numel: torch.SymInt, env: CompileEnvironment
) -> int | None:
    """If ``numel`` equals ``tile.end - tile.begin`` for an outer tile, return
    that tile's block_id.  Used to cap inner-tile block sizes to the enclosing
    outer tile's extent (e.g. ``hl.tile(outer.begin, outer.end)``).
    """
    from .variable_origin import TileBeginOrigin
    from .variable_origin import TileEndOrigin

    # Direct match: numel is another block's var.
    direct = env.get_block_id(numel)
    if direct is not None:
        return direct

    expr = _symint_expr(numel)
    if expr is None:
        return None
    host_fn = HostFunction.current()

    # Walk the free symbols: expect exactly one TileBeginOrigin and one
    # TileEndOrigin with the same block_id, then verify the expression is
    # structurally the tile extent.
    begin_bid: int | None = None
    end_bid: int | None = None
    begin_sym: sympy.Symbol | None = None
    end_sym: sympy.Symbol | None = None
    for sym in expr.free_symbols:
        if not isinstance(sym, sympy.Symbol):
            return None
        symbol_origin = host_fn.expr_to_origin.get(sym)
        if symbol_origin is None:
            return None
        origin = symbol_origin.origin
        if isinstance(origin, TileBeginOrigin):
            if begin_bid is not None:
                return None
            begin_bid = origin.block_id
            begin_sym = sym
        elif isinstance(origin, TileEndOrigin):
            if end_bid is not None:
                return None
            end_bid = origin.block_id
            end_sym = sym
        else:
            return None
    if (
        begin_bid is not None
        and end_bid is not None
        and begin_bid == end_bid
        and begin_sym is not None
        and end_sym is not None
        and sympy.expand(expr - (end_sym - begin_sym)) == 0  # pyrefly: ignore[unsupported-operation]
    ):
        return begin_bid
    return None


class TileIndexType(TypeInfo):
    block_id: int

    def __str__(self) -> str:
        return f"{type(self).__name__}({self.block_id})"

    def __init__(self, origin: Origin, block_id: int) -> None:
        super().__init__(origin)
        self.block_id = block_id

    def proxy(self) -> object:
        with proxy_tensor.disable_proxy_modes_tracing():
            fake_mode = torch._C._unset_dispatch_mode(
                torch._C._TorchDispatchModeKey.FAKE
            )
            try:
                with torch._C._DisableTorchDispatch():
                    return Tile(self.block_id)
            finally:
                assert fake_mode is not None
                torch._C._set_dispatch_mode(fake_mode)

    @staticmethod
    def allocate(
        numel: int | torch.SymInt | AutoSize | None,
        origin: Origin,
        block_size: int | torch.SymInt | None = None,
    ) -> TileIndexType:
        env = CompileEnvironment.current()
        if block_size is None:
            block_id = env.allocate_block_size(numel, source=LoopSpecBlockSizeSource())
            outer_max: int | None = None
            bounded_by: int | None = None
            if isinstance(numel, torch.SymInt):
                maybe_bounded_by = _detect_outer_block_bound(numel, env)
                if maybe_bounded_by is not None:
                    bounded_by = maybe_bounded_by
                    try:
                        outer_spec = env.config_spec.block_sizes.block_id_lookup(
                            maybe_bounded_by
                        )
                    except KeyError:
                        # A fixed outer tile has no autotuner BlockSizeSpec, but it
                        # still bounds this inner loop. Retain the relationship and
                        # use the fixed source's value as the search ceiling.
                        if 0 <= maybe_bounded_by < len(env.block_sizes):
                            outer_info = env.block_sizes[maybe_bounded_by]
                            source = outer_info.block_size_source
                            if isinstance(source, FixedBlockSizeSource):
                                try:
                                    outer_max = max(
                                        1,
                                        int(env.size_hint(source.value)),
                                    )
                                except Exception:
                                    outer_max = None
                    else:
                        outer_max = outer_spec.max_size
            env.config_spec.block_sizes.append(
                BlockSizeSpec(
                    block_id=block_id,
                    size_hint=_get_hint(numel),
                    max_size=outer_max,
                    bounded_by_block_id=bounded_by,
                    data_dependent=numel is None,
                )
            )
            if env.config_spec.supports_config_key("num_threads"):
                env.config_spec.num_threads.append(
                    NumThreadsSpec(
                        block_id=block_id,
                        size_hint=_get_hint(numel),
                    )
                )
        else:
            block_id = env.allocate_block_size(
                numel,
                source=FixedBlockSizeSource(block_size),
            )
        return TileIndexType(origin, block_id)

    def merge(self, other: TypeInfo, var_name: str | None = None) -> TypeInfo:
        if isinstance(other, TileIndexType):
            if self.block_id == other.block_id:
                return self
            raise exc.TypeInferenceError(
                f"TileIndexType mismatch in control flow: {self.block_id} and {other.block_id}"
            )
        return super().merge(other, var_name=var_name)

    def propagate_attribute(self, attr: str, origin: AttributeOrigin) -> TypeInfo:
        if isinstance(getattr(Tile, attr, None), property):
            return TypeInfo.from_example(getattr(self.proxy(), attr), origin)
        return super().propagate_attribute(attr, origin)


class JaggedTileIndexType(TileIndexType):
    parent_block_ids: list[int]

    def __init__(
        self, origin: Origin, block_id: int, parent_block_ids: list[int]
    ) -> None:
        super().__init__(origin, block_id)
        self.parent_block_ids = parent_block_ids

    def merge(self, other: TypeInfo, var_name: str | None = None) -> TypeInfo:
        if isinstance(other, JaggedTileIndexType):
            if (
                self.block_id == other.block_id
                and self.parent_block_ids == other.parent_block_ids
            ):
                return self
            raise exc.TypeInferenceError(
                f"JaggedTileIndexType mismatch: block/parents {self.block_id}/{self.parent_block_ids} "
                f"vs {other.block_id}/{other.parent_block_ids}"
            )
        return super().merge(other, var_name=var_name)


class BlockSizeType(SymIntType):
    """Type for block sizes registered via register_block_size"""

    block_id: int

    def __init__(
        self,
        origin: Origin,
        value: torch.SymInt,
        block_id: int,
        registration_key: tuple[tuple[int, int], int | None, int | None],
    ) -> None:
        super().__init__(origin, value)
        self.block_id = block_id
        self.registration_key = registration_key

    def __str__(self) -> str:
        return f"{type(self).__name__}({self.block_id})"


class GridIndexType(SymIntType):
    block_id: int

    def __init__(
        self,
        origin: Origin,
        sym: torch.SymInt,
        block_id: int,
    ) -> None:
        super().__init__(origin, sym)
        self.block_id = block_id

    def __str__(self) -> str:  # pragma: no cover – debug helper
        return f"{type(self).__name__}({self.block_id})"

    @staticmethod
    def allocate(
        numel: int | torch.SymInt,
        origin: Origin,
        step: int | torch.SymInt = 1,
    ) -> GridIndexType:
        from .._compiler.compile_environment import CompileEnvironment
        from .host_function import HostFunction
        from .host_function import SymbolOrigin

        env = CompileEnvironment.current()
        block_id = env.allocate_block_size(
            numel, source=FixedBlockSizeSource(step, grid_step=True)
        )
        # assign this a new unbacked symbol since this should be treated like a scalar rather than a tile
        sym = env.create_unbacked_symint()
        HostFunction.current().expr_to_origin[sym._sympy_()] = SymbolOrigin(
            origin=GridOrigin(block_id),
        )
        return GridIndexType(origin, sym, block_id)

    def merge(self, other: TypeInfo, var_name: str | None = None) -> TypeInfo:  # type: ignore[override]
        if isinstance(other, GridIndexType):
            if self.block_id == other.block_id:
                return self
            raise exc.TypeInferenceError(
                f"GridIndexType mismatch in control flow: {self.block_id} vs {other.block_id}"
            )
        return super().merge(other, var_name=var_name)


class IterType(TypeInfo):
    inner: TypeInfo

    def __init__(self, origin: Origin, inner: TypeInfo) -> None:
        super().__init__(origin)
        self.inner = inner

    def __str__(self) -> str:
        return f"{type(self).__name__}({self.inner!s})"

    def propagate_iter(self, origin: Origin) -> TypeInfo:
        return self.inner


class NoType(TypeInfo):
    """Used for AST nodes like Store() where a type is not applicable."""

    def merge(self, other: TypeInfo, var_name: str | None = None) -> TypeInfo:
        return other

    def debug_annotations(self, *, origins: bool) -> list[str]:
        return []


class CollectionType(TypeInfo):
    element_types: (
        list[TypeInfo] | tuple[TypeInfo, ...] | dict[str | int, TypeInfo] | slice
    )

    def __init__(
        self,
        origin: Origin,
        element_types: list[TypeInfo]
        | tuple[TypeInfo, ...]
        | dict[str | int, TypeInfo]
        | slice,
        *,
        contents_exact: bool = True,
        original_value: object = None,
    ) -> None:
        super().__init__(origin)
        self.element_types = element_types
        self._original_identity = (
            original_value
            if isinstance(original_value, _ContainerIdentity)
            else CompileEnvironment.current().container_identity_witness(original_value)
            if original_value is not None
            else None
        )
        # An opaque call can return a different collection subclass for the
        # actual contents. Only proved builtin collections permit a pure
        # host-length projection into device code.
        self.length_projection_safe = self._original_identity is None or type(
            self._original_identity.value
        ) in (list, tuple, dict)
        # Comprehension propagation may retain only representative elements.
        # Those describe element types, not the runtime collection contents.
        self.contents_exact = contents_exact
        if not contents_exact:
            self.mark_approximate_contents()

    def membership_container(self) -> object:
        """Return literal membership operands only when contents are proved."""
        raise NotImplementedError

    def _nested_collections(self) -> list[CollectionType]:
        elements = self.element_types
        # Slice bounds are scalar; only list/tuple/dict values can contain
        # another collection.
        if isinstance(elements, slice):
            return []
        children = elements.values() if isinstance(elements, dict) else elements
        return [child for child in children if isinstance(child, CollectionType)]

    def contains_approximate_contents(self) -> bool:
        return not self.contents_exact or any(
            child.contains_approximate_contents()
            for child in self._nested_collections()
        )

    def contains_generator(self) -> bool:
        return isinstance(self, GeneratorType) or any(
            child.contains_generator() for child in self._nested_collections()
        )

    def mark_approximate_contents(
        self, *, length_projection_safe: bool | None = None
    ) -> None:
        # Representative contents cannot prove a nested collection's values.
        self.contents_exact = False
        if length_projection_safe is not None:
            self.length_projection_safe = length_projection_safe
        self.element_types = tree_map_only(
            CollectionType,
            lambda child: child.with_approximate_contents(
                length_projection_safe=length_projection_safe
            ),
            self.element_types,
        )

    def with_approximate_contents(
        self, *, length_projection_safe: bool | None = None
    ) -> CollectionType:
        # Keep origins and subclass metadata while isolating shared children:
        # extracting an uncertain item must not taint an exact source alias.
        result = copy.copy(self)
        result.mark_approximate_contents(length_projection_safe=length_projection_safe)
        return result

    def _preserve_identity(self, proxy: _T) -> _T:
        # Output-spec consumers reconstruct proxies after binding has left its
        # environment. The identity side table is only needed during tracing.
        if self._original_identity is not None and CompileEnvironment.has_current():
            CompileEnvironment.current().record_container_proxy(
                proxy, self._original_identity
            )
        return proxy

    def _merged_original(self, other: CollectionType) -> object:
        return (
            self._original_identity
            if self._original_identity is other._original_identity
            else None
        )

    @property
    def python_type(self) -> type[object]:
        return type(self.element_types)

    def propagate_unary(self, op: ast.unaryop, origin: Origin) -> TypeInfo:
        if isinstance(op, ast.Not):
            if (
                origin.is_host()
                and (length := _native_record_length(self, truth=True)) is not None
            ):
                return LiteralType(origin, not length)
            if origin.is_host() and _has_untraced_host_protocol(self, nested=False):
                _reject_untraced_host_protocol()
            if not self.contents_exact:
                return SymBoolType.new_unbacked(origin)
            return LiteralType(origin, not self.element_types)
        return super().propagate_unary(op, origin)

    def propagate_setitem(
        self, key: TypeInfo, value: TypeInfo, origin: Origin
    ) -> TypeInfo:
        if isinstance(key, LiteralType):
            if isinstance(elements := self.element_types, (list, dict)) and isinstance(
                k := key.value, (int, str)
            ):
                if k in elements:
                    # pyrefly: ignore [bad-index, unsupported-operation]
                    elements[k] = elements[k].merge(value)
                else:
                    try:
                        # pyrefly: ignore [unsupported-operation]
                        elements[k] = value
                    except (IndexError, TypeError) as e:
                        raise self.subscript_error(e) from None
                return self
        return super().propagate_setitem(key, value, origin)

    def subscript_error(self, error: LookupError | TypeError) -> exc.TypeInferenceError:
        """The error for a subscript of this list, tuple or dict that fails
        when the kernel is compiled, with Python's text.  Where this type is
        a stand-in for contents that only the run knows, the item may be
        there then, and the text says that the subscript ran on a stand-in.
        (A container with exact contents can be behind Python's as well:
        KNOWN_GAPS.md, container-changed-in-place.)"""
        note = ""
        if isinstance(error, LookupError) and not self.contents_exact:
            note = (
                f" (the subscript ran on a stand-in for {self!s}: the contents "
                "of that collection are not known when the kernel is compiled)"
            )
        return exc.TypeInferenceError(f"{type(error).__name__}: {error}{note}")

    def propagate_getitem(self, key: TypeInfo, origin: Origin) -> TypeInfo:
        try:
            # A slice with uncertain provenance still supplies representative
            # bounds for element types, but cannot prove the result's contents.
            literal_key = key.as_literal()
        except NotImplementedError:
            pass
        else:
            element_key = (
                0
                if not self.contents_exact
                and isinstance(self, SequenceType)
                and isinstance(literal_key, int)
                else literal_key
            )
            try:
                # pyrefly: ignore [bad-index]
                result = self.element_types[element_key]
            except (KeyError, IndexError, TypeError) as e:
                raise self.subscript_error(e) from None
            if isinstance(result, TypeInfo):
                if not self.contents_exact and origin.is_host():
                    return self._runtime_item(result, origin, literal_key)
                return result
            if type(result) is self.python_type:  # sliced!
                output = type(self)(
                    origin=origin,
                    element_types=result,  # pyrefly: ignore [bad-argument-type]
                    contents_exact=self.contents_exact
                    and (not isinstance(key, SliceType) or key.contents_exact),
                )
                output.length_projection_safe = self.length_projection_safe
                if (
                    isinstance(self, SequenceType)
                    and isinstance(output, SequenceType)
                    and self.shape_sample is not None
                    and isinstance(literal_key, slice)
                    and all(
                        bound is None or type(bound) is int
                        for bound in (
                            literal_key.start,
                            literal_key.stop,
                            literal_key.step,
                        )
                    )
                ):
                    # The longest record supplies possible fields, not
                    # the example extent of a reduction. Preserve the
                    # actual sample through the slice without calling
                    # the comparison's key again.
                    output.shape_sample = SequenceType(
                        origin, self.shape_sample.element_types[literal_key]
                    )
                    output.record_choices = tuple(
                        SequenceType(origin, choice.element_types[literal_key])
                        for choice in self.record_choices
                    )
                return output
        return super().propagate_getitem(key, origin)

    def _runtime_item(
        self, item: TypeInfo, origin: Origin, index: object = None
    ) -> TypeInfo:
        # Each read selects an actual runtime value, not the representative
        # element's scalar or tensor identity. In particular, positive and
        # negative indices must not share one unbacked symbol.
        if isinstance(item, (NumericType, LiteralType)) and item.python_type in (
            int,
            float,
            bool,
        ):
            if item.python_type is int and isinstance(self, SequenceType):
                return self._runtime_integer(index, origin)
            return NumericType.subtype(item.python_type).new_unbacked(origin)
        if isinstance(item, TensorType):
            value = item.fake_value
            env = CompileEnvironment.current()
            # Keep this selection independent of the representative's storage.
            # Host allocations derived from it inherit runtime layout metadata.
            selected = torch.empty_strided(
                value.size(), value.stride(), dtype=value.dtype, device=value.device
            )
            env.mark_runtime_tensor_layout(selected)
            return TensorType(origin, selected)
        if isinstance(item, CollectionType):
            # Nested collections already carry approximate contents. Preserve
            # their source alias without treating those contents as constants.
            return item
        raise exc.TracedArgNotSupported(
            "a non-numeric result from representative collection contents"
        )

    def truth_value(self) -> bool:
        if (
            self.origin.is_host()
            and (length := _native_record_length(self, truth=True)) is not None
        ):
            return bool(length)
        if self.origin.is_host() and _has_untraced_host_protocol(self, nested=False):
            _reject_untraced_host_protocol()
        if not self.contents_exact:
            raise NotImplementedError
        return bool(self.element_types)

    def tree_map(self, fn: Callable[[TypeInfo], object]) -> object:
        raise NotImplementedError


class SequenceType(CollectionType):
    # pyrefly: ignore [bad-override]
    element_types: list[TypeInfo] | tuple[TypeInfo, ...]
    record_choices: tuple[SequenceType, ...] = ()
    shape_sample: SequenceType | None = None

    def _runtime_integer(self, index: object, origin: Origin) -> SymIntType:
        # Rebuilding a shape from individual fields must keep the same
        # runtime-width treatment as passing the selected shape directly.
        sample = None
        if self.shape_sample is not None and type(index) is int:
            fields = self.shape_sample.element_types
            if -len(fields) <= index < len(fields):
                sample = fields[index].proxy()
                assert isinstance(sample, (int, torch.SymInt))
        return SymIntType(
            origin, CompileEnvironment.current().host_layout_field(sample)
        )

    @staticmethod
    def extremum(records: tuple[TypeInfo, ...], origin: Origin) -> SequenceType | None:
        """The possible results of host min/max, including equal-length records."""
        if len(records) < 2 or not isinstance(first := records[0], SequenceType):
            return None
        choices = tuple(
            record
            for record in records
            if type(record) is SequenceType
            and record.contents_exact
            and record.python_type is first.python_type
        )
        if len(choices) != len(records):
            return None
        # Python selects a whole record. The longest is only an example
        # for tracing calls, never a source of runtime lengths or fields.
        longest = max(choices, key=lambda r: len(r.element_types))
        selected = SequenceType(origin, longest.element_types, contents_exact=False)
        selected.record_choices = choices
        return selected

    def literal_extremum(self, maximum: bool) -> SequenceType | None:
        """Select the winning record only if Python compares plain fields."""
        better = operator.gt if maximum else operator.lt
        best, *rest = self.record_choices
        for candidate in rest:
            for a, b in zip(candidate.element_types, best.element_types, strict=False):
                if not isinstance(a, LiteralType) or not isinstance(b, LiteralType):
                    return None
                x, y = a.value, b.value
                if not (
                    type(x) in (int, bool, float)
                    and type(y) in (int, bool, float)
                    or type(x) is type(y)
                    and type(x) in (str, bytes)
                ):
                    return None
                if x is y or x == y:
                    continue
                if better(
                    cast("int | float | str | bytes", x),
                    cast("int | float | str | bytes", y),
                ):
                    best = candidate
                break
            else:
                left, right = len(candidate.element_types), len(best.element_types)
                if better(left, right):
                    best = candidate
        return best

    def __str__(self) -> str:
        start, *_, end = repr(self.element_types)
        if len(self.element_types) == 1 and self.python_type is tuple:
            end = ", )"
        items = ", ".join(map(str, self.element_types))
        return f"{type(self).__name__}({start}{items}{end})"

    def _maybe_tuple(self, x: list[_T]) -> tuple[_T, ...] | list[_T]:
        if isinstance(self.element_types, tuple):
            return tuple(x)
        return x

    def proxy(self) -> list[object] | tuple[object, ...]:
        if self.contains_approximate_contents():
            raise NotImplementedError
        return self._preserve_identity(
            self._maybe_tuple([x.proxy() for x in self.element_types])
        )

    def membership_container(self) -> object:
        return self.as_literal()

    def as_literal(self) -> list[object] | tuple[object, ...]:
        if not self.contents_exact:
            raise NotImplementedError
        return self._preserve_identity(
            self._maybe_tuple([x.as_literal() for x in self.element_types])
        )

    def unpack_record(
        self, count: int, star: int | None, origin: Origin
    ) -> list[TypeInfo]:
        """Type each target from the records that Python could unpack.

        Before a star, indices count from the front. After a star, they
        count from the end of each record. Keep the remaining list's own
        choices so a later length read does not see the longest example.
        """
        choices = tuple(
            r
            for r in self.record_choices
            if len(r.element_types) == count
            or (star is not None and len(r.element_types) >= count - 1)
        )
        if not choices:
            raise exc.FailedToUnpackTupleAssign(count, self)
        selected = copy.copy(self)
        selected.record_choices = choices
        items: list[TypeInfo] = []
        for i in range(count):
            if i == star:
                stop = i + 1 - count or None
                rest = tuple(
                    SequenceType(origin, list(r.element_types[i:stop])) for r in choices
                )
                longest = max(rest, key=lambda r: len(r.element_types))
                value = SequenceType(
                    origin, list(longest.element_types), contents_exact=False
                )
                value.record_choices = rest
                items.append(value)
            else:
                index = i - count if star is not None and i > star else i
                items.append(
                    selected.propagate_getitem(LiteralType(origin, index), origin)
                )
        return items

    def unpack(self) -> list[TypeInfo]:
        if self.record_choices:
            # Iteration and comprehensions can visit any candidate's
            # fields. The longest candidate supplies only the upper bound.
            return [
                self.propagate_getitem(LiteralType(self.origin, i), self.origin)
                for i in range(len(self.element_types))
            ]
        return [*self.element_types]

    def iterates_nothing(self) -> bool:
        return (
            not self.element_types and self.contents_exact and self.python_type is tuple
        )

    def populate_symbol_origins(self, origin: Origin) -> None:
        if self.record_choices:
            # The example's fields might not even exist at runtime.
            return
        for i, subtype in enumerate(self.element_types):
            subtype.populate_symbol_origins(GetItemOrigin(origin, i))

    def propagate_getitem(self, key: TypeInfo, origin: Origin) -> TypeInfo:
        if (
            self.record_choices
            and isinstance(key, LiteralType)
            and type(key.value) is int
        ):
            # In particular, -1 can refer to a different position in each
            # candidate. Never take the first field's type for another field.
            items = [
                r.element_types[key.value]
                for r in self.record_choices
                if -len(r.element_types) <= key.value < len(r.element_types)
            ]
            if not items:
                raise self.subscript_error(IndexError("index out of range"))
            kinds = {
                item.python_type
                for item in items
                if isinstance(item, (LiteralType, NumericType))
            }
            if (
                kinds
                and kinds <= {float, int, bool}
                and all(isinstance(item, (LiteralType, NumericType)) for item in items)
            ):
                kind = float if float in kinds else int if int in kinds else bool
                if kind is int and origin.is_host():
                    return self._runtime_integer(key.value, origin)
                return NumericType.subtype(kind).new_unbacked(origin)
            nested = SequenceType.extremum(tuple(items), origin)
            if nested is not None:
                return nested
            return functools.reduce(lambda a, b: a.merge(b), items)
        # Static iteration already supplies a literal index. An index
        # computed at runtime still needs a uniform element type.
        if self.python_type in (tuple, list) and isinstance(key, SymIntType):
            env = CompileEnvironment.current()
            if _symint_free_symbols(key.value) <= env.specialized_vars:
                # hl.specialize already guards these symbols. Retain the actual
                # selected element's value, identity and origin rather than the
                # representative type used for a genuinely dynamic index.
                return super().propagate_getitem(
                    LiteralType(key.origin, int(key.value)), origin
                )
            if not self.element_types:
                raise exc.TypeInferenceError("Cannot index empty sequence")
            first_type = self.element_types[0]
            if not all(type(e) is type(first_type) for e in self.element_types[1:]):
                raise exc.TypeInferenceError(
                    "Sequence indexing with non-literal index requires all elements to have the same type"
                )
            if origin.is_host():
                if not self.contents_exact:
                    return self._runtime_item(first_type, origin)
                # A runtime index can select any element. Merge their values,
                # layouts and storage owners just as for a host control-flow
                # join, instead of borrowing the first element's identity.
                selected = functools.reduce(
                    lambda left, right: left.merge(right), self.element_types
                )
                selected = copy.copy(selected)
                selected.origin = origin
                return selected
            return first_type

        return super().propagate_getitem(key, origin)

    def propagate_setitem(
        self, key: TypeInfo, value: TypeInfo, origin: Origin
    ) -> TypeInfo:
        if self.python_type is list and isinstance(key, SymIntType):
            if not self.element_types:
                raise exc.TypeInferenceError("Cannot index empty sequence")
            new_elements = [elem.merge(value) for elem in self.element_types]
            result = SequenceType(
                origin=origin,
                element_types=new_elements,
                contents_exact=self.contents_exact,
                original_value=self._original_identity,
            )
            result.length_projection_safe = self.length_projection_safe
            return result
        return super().propagate_setitem(key, value, origin)

    def merge(self, other: TypeInfo, var_name: str | None = None) -> TypeInfo:
        if isinstance(other, SequenceType):
            self_elements = self.element_types
            other_elements = other.element_types
            if len(self_elements) == len(other_elements):
                result = SequenceType(
                    origin=other.origin,
                    contents_exact=self.contents_exact and other.contents_exact,
                    original_value=self._merged_original(other),
                    element_types=self._maybe_tuple(
                        [
                            self_elements[i].merge(other_elements[i], var_name=var_name)
                            for i in range(len(self_elements))
                        ]
                    ),
                )
                result.length_projection_safe = (
                    self.length_projection_safe and other.length_projection_safe
                )
                return result
        return super().merge(other, var_name=var_name)

    def tree_map(
        self, fn: Callable[[TypeInfo], object]
    ) -> list[object] | tuple[object, ...]:
        return self._preserve_identity(
            self._maybe_tuple([x.tree_map(fn) for x in self.element_types])
        )


class _GeneratorIdentity:
    """Which generator a ``_GeneratorTuple`` is.  pytree keeps it
    as the context of the node, so that the copies of a generator that a
    branch or a loop on the device lifts are the same generator.  Any two
    compare equal: pytree compares the contexts of two trees to match their
    structure, and generators at the same places match."""

    __slots__ = ()

    def __eq__(self, other: object) -> bool:
        return isinstance(other, _GeneratorIdentity)

    def __hash__(self) -> int:
        return hash(_GeneratorIdentity)


# A tuple subclass keeps an attribute of its own only in a ``__dict__``:
# nonempty ``__slots__`` are not supported for it.
class _GeneratorTuple(tuple):  # noqa: SLOT001
    """Materialized device generator, with Python truth and identity.

    The elements still run at construction (KNOWN_GAPS.md,
    generator-expression-evaluated-where-it-is-written). Rebuilding
    this value through a pytree preserves its identity.
    """

    _identity: _GeneratorIdentity

    def __new__(
        cls, values: Iterable[object], identity: _GeneratorIdentity | None = None
    ) -> Self:
        result = super().__new__(cls, values)
        result._identity = _GeneratorIdentity() if identity is None else identity
        return result

    def __bool__(self) -> bool:
        return True

    def same_generator(self, other: object) -> bool:
        return isinstance(other, _GeneratorTuple) and other._identity is self._identity

    def __eq__(self, other: object) -> bool:
        return self.same_generator(other)

    def __ne__(self, other: object) -> bool:
        return not self.same_generator(other)

    def __hash__(self) -> int:
        return id(self._identity)


class GeneratorType(SequenceType):
    """Keep the identity of an eager device generator across proxy calls."""

    def __init__(
        self,
        origin: Origin,
        element_types: tuple[TypeInfo, ...],
        identity: _GeneratorIdentity | None = None,
    ) -> None:
        super().__init__(origin, element_types)
        self.identity = _GeneratorIdentity() if identity is None else identity

    def _maybe_tuple(self, x: list[_T]) -> _GeneratorTuple:
        return _GeneratorTuple(x, self.identity)

    def truth_value(self) -> bool:
        return True

    def propagate_unary(self, op: ast.unaryop, origin: Origin) -> TypeInfo:
        if isinstance(op, ast.Not):
            return LiteralType(origin, False)
        return super().propagate_unary(op, origin)

    def propagate_setitem(
        self, key: TypeInfo, value: TypeInfo, origin: Origin
    ) -> TypeInfo:
        raise exc.TypeInferenceError(
            "TypeError: 'generator' object does not support item assignment"
        )

    def merge(self, other: TypeInfo, var_name: str | None = None) -> TypeInfo:
        # Each pass constructs a fresh value. Keep aliases of this pass
        # together, including inside containers.
        if isinstance(other, GeneratorType):
            return other
        return super().merge(other, var_name)


class DictType(CollectionType):
    # pyrefly: ignore [bad-override]
    element_types: dict[str | int, TypeInfo]

    def __str__(self) -> str:
        items = ", ".join(f"{k!r}: {v!s}" for k, v in self.element_types.items())
        return f"{type(self).__name__}({{{items}}})"

    def proxy(self) -> dict[str | int, object]:
        if self.contains_approximate_contents():
            raise NotImplementedError
        return self._preserve_identity(
            {k: v.proxy() for k, v in self.element_types.items()}
        )

    def membership_container(self) -> object:
        if not self.contents_exact:
            raise NotImplementedError
        return self.element_types.keys()

    def as_literal(self) -> dict[str | int, object]:
        if not self.contents_exact:
            raise NotImplementedError
        return self._preserve_identity(
            {k: v.as_literal() for k, v in self.element_types.items()}
        )

    def unpack(self) -> list[TypeInfo]:
        return [TypeInfo.from_example(k, self.origin) for k in self.element_types]

    def populate_symbol_origins(self, origin: Origin) -> None:
        for k, subtype in self.element_types.items():
            subtype.populate_symbol_origins(GetItemOrigin(origin, k))

    def merge(self, other: TypeInfo, var_name: str | None = None) -> TypeInfo:
        if type(self) is type(other):
            assert isinstance(other, DictType)
            self_elements = self.element_types
            other_elements = other.element_types
            if set(self_elements.keys()) == set(other_elements.keys()):
                result = type(self)(
                    origin=other.origin,
                    contents_exact=self.contents_exact and other.contents_exact,
                    original_value=self._merged_original(other),
                    element_types={
                        key: self_elements[key].merge(
                            other_elements[key], var_name=var_name
                        )
                        for key in self_elements
                    },
                )
                result.length_projection_safe = (
                    self.length_projection_safe and other.length_projection_safe
                )
                return result
        return super().merge(other, var_name=var_name)

    def tree_map(self, fn: Callable[[TypeInfo], object]) -> dict[str | int, object]:
        return self._preserve_identity(
            {k: v.tree_map(fn) for k, v in self.element_types.items()}
        )


class ClassType(DictType):
    def membership_container(self) -> object:
        # Record fields are not membership keys. Only default tuple containment
        # over the same proved positional values can be evaluated here.
        identity = self._original_identity
        original = identity.value if identity is not None else None
        if (
            not self.contents_exact
            or not isinstance(original, tuple)
            or type(original).__contains__ is not tuple.__contains__
        ):
            raise NotImplementedError
        values = tuple(value.as_literal() for value in self.element_types.values())
        if len(values) != tuple.__len__(original) or any(
            value is not item
            for value, item in zip(values, tuple.__iter__(original), strict=True)
        ):
            # Custom field layouts or reconstructed contents do not establish
            # the tuple's actual positional values or their equality behavior.
            raise NotImplementedError
        return values

    def populate_symbol_origins(self, origin: Origin) -> None:
        for key, subtype in self.element_types.items():
            assert isinstance(key, str)
            subtype.populate_symbol_origins(AttributeOrigin(origin, key))

    def unpack(self) -> list[TypeInfo]:
        """Unpack a ClassType into its values (not field name strings).

        ClassType represents namedtuples and torch.return_types structseqs
        (e.g., torch.sort, torch.topk). In Python, unpacking these yields
        their values, not their field names::

            vals, indices = torch.sort(x)  # vals=tensor, indices=tensor

        DictType.unpack() returns keys (field name strings), which is wrong
        for tuple-like unpacking. This override returns the values instead.
        """
        return list(self.element_types.values())

    def propagate_attribute(self, attr: str, origin: AttributeOrigin) -> TypeInfo:
        try:
            return self.element_types[attr]
        except KeyError:
            desc = str(
                getattr(origin.value, "location", origin.value.__class__.__name__)
            )
            raise exc.TypeInferenceError(
                f"Attribute '{attr}' is not supported on {desc}"
            ) from None


class StackTensorType(ClassType):
    # pyrefly: ignore [bad-override]
    element_types: dict[str, TypeInfo]

    # pyrefly: ignore [bad-override]
    def proxy(self) -> StackTensor:
        with proxy_tensor.disable_proxy_modes_tracing():
            fake_mode = torch._C._unset_dispatch_mode(
                torch._C._TorchDispatchModeKey.FAKE
            )
            try:
                assert isinstance(self.element_types["tensor_like"], TensorType)
                assert isinstance(self.element_types["dev_ptrs"], TensorType)
                return StackTensor(
                    self.element_types["tensor_like"].proxy(),
                    self.element_types["dev_ptrs"].proxy(),
                )
            finally:
                assert fake_mode is not None
                torch._C._set_dispatch_mode(fake_mode)

    def _device_indexing_size(self, key: TypeInfo) -> list[int | torch.SymInt]:
        tensor_like_type = self.element_types["tensor_like"]
        assert isinstance(tensor_like_type, TensorType)
        size_like = tensor_like_type._device_indexing_size(key)

        dev_ptrs_type = self.element_types["dev_ptrs"]
        assert isinstance(dev_ptrs_type, TensorType)
        stack_size = list(dev_ptrs_type.fake_value.size())

        return stack_size + size_like

    def propagate_setitem(
        self, key: TypeInfo, value: TypeInfo, origin: Origin
    ) -> TypeInfo:
        if origin.is_host():
            warning(exc.TensorOperationInWrapper)
        else:
            lhs_shape = self._device_indexing_size(key)
            lhs_rank = len(lhs_shape)
            if isinstance(value, TensorType):
                rhs_rank = value.fake_value.ndim
                if lhs_rank != rhs_rank:
                    raise exc.RankMismatch(
                        lhs_rank,
                        rhs_rank,
                        f"LHS shape: {tuple(lhs_shape)}, RHS shape: {tuple(value.fake_value.shape)}",
                    )
            elif isinstance(value, (NumericType, LiteralType)):
                # Allow scalar assignment to tensor (broadcasts to tensor shape)
                pass
            else:
                raise exc.RequiresTensorInAssignment(value)
        return self

    def propagate_getitem(self, key: TypeInfo, origin: Origin) -> TypeInfo:
        if origin.is_host():
            warning(exc.TensorOperationInWrapper)

        assert isinstance(self.element_types["tensor_like"], TensorType)
        return TensorType(
            origin,
            self.element_types["tensor_like"]
            .proxy()
            .new_empty(self._device_indexing_size(key)),
        )


class AsyncCopyDescriptorType(ClassType):
    """Type of a Helion asynchronous remote-copy handle."""

    # pyrefly: ignore [bad-override]
    def proxy(self) -> object:
        from ..language.distributed_ops import AsyncCopyDescriptor

        return AsyncCopyDescriptor()

    def propagate_attribute(self, attr: str, origin: AttributeOrigin) -> TypeInfo:
        if attr in ("start", "wait", "wait_send", "wait_recv"):
            return _AsyncCopyDescriptorMethodType(origin, self, attr)
        return super().propagate_attribute(attr, origin)


class _AsyncCopyDescriptorMethodType(TypeInfo):
    descriptor_type: AsyncCopyDescriptorType
    method_name: str

    def __init__(
        self,
        origin: Origin,
        descriptor_type: AsyncCopyDescriptorType,
        method_name: str,
    ) -> None:
        super().__init__(origin)
        self.descriptor_type = descriptor_type
        self.method_name = method_name

    def propagate_call(
        self, args: tuple[TypeInfo, ...], kwargs: dict[str, TypeInfo], origin: Origin
    ) -> TypeInfo:
        if args or kwargs:
            raise exc.TypeInferenceError(
                f"AsyncCopyDescriptor.{self.method_name}() takes no arguments"
            )
        from ..language.distributed_ops import start_async_remote_copy_descriptor
        from ..language.distributed_ops import wait_async_remote_copy
        from ..language.distributed_ops import wait_recv_async_remote_copy
        from ..language.distributed_ops import wait_send_async_remote_copy

        descriptor_ops = {
            "start": start_async_remote_copy_descriptor,
            "wait": wait_async_remote_copy,
            "wait_send": wait_send_async_remote_copy,
            "wait_recv": wait_recv_async_remote_copy,
        }
        result = CallableType(origin, descriptor_ops[self.method_name]).propagate_call(
            (self.descriptor_type,), {}, origin
        )
        assert result is not None
        return result

    def merge(self, other: TypeInfo, var_name: str | None = None) -> TypeInfo:
        if (
            isinstance(other, _AsyncCopyDescriptorMethodType)
            and self.method_name == other.method_name
        ):
            return self
        return super().merge(other, var_name=var_name)


class SliceType(CollectionType):
    # pyrefly: ignore [bad-override]
    element_types: slice

    @property
    def lower(self) -> TypeInfo:
        return self.element_types.start

    @property
    def upper(self) -> TypeInfo:
        return self.element_types.stop

    @property
    def step(self) -> TypeInfo:
        return self.element_types.step

    def __str__(self) -> str:
        return f"{type(self).__name__}({self.lower!s}:{self.upper!s}:{self.step!s})"

    def proxy(self) -> slice:
        return slice(self.lower.proxy(), self.upper.proxy(), self.step.proxy())

    def as_literal(self) -> slice:
        # These bounds may be representative. Collection slicing separately
        # carries contents_exact; literal Python descriptors retain their
        # existing type-propagation behavior.
        return slice(
            self.lower.as_literal(), self.upper.as_literal(), self.step.as_literal()
        )

    def unpack(self) -> list[TypeInfo]:
        return [self.lower, self.upper, self.step]

    def merge(self, other: TypeInfo, var_name: str | None = None) -> TypeInfo:
        if isinstance(other, SliceType):
            self_elements = self.element_types
            other_elements = other.element_types
            return SliceType(
                origin=other.origin,
                contents_exact=self.contents_exact and other.contents_exact,
                element_types=slice(
                    self_elements.start.merge(other_elements.start, var_name=var_name),
                    self_elements.stop.merge(other_elements.stop, var_name=var_name),
                    self_elements.step.merge(other_elements.step, var_name=var_name),
                ),
            )
        return super().merge(other, var_name=var_name)

    def tree_map(self, fn: Callable[[TypeInfo], object]) -> slice:
        return slice(
            self.lower.tree_map(fn), self.upper.tree_map(fn), self.step.tree_map(fn)
        )


def tensor_may_have_many_elements(tensor: torch.Tensor) -> bool:
    """Whether ``tensor`` is not known to hold exactly one element (a tile's
    extent is a block size, which may exceed 1)."""
    env = CompileEnvironment.current()
    return not all(env.known_equal(size, 1) for size in tensor.shape)


def _is_size_backed_float(value: object) -> bool:
    """Retain shape expressions without treating runtime float data as a size."""
    if not isinstance(value, torch.SymFloat) or not CompileEnvironment.has_current():
        return False
    expression = value._sympy_()
    # These nodes preserve Python conversion/division instead of algebraically
    # simplifying ordered IEEE arithmetic. Add/Sub/Mul must retain their host
    # value: even size-derived floats can round before cancellation.
    if not isinstance(expression, (ToFloat, IntTrueDiv, FloatTrueDiv)):
        return False
    symbols = expression.free_symbols
    sources = CompileEnvironment.current().shape_env.var_to_sources
    return bool(symbols) and all(
        isinstance(symbol, sympy.Symbol)
        and any(
            isinstance(source, TensorPropertySource)
            and source.prop is TensorProperty.SIZE
            for source in sources.get(symbol, ())
        )
        for symbol in symbols
    )


def _preserve_host_float_operation(
    result: object, op: ast.AST, operands: tuple[object, ...]
) -> object:
    # These operations cannot raise for exact float operands. Integer literals
    # also need a finite float conversion; symbolic integers have no such proof.
    # Division is handled separately, with a guard on the loop or branch.
    operator = next(
        (
            kind
            for kind in (ast.Add, ast.Sub, ast.Mult, ast.UAdd, ast.USub)
            if isinstance(op, kind)
        ),
        None,
    )
    if (
        operator is None
        or _is_size_backed_float(result)
        or not any(isinstance(value, torch.SymFloat) for value in operands)
        or not CompileEnvironment.has_current()
    ):
        return result
    computed = host_float_operation(operator, operands)
    return result if computed is None else computed


_INTEGER_BITWISE_OPS = {
    "BitwiseFn_bitwise_and": ast.BitAnd,
    "BitwiseFn_bitwise_or": ast.BitOr,
    "BitwiseFn_bitwise_xor": ast.BitXor,
}


def _host_number(
    expr: sympy.Basic, *, integer: bool = False
) -> Origin | int | float | None:
    """A host operand that can be evaluated without a device value.

    Arithmetic on integers may precede a division. Keep those operations
    integral, especially for a negation of an argument above 2**53.
    """
    host = HostFunction.current()
    expr = host.compiler_state.invariant_floats.get(expr, expr)
    if (info := host.expr_to_origin.get(expr)) and info.origin.is_host():
        return info.origin
    if info is not None and isinstance(info.origin, BlockSizeOrigin):
        # An ordinary tile width is a config constant or a value the
        # host supplies. Do not assume the same of a reduction or grid.
        source = (
            CompileEnvironment.current()
            .block_sizes[info.origin.block_id]
            .block_size_source
        )
        if isinstance(source, LoopSpecBlockSizeSource) or (
            isinstance(source, FixedBlockSizeSource) and not source.grid_step
        ):
            return ConfiguredBlockSizeOrigin(info.origin.block_id)
    if isinstance(expr, sympy.Integer):
        return int(expr)
    if isinstance(expr, sympy.Float):
        return float(expr)
    if isinstance(expr, (IntTrueDiv, FloatTrueDiv, FloorDiv, PythonMod)):
        integral = isinstance(expr, (IntTrueDiv, FloorDiv))
        left, right = (_host_number(arg, integer=integral) for arg in expr.args)
        if left is None or right is None:
            return None
        if isinstance(expr, PythonMod):
            return ScalarArithmeticOrigin(ast.Mod, (left, right))
        if isinstance(expr, FloorDiv):
            return ScalarArithmeticOrigin(ast.FloorDiv, (left, right))
        return ScalarArithmeticOrigin(ast.Div, (left, right))
    if isinstance(expr, ToFloat):
        original = _host_number(expr.args[0], integer=True)
        if original is not None:
            return ScalarArithmeticOrigin(ast.Mult, (original, 1.0))
    if isinstance(expr, sympy.Pow):
        # SymPy collects repeated factors into powers. Keep integer
        # products exact, but never evaluate a dynamic exponent here.
        base, exponent = expr.args
        if (
            isinstance(exponent, sympy.Integer)
            and 0 <= int(exponent) <= 64
            and (integer or base.is_integer)  # pyrefly: ignore [missing-attribute]
        ):
            if (arg := _host_number(base)) is not None:
                return ScalarArithmeticOrigin(ast.Pow, (arg, int(exponent)))
    if (
        isinstance(expr, (sympy.Abs, sympy.Min, sympy.Max, TorchMin, TorchMax))
        and (integer or expr.is_integer)  # pyrefly: ignore [missing-attribute]
    ):
        # A compound width can change sign with the selected config.
        # Bind the original builtins even with a parameter named "max".
        name = type(expr).__name__.lower()
        arguments = tuple(map(_host_number, expr.args))
        if None not in arguments:
            return ScalarArithmeticOrigin(
                host.import_from_module(vars(builtins), name),
                cast("tuple[Origin | int | float, ...]", arguments),
                integer=True,
            )
    if integer:
        # These opaque PyTorch functions have no integer assumption.
        # Only replay them inside an integer operand of a division.
        bitwise = _INTEGER_BITWISE_OPS.get(type(expr).__name__)
        if bitwise is not None:
            left, right = (_host_number(arg, integer=True) for arg in expr.args)
            if left is not None and right is not None:
                return ScalarArithmeticOrigin(bitwise, (left, right), integer=True)
    if isinstance(expr, (sympy.Add, sympy.Mul)) and (integer or expr.is_integer):  # pyrefly: ignore [missing-attribute]
        op = ast.Add if isinstance(expr, sympy.Add) else ast.Mult
        left = _host_number(expr.args[0], integer=True)
        for arg in expr.args[1:]:
            if left is None or (right := _host_number(arg, integer=True)) is None:
                return None
            left = ScalarArithmeticOrigin(op, (left, right))
        return left
    return None


def _guarded_operand(host: HostFunction, value: object) -> bool:
    if not isinstance(value, (torch.SymFloat, torch.SymInt)):
        return False
    expr = value._sympy_()
    original = host.compiler_state.invariant_floats.get(expr, expr)
    info = host.expr_to_origin.get(original)
    return info is not None and guarded_arithmetic(info.origin)


def host_float_operation(
    operator: type[ast.operator | ast.unaryop], operands: tuple[object, ...]
) -> torch.SymFloat | None:
    """``operator`` over host floats and numbers as a scalar that the host
    computes: a fresh symbol whose origin is the operation, a tunable one
    when its operands are.  None when an operand has no host origin (a
    value of the device loop) or there is no host function."""
    try:
        host = HostFunction.current()
    except NoCurrentFunction:
        return None
    # Only a division or an operation on its result needs the extended
    # operand set. Keep other integer arithmetic (e.g. n // m + s) on the
    # device, and don't change the handling of tunables or loop carries.
    state = host.compiler_state
    division = operator in (ast.Div, ast.FloorDiv)
    if not division and state.scalar_quotients:
        division = any(_guarded_operand(host, value) for value in operands)
    origins: list[Origin | int | float | bool] = []
    for value in operands:
        if division and isinstance(value, (torch.SymFloat, torch.SymInt)):
            number = _host_number(
                value._sympy_(), integer=isinstance(value, torch.SymInt)
            )
            if number is None:
                return None
            origins.append(number)
        elif isinstance(value, torch.SymFloat):
            info = host.expr_to_origin.get(value._sympy_())
            if info is None or not info.origin.is_host():
                return None
            origins.append(info.origin)
        elif type(value) in (float, int, bool):
            if type(value) is int:
                try:
                    float(value)
                except OverflowError:
                    return None
            origins.append(cast("int | float | bool", value))
        else:
            return None
    origin = ScalarArithmeticOrigin(operator, tuple(origins))
    key = None
    if division:
        key = (
            operator,
            *(
                v._sympy_()
                if isinstance(v, (torch.SymInt, torch.SymFloat))
                else repr(v)
                for v in operands
            ),
        )
        if key in state.scalar_quotients:
            return state.scalar_quotients[key]
    result = SymFloatType.new_unbacked(origin).value
    if key is not None:
        state.scalar_quotients[key] = result
        state.quotient_operations[result._sympy_()] = (
            operator,
            tuple(sympy.sympify(v) for v in operands),
        )
    CompileEnvironment.current().preserve_tunable_float_provenance(result, operands)
    host.expr_to_origin[result._sympy_()] = SymbolOrigin(origin)
    return result


def specialize_quotient(value: _T) -> _T:
    """Recover the Python integer for a compile-time consumer of int(q).

    Keep the positional static_ranges slots that grid and tile used to
    have. Like sequence selection and unrolling, these need the actual
    integers in both type propagation and tracing. Guard the original
    inputs, never a proxy hint for a tunable, a loop carry or a device value.
    """
    if not isinstance(value, (torch.SymInt, tuple, list)):
        return value
    state = HostFunction.current().compiler_state
    if not state.explicit_integers:
        return value
    if isinstance(value, (tuple, list)):
        return cast("_T", tree_map_only(torch.SymInt, specialize_quotient, value))
    expr = value._sympy_()
    if not expr.free_symbols or not expr.free_symbols <= state.explicit_integers.keys():
        return value
    env = CompileEnvironment.current()
    bound = expr.xreplace(shape_env_var_hints(env.shape_env))
    if not isinstance(bound, sympy.Integer):
        return value
    for symbol in expr.free_symbols:
        inputs = state.explicit_integers[symbol]
        if inputs is None:
            raise exc.ShapeSpecializingCall
        env.specialized_vars.update(inputs)
    return cast("_T", int(bound))


def _can_key_quotient_input(source: Source) -> bool:
    """Only sources that a binding key can read from a kernel argument."""
    if isinstance(source, TensorPropertySource):
        return source.prop in (
            TensorProperty.SIZE,
            TensorProperty.STRIDE,
        ) and _is_supported_tensor_input_source(source.base)
    return _is_supported_tensor_input_source(source)


def _record_quotient_hint(symbol: sympy.Symbol, expr: sympy.Basic) -> None:
    """Provide the actual int(q) to static consumers, never the generic
    unbacked placeholder. The guards of any implicit read are processed
    by CompilerState.guard_quotient_hints after tracing.
    """
    host = HostFunction.current()
    state = host.compiler_state
    if symbol in state.explicit_integers:
        return
    state.explicit_integers[symbol] = None
    env = CompileEnvironment.current()
    hints = shape_env_var_hints(env.shape_env)
    inputs: set[sympy.Symbol] = set()

    @functools.cache
    def number(part: sympy.Basic) -> int | float | None:
        part = state.invariant_floats.get(part, part)
        if isinstance(part, sympy.Float):
            return float(part)
        if isinstance(part, ToFloat):
            original = number(part.args[0])
            return None if original is None else float(original)
        if part in state.quotient_operations:
            op, args = state.quotient_operations[part]
        elif isinstance(part, (IntTrueDiv, FloatTrueDiv)):
            op, args = ast.Div, part.args
        else:
            replacements = {}
            for source in part.free_symbols:
                if not isinstance(source, sympy.Symbol):
                    return None
                if source in state.explicit_integers:
                    dependencies = state.explicit_integers[source]
                    if dependencies is None:
                        return None
                    inputs.update(dependencies)
                elif (info := host.expr_to_origin.get(source)) and isinstance(
                    info.origin, BlockSizeOrigin
                ):
                    block = env.block_sizes[info.origin.block_id].block_size_source
                    if (
                        not isinstance(block, FixedBlockSizeSource)
                        or type(block.value) is not int
                        or block.factor_config_key is not None
                    ):
                        return None
                    replacements[source] = sympy.Integer(block.value)
                    continue
                elif (
                    source in hints
                    and (sources := env.shape_env.var_to_sources.get(source))
                    and _can_key_quotient_input(sources[0])
                ):
                    inputs.add(source)
                else:
                    # Binding a captured integer to a local can replace its
                    # global origin. Match the captured symbol itself. A
                    # global tensor's size or stride has no such literal.
                    literal = next(
                        (
                            value
                            for proxy, value in env.fragment_global_literals.values()
                            if type(value) is int and proxy.node._expr == source
                        ),
                        None,
                    )
                    if literal is None:
                        return None
                    replacements[source] = sympy.Integer(literal)
                    continue
                replacements[source] = hints[source]
            resolved = part.xreplace(replacements)
            return int(resolved) if isinstance(resolved, sympy.Integer) else None
        values = tuple(map(number, args))
        if None in values:
            return None
        result = (
            _eval_unary_impl(op(), values[0])
            if issubclass(op, ast.unaryop)
            else _eval_binary_op(op(), values[0], values[1])
        )
        return cast("int | float", result)

    # Arithmetic in a skipped device branch need not succeed.
    try:
        result = number(expr)
        if result is None:
            return
        hint = int(result)
    except (ArithmeticError, ValueError):
        return
    hints[symbol] = sympy.Integer(hint)
    state.explicit_integers[symbol] = frozenset(inputs)


def _exact_block_truncation(magnitude: sympy.Expr) -> bool:
    """When does dividing a width as an integer preserve Python truncation?

    For 0 <= a < 2**53, rounding a / b to double moves it by less
    than 1 / b, too little to cross an integer boundary. A scaled
    width can exceed that limit even for a very small tile.
    """
    if not _is_scaled_block_extent(magnitude):
        return False
    (symbol,) = magnitude.free_symbols
    origin = HostFunction.current().expr_to_origin[symbol].origin
    assert isinstance(origin, BlockSizeOrigin)
    env = CompileEnvironment.current()
    source = env.block_sizes[origin.block_id].block_size_source
    if isinstance(source, FixedBlockSizeSource):
        if type(source.value) is not int or source.factor_config_key is not None:
            return False
        width = source.value
    else:
        # Keep ordinary shape relations such as sym_int(block_size / 2).
        # A backend without a tile limit needs the configured value for
        # a multiplied width.
        if not magnitude.has(sympy.Mul):
            return True
        width = env.backend.max_tensor_numel
        if width is None:
            return False
    # _is_scaled_block_extent permits only monotone integer operations.
    return int(magnitude.xreplace({symbol: sympy.Integer(width)})) < 2**53


def device_scalar_conversion(
    fn: object, args: Sequence[object], kwargs: dict[str, object]
) -> torch.SymInt | torch.SymFloat | torch.SymBool | int | None:
    """Preserve the scalar conversion before PyTorch simplifies the operand.

    TruncToInt(IntTrueDiv(...)) simplifies to FloorDiv, and PythonMod
    advertises an integer result even for a SymFloat. Neither rewrite
    implements Python's truncation. Do this in both typing and tracing.
    """
    if len(args) != 1 or kwargs:
        return None
    value = args[0]
    if fn is int and isinstance(value, torch.SymInt) and _live_size(value):
        # A device-selected size is already integral. Python's int would
        # bind it to its backing width, also specializing subsequent reads.
        return value
    if not isinstance(value, torch.SymFloat):
        return None
    explicit_int = fn is int
    if explicit_int or fn is torch.sym_int:
        fn = math.trunc
    if not any(
        fn is op for op in (math.trunc, math.floor, math.ceil, round, float, bool)
    ):
        return None
    host = HostFunction.current()
    env = CompileEnvironment.current()
    expr = value._sympy_()
    expr = host.compiler_state.invariant_floats.get(expr, expr)
    info = host.expr_to_origin.get(expr)
    if fn is float or fn is bool:
        # A lifted quotient has no trace-time hint. Neither conversion
        # should ask Python to specialize it to the first call's number.
        if (
            info
            and isinstance(info.origin, ScalarArithmeticOrigin)
            and info.origin.guarded
        ):
            if fn is float:
                return value
            return cast(
                "torch.SymBool | bool",
                _eval_compare(ast.NotEq(), value, 0, device=True),
            )
        return None
    operand: Origin
    if isinstance(expr, IntTrueDiv) and fn is math.trunc and not explicit_int:
        numerator, divisor = expr.args
        if (
            isinstance(divisor, sympy.Integer)
            and divisor
            and isinstance(numerator, sympy.Expr)
        ):
            # Preserve the symbolic size relation of a width used for
            # reshaping or indexing. For a negative quotient divide the
            # positive magnitude and negate the result. Shifted widths
            # of unknown sign take the configured value below.
            if contains_only_block_size_symbols(numerator):
                positive = (
                    -numerator if numerator.could_extract_minus_sign() else numerator
                )
                if _exact_block_truncation(positive):
                    if (positive != numerator) == (int(divisor) < 0):
                        return None
                    quotient = -cast("sympy.Expr", FloorDiv(positive, abs(divisor)))
                    return cast(
                        "torch.SymInt",
                        env.shape_env.create_symintnode(quotient, hint=None),
                    )
    if info is not None and info.origin.is_host():
        operand = info.origin
        if not env.backend._rounds_scalars_on_host and not (
            isinstance(operand, ScalarArithmeticOrigin) and operand.guarded
        ):
            return None
    elif isinstance(expr, (IntTrueDiv, PythonMod, FloatTrueDiv)) and (
        env.backend._rounds_scalars_on_host
        or env.backend.uses_triton_compiler
        and isinstance(expr, (FloatTrueDiv, IntTrueDiv))
        or fn is math.trunc
        and isinstance(expr, (IntTrueDiv, PythonMod))
    ):
        number = _host_number(expr)
        if not isinstance(number, Origin):
            return None
        operand = number
    else:
        return None
    module = builtins if fn is round else math
    function = host.import_from_module(
        vars(module), cast("Callable[..., object]", fn).__name__
    )
    origin = ScalarRoundingOrigin(function, operand)
    result = env.cached_create_unbacked_symint(
        ("scalar_rounding", fn, expr, explicit_int)
    )
    symbol = result.node._expr
    assert isinstance(symbol, sympy.Symbol)
    if explicit_int:
        _record_quotient_hint(symbol, expr)
        if host.compiler_state.explicit_integers[symbol] == frozenset():
            # Only literals and fixed tile widths. Preserve Python's int
            # for every consumer, with no wrapper or kernel argument.
            return int(shape_env_var_hints(env.shape_env)[symbol])
    host.expr_to_origin[symbol] = SymbolOrigin(origin)
    return result


def _eval_unary(op: ast.unaryop, value: object) -> object:
    if isinstance(value, torch.SymInt) and CompileEnvironment.has_current():
        CompileEnvironment.current().key_scalar_zero(value)
    result = _eval_unary_impl(op, value)
    result = _preserve_host_float_operation(result, op, (value,))
    if CompileEnvironment.has_current():
        return CompileEnvironment.current().record_fragment_global_operation(
            result, _eval_unary_impl, op, (value,)
        )
    return result


def _eval_unary_impl(op: ast.unaryop, value: object) -> object:
    if isinstance(op, ast.Not):
        # ``not`` would call bool() and guard a symbolic value on its hint.
        if isinstance(value, torch.SymBool):
            return torch.sym_not(value)
        if isinstance(value, (torch.SymInt, torch.SymFloat)):
            return value == 0
        return not value
    if isinstance(op, ast.UAdd):
        # pyrefly: ignore [unsupported-operation]
        return +value
    if isinstance(op, ast.USub):
        # pyrefly: ignore [unsupported-operation]
        return -value
    if isinstance(op, ast.Invert):
        # pyrefly: ignore [unsupported-operation]
        return ~value
    raise AssertionError(f"{type(op).__name__} unknown unary op")


def _eval_binary(
    op: ast.operator, left: object, right: object, *, device: bool = True
) -> object:
    # A bare extent divided by a positive literal needs only a
    # nonnegative numerator. Keep derived block sizes like n // 2
    # unkeyed. A shifted numerator (n - 1) can change sign at zero.
    if not (
        isinstance(op, (ast.FloorDiv, ast.Mod))
        and isinstance(left, torch.SymInt)
        and isinstance(left.node.expr, sympy.Symbol)
        and type(right) is int
        and right > 0
    ):
        _key_scalar_operands(left, right)
    if (
        device
        and isinstance(op, (ast.Mod, ast.FloorDiv))
        and isinstance(left, torch.SymInt)
        and isinstance(right, (int, torch.SymInt))
        and CompileEnvironment.has_current()
        and (info := HostFunction.current().expr_to_origin.get(left._sympy_()))
        and integer_arithmetic(info.origin)
        and (rhs := _host_number(sympy.sympify(right))) is not None
    ):
        # A launcher integer may be narrower than the rounded result.
        # Divide or take its remainder before passing it to the device.
        result = CompileEnvironment.current().cached_create_unbacked_symint(
            ("rounded_divmod", type(op), left._sympy_(), sympy.sympify(right))
        )
        host = HostFunction.current()
        explicit = host.compiler_state.explicit_integers
        symbol = result.node._expr
        assert isinstance(symbol, sympy.Symbol)
        kind = ast.Mod if isinstance(op, ast.Mod) else ast.FloorDiv
        right_expr = sympy.sympify(right)
        if left._sympy_() in explicit and right_expr.free_symbols <= explicit.keys():
            # Record the operation before any symbolic simplification.
            # Both inputs may be explicit int(q) values. Their hints and
            # binding dependencies are needed together at a static read.
            host.compiler_state.quotient_operations[symbol] = (
                kind,
                (left._sympy_(), right_expr),
            )
            _record_quotient_hint(symbol, symbol)
        host.expr_to_origin[symbol] = SymbolOrigin(
            ScalarArithmeticOrigin(
                kind,
                (info.origin, rhs),
                integer=True,
            )
        )
        return result
    if (
        device
        and isinstance(op, (ast.Div, ast.FloorDiv))
        and isinstance(left, (int, float, torch.SymInt, torch.SymFloat))
        and isinstance(right, (int, float, torch.SymInt, torch.SymFloat))
        and (
            isinstance(left, (torch.SymInt, torch.SymFloat))
            or isinstance(right, (torch.SymInt, torch.SymFloat))
        )
        and CompileEnvironment.has_current()
        and (
            (env := CompileEnvironment.current()).backend._lift_host_division
            or (
                env.backend.host_tunable_math
                and isinstance(right, (torch.SymInt, torch.SymFloat))
                and env.is_tunable_expr(right._sympy_())
            )
        )
    ):
        # SymFloat.__floordiv__ traces float(floor(s / r)), losing the
        # remainder correction and the sign of zero. And converting the
        # operands of integer / to double first loses bits above 2**53.
        floating = isinstance(left, (float, torch.SymFloat)) or isinstance(
            right, (float, torch.SymFloat)
        )
        if floating == isinstance(op, ast.FloorDiv) and not (
            isinstance(left, torch.SymInt)
            and type(right) is int
            and contains_only_block_size_symbols(cast("sympy.Expr", left._sympy_()))
        ):
            computed = host_float_operation(
                ast.FloorDiv if floating else ast.Div, (left, right)
            )
            if computed is not None:
                return CompileEnvironment.current().record_fragment_global_operation(
                    computed, _eval_binary_impl, op, (left, right)
                )
    result = _eval_binary_impl(op, left, right)
    result = _preserve_host_float_operation(result, op, (left, right))
    if CompileEnvironment.has_current():
        return CompileEnvironment.current().record_fragment_global_operation(
            result, _eval_binary_impl, op, (left, right)
        )
    return result


def _key_scalar_operands(
    left: object, right: object, *, comparison: bool = False
) -> None:
    if (
        (isinstance(left, torch.SymInt) or isinstance(right, torch.SymInt))
        and not isinstance(left, torch.Tensor)
        and not isinstance(right, torch.Tensor)
        and CompileEnvironment.has_current()
    ):
        CompileEnvironment.current().key_scalar_zero(left, right, offsets=comparison)


def _symbool_operand_guards(
    left: object, right: object
) -> contextlib.AbstractContextManager[None]:
    """Suppress shape guards for an operation between a SymBool and a tensor.

    The tensor op converts the SymBool with ``bool()``, which guards on its
    hint (and specializes a tunable it depends on). Neither the traced op,
    which keeps the symbol, nor the result's dtype and shape depend on that
    value."""
    for scalar, other in ((left, right), (right, left)):
        if isinstance(scalar, torch.SymBool) and isinstance(other, torch.Tensor):
            return CompileEnvironment.current().shape_env.suppress_guards()
    return contextlib.nullcontext()


def _compares_loop_symbol(value: object) -> bool:
    """Whether ``value`` is a symbolic bool whose expression names a symbol
    that a device loop makes: a grid index, or a tile's begin, end, id or
    count.

    Such a symbol is unbacked, and its hint is a placeholder: no index, no
    position and no count of any loop.  A Python conversion of the bool
    evaluates it at that hint while the kernel is traced, and the kernel
    then computes with the result in every tile: ``int(bool)``, which torch
    also takes where a SymBool stands in ``+``, ``-`` or ``*``, and
    ``bool()``, which ``any``, ``all``, ``in`` and an ``if`` in a called
    function take."""
    return isinstance(value, torch.SymBool) and _names_loop_symbol(value)


def _names_loop_symbol(value: object) -> bool:
    """Whether ``value`` is a symbolic number or bool of the kernel being
    compiled whose expression names a loop symbol."""
    if (
        not isinstance(value, (torch.SymBool, torch.SymInt, torch.SymFloat))
        or not CompileEnvironment.has_current()
    ):
        return False
    if (
        getattr(value.node, "shape_env", None)
        is not CompileEnvironment.current().shape_env
    ):
        # A value of another trace: its symbols may have the names of this
        # kernel's.  (A node of another kind has no shape environment.)
        return False
    try:
        origins = HostFunction.current().expr_to_origin
    except NoCurrentFunction:
        return False
    return any(
        (info := origins.get(symbol)) is not None
        and isinstance(info.origin, GridOrigin)
        for symbol in value._sympy_().free_symbols
    )


def _refuse_conversion_of_loop_symbol_bool(what: str) -> NoReturn:
    raise exc.TypeInferenceError(
        f"{what} not supported on a bool that compares a loop symbol (a grid "
        "index, or a tile's begin, end, id or count) in device code: Python "
        "takes the bool as a number or a truth value while the kernel is "
        "traced, at a placeholder for the symbol and not at each tile's "
        "value. Select between the two results with an `if` on the "
        "comparison, or use the comparison beside a tensor of the tile "
        "(`x[tile] * (tile.begin == 0)`)"
    )


def _refuse_number_of_loop_symbol(what: str) -> NoReturn:
    raise exc.TypeInferenceError(
        f"{what} not supported on a number computed from a loop symbol (a "
        "grid index, or a tile's begin, end, id or count) in device code "
        "where Python takes its value: that runs while the kernel is traced, "
        "at a placeholder for the symbol and not at each tile's value. "
        "Compute with the symbolic number itself (`x[tile] + tile.begin`, "
        "`x[tile] + tile.begin * 1.5`), which the kernel evaluates in each "
        "tile"
    )


@contextlib.contextmanager
def _loop_symbol_bool_conversions_refused(what: str) -> Iterator[None]:
    """Refuse Python's ``int()`` and ``bool()`` of a bool that compares a
    loop symbol while a function the kernel calls runs on proxies, or a
    membership test or a ``==`` of two sequences, whichever way they are
    reached (``sum``, ``torch.sym_int``, ``operator.add``, ``any``, an ``if``
    in a helper, also on a comparison the function makes itself from the
    symbol).  A tensor operation does not convert through these two
    methods: it is traced and keeps the symbol.  A conversion that torch
    makes outside Python (a guard inside an operator's implementation) is
    not seen here.

    The loop symbol itself, and a number computed from it, is refused the
    same way where Python takes its value: ``int()`` of the symbolic int
    (``int(tile.begin)``, ``int(tile.end - tile.begin)``), which also
    answers ``int()`` of a symbolic float (``int(tile.begin * 1.5)``: torch
    truncates the float and asks the int), and ``float()`` and ``bool()`` of
    the symbolic float (``float(tile.begin / 2)``, ``math.sqrt`` of one).
    ``int()`` of a grid index replaces the index by its placeholder in the
    whole kernel, loads and stores included.  What keeps the number
    symbolic is not refused (``round()``, ``torch.sym_int``, ``math.floor``,
    ``math.ceil``, ``math.trunc``, ``min`` and ``max`` with a number).

    The methods of ``torch.SymBool``, ``torch.SymInt`` and ``torch.SymFloat``
    are replaced for the duration of the call only, and restored when it
    returns or raises; every other symbolic value goes to torch's own
    method.  The replacements leave no frame in the provenance of a guard
    that the method records (``symbolic_method_checks``): a helper's test
    of a tunable is still read as the kernel's own."""

    def of_bool(value: torch.SymBool) -> None:
        if _compares_loop_symbol(value):
            _refuse_conversion_of_loop_symbol_bool(what)

    def of_number(value: torch.SymInt | torch.SymFloat) -> None:
        if _names_loop_symbol(value):
            _refuse_number_of_loop_symbol(what)

    bool_int = checked_first(torch.SymBool.__int__, of_bool)
    bool_bool = checked_first(torch.SymBool.__bool__, of_bool)
    int_int = checked_first(torch.SymInt.__int__, of_number)
    float_float = checked_first(torch.SymFloat.__float__, of_number)
    float_bool = checked_first(torch.SymFloat.__bool__, of_number)
    with (
        replaced_in_this_thread(torch.SymBool, "__int__", bool_int),
        replaced_in_this_thread(torch.SymBool, "__bool__", bool_bool),
        replaced_in_this_thread(torch.SymInt, "__int__", int_int),
        replaced_in_this_thread(torch.SymFloat, "__float__", float_float),
        replaced_in_this_thread(torch.SymFloat, "__bool__", float_bool),
    ):
        yield


def _eval_binary_impl(op: ast.operator, left: object, right: object) -> object:
    if isinstance(op, (ast.Add, ast.Sub, ast.Mult)):
        # torch promotes a SymBool in these three with ``int(bool)``.  Beside
        # a tensor the op is traced and keeps the symbol.
        for value, other in ((left, right), (right, left)):
            if not isinstance(other, torch.Tensor) and _compares_loop_symbol(value):
                _refuse_conversion_of_loop_symbol_bool(type(op).__name__)
    with _symbool_operand_guards(left, right):
        return _eval_binary_op(op, left, right)


def _eval_binary_op(op: ast.operator, left: object, right: object) -> object:
    if isinstance(op, ast.Add):
        # pyrefly: ignore [unsupported-operation]
        return left + right
    if isinstance(op, ast.Sub):
        # pyrefly: ignore [unsupported-operation]
        return left - right
    if isinstance(op, ast.Mult):
        # pyrefly: ignore [unsupported-operation]
        return left * right
    if isinstance(op, ast.Div):
        # pyrefly: ignore [unsupported-operation]
        return left / right
    if isinstance(op, ast.FloorDiv):
        # pyrefly: ignore [unsupported-operation]
        return left // right
    if isinstance(op, ast.Mod):
        # pyrefly: ignore [unsupported-operation]
        return left % right
    if isinstance(op, ast.Pow):
        # pyrefly: ignore [unsupported-operation]
        return left**right
    if isinstance(op, ast.LShift):
        # pyrefly: ignore [unsupported-operation]
        return left << right
    if isinstance(op, ast.RShift):
        # pyrefly: ignore [unsupported-operation]
        return left >> right
    if isinstance(op, ast.BitOr):
        # pyrefly: ignore [unsupported-operation]
        return left | right
    if isinstance(op, ast.BitXor):
        # pyrefly: ignore [unsupported-operation]
        return left ^ right
    if isinstance(op, ast.BitAnd):
        # pyrefly: ignore [unsupported-operation]
        return left & right
    if isinstance(op, ast.MatMult):
        # pyrefly: ignore [unsupported-operation]
        return left @ right
    raise AssertionError(f"{type(op).__name__} unknown binary op")


_PLAIN_VALUES = (int, float, bool, str, type(None))


def _item_pairs(left: object, right: object) -> list[tuple[object, object]] | None:
    """The pairs whose ``==`` Python may ask to decide ``left == right``, or
    None when the two are unequal whatever a symbol's value.

    Two tuples, or two lists, are compared item by item, nested ones
    included.  One object equals itself without being asked, and so do two
    equal plain Python values: such a pair is left out.  Two plain values
    that differ, a tuple beside a list, two sequences of other lengths and a
    sequence beside a number are unequal, and the sequences that hold them
    with them, whichever pair Python reaches first."""
    if left is right:
        return []
    if type(left) is _GeneratorTuple or type(right) is _GeneratorTuple:
        return (
            [] if type(left) is _GeneratorTuple and left.same_generator(right) else None
        )
    sequences = [isinstance(value, (tuple, list)) for value in (left, right)]
    if all(sequences):
        assert isinstance(left, (tuple, list)) and isinstance(right, (tuple, list))
        if isinstance(left, tuple) is not isinstance(right, tuple) or (
            len(left) != len(right)
        ):
            return None
        pairs = []
        for items in zip(left, right, strict=True):
            inner = _item_pairs(*items)
            if inner is None:
                return None
            pairs += inner
        return pairs
    numbers = (*_PLAIN_VALUES, torch.SymInt, torch.SymFloat, torch.SymBool)
    if any(sequences):
        other = right if sequences[0] else left
        return None if isinstance(other, numbers) else [(left, right)]
    if type(left) in _PLAIN_VALUES and type(right) in _PLAIN_VALUES:
        return [] if left == right else None
    return [(left, right)]


def _compared_items(left: object, right: object) -> list[tuple[object, object]]:
    """The pairs of items whose ``==`` Python asks for ``left == right`` of
    two sequences and whose answer can change the result (``_item_pairs``);
    none for operands that are no two sequences."""
    if isinstance(left, (tuple, list)) and isinstance(right, (tuple, list)):
        return _item_pairs(left, right) or []
    return []


def _sequences_unequal_whatever_a_symbol_is(left: object, right: object) -> bool:
    """Whether ``left`` and ``right`` are two sequences that a pair of plain
    values, or their shapes, make unequal (``_item_pairs``).

    Python still asks ``==`` of the pairs ahead of the deciding one and
    takes ``bool()`` of each answer where the kernel is traced:
    ``(tile.begin, 2) == (8192, 1)`` asks ``tile.begin == 8192`` at the loop
    symbol's placeholder, the answer there is true, and the shape
    environment then takes the symbol for 8192 wherever the kernel names it
    afterwards.  The comparison's answer needs none of those: the caller
    returns it without asking."""
    return (
        isinstance(left, (tuple, list))
        and isinstance(right, (tuple, list))
        and _item_pairs(left, right) is None
    )


_COMPARISONS = (ast.Eq, ast.NotEq, ast.Lt, ast.LtE, ast.Gt, ast.GtE)


def _eval_compare(
    op: ast.cmpop, left: object, right: object, *, device: bool = False
) -> object:
    """Evaluate a comparison on its operands' values.  ``device`` says that
    the comparison stands in device code, where it becomes generated code:
    there a comparison of a symbolic bool that sympy would decide is
    refused (``_device_bool_comparison``)."""
    _key_scalar_operands(left, right, comparison=True)
    result = _eval_compare_impl(op, left, right, device=device)
    if CompileEnvironment.has_current() and isinstance(op, _COMPARISONS):
        if (
            device
            and isinstance(result, torch.SymBool)
            and isinstance(left, (torch.SymFloat, torch.SymInt, int, float))
            and isinstance(right, (torch.SymFloat, torch.SymInt, int, float))
            and result._sympy_().is_Relational
        ):
            # Compare both operands as Python numbers. Reconstructing just
            # one double on the device can break n / m == s / r. Keep the
            # comparison's own scope for a possibly failing second divisor.
            host = HostFunction.current()
            if _guarded_operand(host, left) or _guarded_operand(host, right):
                lhs = _host_number(sympy.sympify(left))
                rhs = _host_number(sympy.sympify(right))
                if lhs is not None and rhs is not None:
                    kind = next(kind for kind in _COMPARISONS if isinstance(op, kind))
                    host.expr_to_origin[result._sympy_()] = SymbolOrigin(
                        ScalarArithmeticOrigin(kind, (lhs, rhs))
                    )
        return CompileEnvironment.current().record_fragment_global_operation(
            result, _eval_compare_impl, op, (left, right)
        )
    return result


def _sympy_decides_bool_comparison(op: ast.cmpop, left: object, right: object) -> bool:
    """Whether sympy gives ``left == right`` (or ``!=``) one answer for every
    value of a symbolic bool among the two: its ``Eq`` of a relation and an
    integer is false.  The other side is the int 0 or 1, or a symbolic int
    that is an expression; with a plain symbol sympy keeps the comparison,
    and with any other integer the answer is Python's as well."""
    operands = (left, right)
    return (
        isinstance(op, (ast.Eq, ast.NotEq))
        and any(isinstance(value, torch.SymBool) for value in operands)
        and any(
            (type(value) is int and value in (0, 1))
            or (isinstance(value, torch.SymInt) and not value._sympy_().is_Symbol)
            for value in operands
        )
    )


def _python_bool_beside_symbolic_int(
    op: ast.cmpop, left: object, right: object
) -> bool:
    """Whether a Python bool is compared with a symbolic int
    (``(x.size(0) > 8) == n - 8`` with static shapes).  sympy's ``Eq`` of the
    two is false, and it has no order for them."""
    operands = (left, right)
    return (
        isinstance(op, (ast.Eq, ast.NotEq, ast.Lt, ast.LtE, ast.Gt, ast.GtE))
        and any(isinstance(value, bool) for value in operands)
        and any(isinstance(value, torch.SymInt) for value in operands)
    )


def _item_equality_sympy_decides(left: object, right: object) -> bool:
    """Whether Python's ``left == right`` asks an ``==`` whose answer sympy
    gives without the values: of a symbolic bool beside 0, 1 or an integer
    expression (``_sympy_decides_bool_comparison``), or of a Python bool
    beside a symbolic int (``_python_bool_beside_symbolic_int``).  It is
    asked of the two themselves, or of the items of two sequences that
    Python compares item by item (``_item_pairs``: none where another pair
    makes the sequences unequal anyway)."""
    equal = ast.Eq()
    return any(
        _sympy_decides_bool_comparison(equal, *pair)
        or _python_bool_beside_symbolic_int(equal, *pair)
        for pair in _item_pairs(left, right) or ()
    )


@contextlib.contextmanager
def _decided_bool_comparisons_refused(what: str) -> Iterator[None]:
    """Refuse, while a function that the kernel calls runs on proxies, the
    ``==`` and ``!=`` whose answer sympy gives without the values
    (``_item_equality_sympy_decides``), whoever asks them: ``operator.eq(b,
    1)``, a helper's ``value == 1`` or its ``if value != 1``, its ``==`` of
    two tuples.  The comparison of the kernel's own code is refused where it
    is evaluated (``_device_bool_comparison``); this one is torch's method
    of the symbolic bool or int.

    A host statement is refused it as well.  Its own comparison is Python's
    when the kernel is called (``_eval_compare_impl``), but a function that
    it calls has run in the trace, and a device loop that reads the result
    would get sympy's answer as a constant.

    The four methods are replaced for the duration of the call only, and
    restored when it returns or raises.  The replacements leave no frame in
    the provenance of a guard (``checked_first``)."""

    def decided(left: object, right: object) -> None:
        if _item_equality_sympy_decides(left, right):
            raise exc.TypeInferenceError(
                f"{what} is not supported in a kernel where it asks `==` or "
                "`!=` of a symbolic bool and 0, 1 or an integer expression, "
                "or of a bool and a symbolic int: the answer would be taken "
                "while the kernel is traced, the same for every value of "
                "the bool. Compare the bool with `True` or `False`, which "
                "the kernel computes, or make the comparison in a host "
                "statement of the kernel itself, which Python evaluates when "
                "the kernel is called"
            )

    def replaced(
        symbolic: type, name: str, method: Callable[..., object]
    ) -> contextlib.AbstractContextManager[object]:
        return replaced_in_this_thread(symbolic, name, checked_first(method, decided))

    with (
        replaced(torch.SymBool, "__eq__", torch.SymBool.__eq__),
        replaced(torch.SymBool, "__ne__", torch.SymBool.__ne__),
        replaced(torch.SymInt, "__eq__", torch.SymInt.__eq__),
        replaced(torch.SymInt, "__ne__", torch.SymInt.__ne__),
    ):
        yield


def _refuse_bool_membership_sympy_decides(
    op: ast.cmpop, left: object, right: object
) -> None:
    """Refuse ``b in (0, 1)`` in device code.  Python's membership test asks
    ``==`` of the left operand and each member in turn, and for a symbolic
    bool beside 0, 1 or an integer expression that is the comparison that
    sympy decides: the test would be ``False`` for every value of the bool.

    A test with a member that is sure to match is not refused: the left
    operand itself (Python asks identity first), or a plain Python value
    equal to a plain left operand (``0 in (False, b)``), or a sequence of
    such items beside a sequence.  Such a member makes the test true
    whatever the decided comparisons say, as it is in Python.  No symbolic
    comparison is evaluated to find one.

    Where the operand and a member are sequences, the ``==`` is asked of
    their items (``(b, 1) in ((1, 1),)``), and a Python bool beside a
    symbolic int is the same question (``_item_equality_sympy_decides``)."""
    if not isinstance(op, (ast.In, ast.NotIn)) or not isinstance(right, (tuple, list)):
        return
    if any(_item_pairs(left, member) == [] for member in right):
        return
    if any(_item_equality_sympy_decides(left, member) for member in right):
        raise exc.TypeInferenceError(
            f"`{'in' if isinstance(op, ast.In) else 'not in'}` is not "
            "supported in device code where it compares a symbolic bool "
            "with 0, 1 or an integer expression (`b in (0, 1)`), or a bool "
            "with a symbolic int, also as items of two sequences "
            "(`(b, 1) in ((1, 1),)`): the answer of that `==` would be taken "
            "while the kernel is traced, the same for every value of the "
            "bool. Compare the bool with `True` or `False` by `==` or `!=`, "
            "which the kernel computes"
        )


def _device_bool_comparison(
    op: ast.cmpop, left: object, right: object
) -> tuple[object, object]:
    """The operands of a comparison in device code, or a refusal of it.

    Python compares a bool with a number as 0 or 1 (``True == 1``), and two
    bools are one object exactly when they are equal.  The comparison of a
    symbolic bool goes to sympy, whose ``Eq`` of a relation and an integer is
    false, and ``is`` compares two Python objects: ``b == 1`` and
    ``b is True`` are ``False`` whatever ``b`` is, and the generated code
    would hold that constant.  These are refused:

    - ``==`` and ``!=`` of a symbolic bool with the int 0 or 1, or with a
      symbolic int that is an expression (``n - 8``);
    - ``is`` and ``is not`` of a symbolic bool with a bool or with another
      symbolic bool.  One object compared with itself is itself, for Python
      and for sympy, and is left alone.
    - ``==`` and ``!=`` of two sequences where Python asks the first of
      these, or the ``==`` of a Python bool and a symbolic int, of two of
      their items (``_item_equality_sympy_decides``).  A function that the
      kernel calls is refused the same question
      (``_decided_bool_comparisons_refused``).

    SymPy keeps ``==`` and ``!=`` with a bool, another symbolic bool, or a
    plain symbol (an int argument), so these comparisons can use the
    symbolic bool's value.

    A Python bool beside a symbolic int (a comparison of a static size)
    meets the same ``Eq``, and an order of the two raises.  No symbolic bool
    is in it: the int 0 or 1 takes the bool's place.

    A host statement needs none of this: Python evaluates its comparison
    when the kernel is called (``_eval_compare_impl``).
    """
    if _python_bool_beside_symbolic_int(op, left, right):
        return (
            int(left) if isinstance(left, bool) else left,
            int(right) if isinstance(right, bool) else right,
        )
    operands = (left, right)
    if (
        isinstance(op, (ast.Eq, ast.NotEq))
        and all(isinstance(value, (tuple, list)) for value in operands)
        and _item_equality_sympy_decides(left, right)
    ):
        raise exc.TypeInferenceError(
            f"`{'==' if isinstance(op, ast.Eq) else '!='}` is not supported in "
            "device code between two sequences where it compares a symbolic "
            "bool with 0, 1 or an integer expression, or a bool with a "
            "symbolic int (`(b, 1) == (1, 1)`): Python asks `==` of each "
            "pair of items, and the answer of that one would be taken while "
            "the kernel is traced, the same for every value of the bool. "
            "Compare the items themselves (`b == True`), which the kernel "
            "computes"
        )
    if left is right or not any(isinstance(value, torch.SymBool) for value in operands):
        return left, right
    if _sympy_decides_bool_comparison(op, left, right):
        expression = any(isinstance(value, torch.SymInt) for value in operands)
        raise exc.TypeInferenceError(
            f"`{'==' if isinstance(op, ast.Eq) else '!='}` is not supported in "
            "device code between a symbolic bool and "
            + ("an integer expression (`n - 8`)" if expression else "0 or 1")
            + ": its answer would be taken while the kernel is traced, the same "
            "for every value of the bool. "
            + (
                "Compare the bool with an int argument or a size itself (`m`), "
                "which the kernel computes"
                if expression
                else "Compare the bool with `True` or `False` by `==` or `!=`, "
                "which the kernel computes"
            )
        )
    if isinstance(op, (ast.Is, ast.IsNot)) and all(
        isinstance(value, (bool, torch.SymBool)) for value in operands
    ):
        raise exc.TypeInferenceError(
            f"`{'is' if isinstance(op, ast.Is) else 'is not'}` is not supported "
            "in device code between a symbolic bool and a bool: it compares two "
            "Python objects while the kernel is traced, the same answer for "
            "every value of the bool. Compare the two with `==` or `!=`, which "
            "the kernel computes"
        )
    return left, right


def _eval_compare_impl(
    op: ast.cmpop, left: object, right: object, *, device: bool = False
) -> object:
    if isinstance(op, (ast.Eq, ast.NotEq)) and _sequences_unequal_whatever_a_symbol_is(
        left, right
    ):
        return isinstance(op, ast.NotEq)
    if device:
        _refuse_bool_membership_sympy_decides(op, left, right)
        left, right = _device_bool_comparison(op, left, right)
    elif _sympy_decides_bool_comparison(
        op, left, right
    ) or _python_bool_beside_symbolic_int(op, left, right):
        # A host statement: Python evaluates the comparison when the kernel
        # is called.  It has no value in the trace, so type propagation gives
        # it a fresh bool, and a device loop that reads it gets the computed
        # value and not sympy's constant.
        return NotImplemented
    if isinstance(op, (ast.In, ast.NotIn)):
        converted = tree_leaves((left, right))
    elif isinstance(op, (ast.Eq, ast.NotEq)):
        # Of two sequences: the items whose ``==`` decides the answer.
        converted = tree_leaves(_compared_items(left, right))
    else:
        converted = []
    if converted and CompileEnvironment.has_current():
        CompileEnvironment.current().key_scalar_zero(*converted, offsets=True)
    if any(map(_names_loop_symbol, converted)):
        # Python's membership test takes ``bool()`` of each ``==`` it makes:
        # of a loop symbol and an element (``tile.begin in (0, 4)``), or of a
        # bool of one, and so does its ``==`` of two sequences, of each pair
        # of items (``(tile.begin, 1) == (0, 1)``).  A test that converts
        # none is not refused (a key of a dict whose value is such a bool).
        refused = _loop_symbol_bool_conversions_refused(type(op).__name__)
    else:
        refused = contextlib.nullcontext()
    with _symbool_operand_guards(left, right), refused:
        return _eval_compare_op(op, left, right)


def _eval_compare_op(op: ast.cmpop, left: object, right: object) -> object:
    if isinstance(op, ast.Eq):
        return left == right
    if isinstance(op, ast.NotEq):
        return left != right
    if isinstance(op, ast.Lt):
        # pyrefly: ignore [unsupported-operation]
        return left < right
    if isinstance(op, ast.LtE):
        # pyrefly: ignore [unsupported-operation]
        return left <= right
    if isinstance(op, ast.Gt):
        # pyrefly: ignore [unsupported-operation]
        return left > right
    if isinstance(op, ast.GtE):
        # pyrefly: ignore [unsupported-operation]
        return left >= right
    if isinstance(op, ast.Is):
        return left is right
    if isinstance(op, ast.IsNot):
        return left is not right
    if isinstance(op, ast.In):
        # pyrefly: ignore [not-iterable]
        return left in right
    if isinstance(op, ast.NotIn):
        # pyrefly: ignore [not-iterable]
        return left not in right
    raise AssertionError(f"{type(op).__name__} unknown compare op")


def _to_proxy(arg: TypeInfo) -> object:
    try:
        return arg.proxy()
    except NotImplementedError:
        raise exc.TracedArgNotSupported(arg) from None


class BarrierResultType(LiteralType):
    """Marker type returned by hl.barrier() to signal a phase boundary."""


class PdlResultType(LiteralType):
    """Marker type returned by the hl.pdl_* ops; the value names the op."""
