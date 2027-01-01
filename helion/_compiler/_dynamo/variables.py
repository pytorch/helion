from __future__ import annotations

import ast
import contextlib
import dis
from functools import partial
import importlib
import logging
import math
import operator
import threading
import types
from typing import TYPE_CHECKING
from typing import Any
from typing import NamedTuple
from typing import Sequence
from typing import cast
import weakref

import sympy
import torch
from torch._dynamo import variables
from torch._dynamo.exc import TorchDynamoException
from torch._dynamo.guards import install_guard
from torch._dynamo.source import AttrSource
from torch._dynamo.source import DictGetItemSource
from torch._dynamo.source import GetItemSource
from torch._dynamo.variables import ListVariable
from torch._dynamo.variables import NamedTupleVariable
from torch._dynamo.variables import TupleVariable
from torch._dynamo.variables.base import VariableTracker
from torch._dynamo.variables.builder import GuardBuilder
from torch._dynamo.variables.builder import VariableBuilder
from torch._dynamo.variables.dicts import ConstDictVariable
from torch._dynamo.variables.higher_order_ops import OutputSpec as _HopOutputSpec
from torch._dynamo.variables.higher_order_ops import _call_function_and_unflatten_output
from torch._inductor.utils import GPU_ALIGN_BYTES
from torch._inductor.utils import is_gpu
from torch._prims_common import make_contiguous_strides_for
from torch._subclasses.fake_tensor import is_fake
from torch.fx.experimental.symbolic_shapes import free_unbacked_symbols
from torch.fx.experimental.symbolic_shapes import guard_bool
from torch.fx.experimental.symbolic_shapes import guard_int
from torch.fx.experimental.symbolic_shapes import guard_scalar
from torch.fx.experimental.symbolic_shapes import statically_known_true
import torch.utils._pytree as pytree
from torch.utils._sympy.functions import CeilToInt
from torch.utils._sympy.functions import FloorToInt
from torch.utils._sympy.functions import Max
from torch.utils._sympy.functions import Mod
from torch.utils._sympy.functions import PythonMod
from torch.utils._sympy.functions import RoundDecimal
from torch.utils._sympy.functions import RoundToInt
from torch.utils._sympy.functions import ToFloat
from torch.utils._sympy.functions import TruncToInt
from torch.utils._sympy.functions import safe_pow
from torch.utils._sympy.interp import handlers as sympy_handlers
from torch.utils._sympy.interp import sympy_interp

import helion
from helion._compat import requires_torch_version
from helion._compat import shape_env_size_hint
from helion._compat import supports_torch_compile_fusion
from helion._compat import supports_torch_compile_template_lowering
from helion._compiler._dynamo.config_digest import CONFIGS_AND_SETTINGS
from helion._compiler._dynamo.config_digest import configs_and_settings
from helion._compiler._dynamo.storage_guards import TensorSource
from helion._compiler._dynamo.storage_guards import guard_other_frame_inputs
from helion._compiler._dynamo.storage_guards import guarded_spans_separate
from helion._compiler._dynamo.storage_guards import spans_separate
from helion._compiler._dynamo.storage_guards import tensor_argument_source
from helion._compiler.ast_extension import ExtendedAST
from helion._compiler.ast_read_writes import _TENSOR_METADATA_ATTRIBUTES
from helion._compiler.ast_read_writes import ReadWrites
from helion._compiler.backend_registry import get_backend
from helion._compiler.compile_environment import _recorded_by_compiler
from helion._compiler.compile_environment import foreign_literal
from helion._compiler.compile_environment import pin_foreign_size
from helion._compiler.host_function import _ScalarReferenceAnalysis
from helion._compiler.source_location import SourceLocation
from helion._compiler.type_info import CallableType
from helion._compiler.type_info import DictType
from helion._compiler.type_info import PythonModuleType
from helion._compiler.type_info import SequenceType
from helion._compiler.type_info import StackTensorType
from helion._compiler.type_info import TensorAttributeType
from helion._compiler.type_info import TensorType
from helion._compiler.type_info import TypeInfo
from helion._compiler.variable_origin import GlobalOrigin
import helion.exc as exc
import helion.language as hl
from helion.language.atomic_ops import ATOMIC_OPS
from helion.language.loops import grid
from helion.language.loops import tile
from helion.language.memory_ops import load
from helion.language.memory_ops import store
from helion.language.tunable_ops import register_block_size
from helion.runtime.kernel import Kernel
from helion.runtime.kernel import _byte_layout
from helion.runtime.kernel import _bytes_meet

log = logging.getLogger(__name__)
_SYM_SCALAR_TYPES = (torch.SymInt, torch.SymFloat)
# The sizes and the strides that a bind gave an input tensor: a literal, or
# None for a symbol.
_BoundLayout = tuple[tuple["int | None", ...], tuple["int | None", ...]]
# What sympy_interp converts through handlers of its own (trunc_to_int,
# to_dtype), which every PythonReferenceAnalysis has.
_CONVERSIONS = (
    CeilToInt,
    FloorToInt,
    RoundToInt,
    ToFloat,
    TruncToInt,
    sympy.ceiling,
    sympy.floor,
)
_KEYWORD_WRITES = "_direct_keyword_writes"
_CONTAINER_WRITES = "_container_writes"
_PRESERVE_VIEW_LAYOUT = "_preserve_view_layout"
# Leaf index -> (input name, storage offset is zero). Only needed when
# the host chooses between an alias and a result with different strides.
_RESULT_OFFSET_GUARDS = "_result_offset_guards"
_RESULT_OFFSET_HELPERS = "_result_offset_helpers"
_UNMODELED_RESULT_STRIDE = "Cannot capture nonstandard strides of a host result selected by storage offset or other unmodeled tensor metadata."
_EFFECTFUL = "_effectful"
_GUARD_ALIGNMENT = "_guard_alignment"
_MUTATION_PEER = ".mutation_peer."
_SHARED_STORAGE = "_shared_storage"
_KEYWORD_WRITE_ERROR = "_direct_keyword_write_error"
_KEYWORD_SAME_INPUTS = "_keyword_same_inputs"
_HOST_SEMANTIC_FINGERPRINT = "_host_semantic_fingerprint"
_HOST_SEMANTIC_INPUT_NORMALIZATION = "_host_semantic_input_normalization"
_REQUIRES_ISOLATED_LOWERING = "_requires_isolated_lowering"
# Per tensor argument, what this capture bound: for each dimension its literal
# size and its literal stride, or None for a symbol. The lowering binds the
# same, whatever the graph's sizes say by then. It holds no size of the
# captured call where the bind traced a symbol: the spec is part of the keys
# of Inductor's caches.
_CAPTURED_INPUT_LAYOUT = "_captured_input_layout"
# In the spec of a kernel that stores through a stack tensor and of which the
# capture declares no effect, and in no other kernel's spec.
_STACK_TENSOR_STORES_ALONE = "_stack_tensor_stores_alone"
# In the spec of a kernel whose device code checks a value (``torch._assert_async``).
CHECKS_ON_THE_DEVICE = "_checks_on_the_device"
_DEVICE_HOST_ALIAS_MUTATION = "_device_host_alias_mutation"
_DEVICE_HOST_ALIAS_FULL_STORAGE = "_device_host_alias_full_storage"


if TYPE_CHECKING:
    from collections.abc import Iterator
    from collections.abc import Set as AbstractSet

    from torch._dynamo.output_graph import SubgraphTracer
    from torch._dynamo.symbolic_convert import InstructionTranslator
    from torch._dynamo.symbolic_convert import InstructionTranslatorBase
    from torch._guards import Guard
    from torch._guards import Source
    from torch.fx.experimental.symbolic_shapes import ShapeEnv

    from helion._compiler.compile_environment import CompileEnvironment
    from helion._compiler.host_function import HostFunction
    from helion.runtime.kernel import BoundKernel


def _detect_mutated_inputs(body: list[ast.stmt], param_names: set[str]) -> list[str]:
    """Find params mutated in place via subscript store (x[tile] = ...) or
    atomic op (hl.atomic_*(x, ...)).

    Uses ``inplace_writes`` rather than ``writes`` so that a plain rebind of a
    param name (``x, y = torch.broadcast_tensors(x, y)``) is not mistaken for a
    mutation of the caller's tensor.
    """
    rw = ReadWrites.from_list(body)
    return [name for name in rw.inplace_writes if name in param_names]


def _bind_param_tensors(host_function: HostFunction) -> dict[str, torch.Tensor]:
    """The tensor arguments ``host_function`` was bound with, by param name."""
    return {
        n: v
        for n, v in host_function.params.arguments.items()
        if isinstance(v, torch.Tensor)
    }


def _params_written_through_host_views(
    body: list[ast.stmt], bind_param_tensors: dict[str, torch.Tensor]
) -> list[str]:
    """Find params the kernel writes in place through a view its host code
    takes (``xs = x[:2]`` then ``xs[tile] = ...``): in the bound kernel, the
    view's FakeTensor shares the param's storage."""
    written = ReadWrites.from_list(body).inplace_writes
    storage_to_name = {
        id(v.untyped_storage()): n for n, v in bind_param_tensors.items()
    }
    names: list[str] = []
    for stmt in body:
        for node in ast.walk(stmt):
            if (
                isinstance(node, ast.Name)
                and node.id in written
                and node.id not in bind_param_tensors
                and isinstance(node, ExtendedAST)
                and isinstance(node._type_info, TensorType)
                and (
                    name := storage_to_name.get(
                        id(node._type_info.fake_value.untyped_storage())
                    )
                )
                is not None
                and name not in names
            ):
                names.append(name)
    return names


def _mutated_params(
    body: list[ast.stmt], bind_param_tensors: dict[str, torch.Tensor]
) -> list[str]:
    """Params the kernel writes in place, directly or through a host view."""
    mutated = _detect_mutated_inputs(body, set(bind_param_tensors))
    for name in _params_written_through_host_views(body, bind_param_tensors):
        if name not in mutated:
            mutated.append(name)
    return mutated


def _stored_tensor_type(node: ast.Call) -> object:
    """The type of the ``tensor`` argument of ``node``, a call of ``hl.store``,
    as the callee receives it: type propagation expands a starred sequence
    and a ``**`` dict before the call's rule sees its arguments
    (``TypePropagation.visit_Call``), so ``hl.store(*(tensors, index, value))``
    and ``hl.store(**arguments)`` store through a stack tensor too."""

    def type_of(argument: ast.AST) -> object:
        return argument._type_info if isinstance(argument, ExtendedAST) else None

    positional: list[object] = []
    for argument in node.args:
        if isinstance(argument, ast.Starred):
            unpacked = type_of(argument.value)
            if isinstance(unpacked, SequenceType):
                positional.extend(unpacked.element_types)
        else:
            positional.append(type_of(argument))
    if positional:
        return positional[0]
    for keyword in node.keywords:
        if keyword.arg == "tensor":
            return type_of(keyword.value)
        if keyword.arg is None:
            unpacked = type_of(keyword.value)
            if isinstance(unpacked, DictType) and "tensor" in unpacked.element_types:
                return unpacked.element_types["tensor"]
    return None


def _refuse_store_calls_on_stack_tensors(body: list[ast.stmt]) -> None:
    """Keep the existing capture boundary for the explicit call form,
    including masked stores. Only the subscript form is captured."""
    for stmt in body:
        for node in ast.walk(stmt):
            if (
                isinstance(node, ast.Call)
                and isinstance(node.func, ExtendedAST)
                and isinstance(node.func._type_info, CallableType)
                and node.func._type_info.value is store
                and isinstance(_stored_tensor_type(node), StackTensorType)
            ):
                raise RuntimeError(
                    "hl.store on a stack tensor is not supported with "
                    "torch.compile. Call the kernel outside the compiled function."
                )


def _validate_return(
    body: list[ast.stmt], return_value: ast.expr, flat_leaves: list[object]
) -> None:
    """Validate return statement for torch.compile compatibility."""
    # Check return not in control flow
    for stmt in body:
        for node in ast.walk(stmt):
            if node is not stmt and isinstance(node, ast.Return):
                raise RuntimeError(
                    "Return statements inside control flow (if/else/for/while) "
                    "are not supported with torch.compile. "
                    "Please restructure the kernel to have a single return at the end."
                )

    # Check shared storage among distinct output tensors
    seen_objs: set[int] = set()
    seen_storages: set[int] = set()
    for leaf in flat_leaves:
        if not isinstance(leaf, torch.Tensor) or id(leaf) in seen_objs:
            continue
        seen_objs.add(id(leaf))
        sid = id(leaf.untyped_storage())
        if sid in seen_storages:
            raise RuntimeError(
                "Returning multiple outputs that share storage is not yet supported "
                "with torch.compile. Please return independent tensors."
            )
        seen_storages.add(sid)


def _has_default_strides(t: torch.Tensor) -> bool:
    # is_contiguous() ignores singleton axes, but Dynamo observes their strides.
    return all(
        statically_known_true(a == b)
        for a, b in zip(t.stride(), make_contiguous_strides_for(t.shape), strict=True)
    )


def _complete_host_alias_input(t: torch.Tensor) -> bool:
    return (
        statically_known_true(t.storage_offset() == 0)
        and _has_default_strides(t)
        and statically_known_true(
            t.numel() * t.element_size() == t.untyped_storage().nbytes()
        )
        and not t.is_conj()
        and not t.is_neg()
    )


def _may_read_external_tensor(host: HostFunction) -> bool:
    parents = {
        child: parent
        for stmt in host.body
        for parent in ast.walk(stmt)
        for child in ast.iter_child_nodes(parent)
    }
    for child, parent in parents.items():
        if not (
            isinstance(child, ExtendedAST)
            and isinstance(child._type_info, TensorType)
            and child._type_info.origin.base_type() is GlobalOrigin
        ):
            continue
        if (
            isinstance(parent, ast.Attribute)
            and parent.value is child
            and parent.attr in _TENSOR_METADATA_ATTRIBUTES | {"numel", "element_size"}
        ):
            continue
        call = parents.get(parent) if isinstance(parent, ast.keyword) else parent
        if (
            isinstance(call, ast.Call)
            and isinstance(call.func, ExtendedAST)
            and isinstance(call.func._type_info, CallableType)
            and any(
                call.func._type_info.value is fn
                for fn in (
                    torch.empty_like,
                    torch.zeros_like,
                    torch.ones_like,
                    torch.full_like,
                )
            )
            and (
                call.args
                and call.args[0] is child
                or isinstance(parent, ast.keyword)
                and parent.arg == "input"
            )
        ):
            continue
        return True
    return False


def _tensor_inputs(inputs: dict[str, Any]) -> dict[str, torch.Tensor]:
    arguments = {}
    for name, value in inputs.items():
        if isinstance(value, torch.Tensor):
            arguments[name] = value
        elif isinstance(value, (list, tuple, dict)):
            arguments.update(
                (f"{name}.{i}", v)
                for i, v in enumerate(pytree.tree_leaves(value))
                if isinstance(v, torch.Tensor)
            )
    return arguments


class _BoundMemoryWrites(NamedTuple):
    arguments: dict[str, torch.Tensor]
    actual: set[str]
    opaque: bool
    unknown_write: bool
    views: set[str]
    computed_view_write: bool
    keyword: set[str]
    stack_store: bool


def _bound_memory_destinations(
    bound: BoundKernel,
    keyword_sites: dict[tuple[SourceLocation, object], str] | None = None,
) -> _BoundMemoryWrites:
    """FX exposes storage after Helion normalizes and inlines its memory calls."""
    from ...language.inline_asm_ops import inline_asm_elementwise
    from ...language.inline_triton_ops import inline_triton
    from ...language.inline_triton_ops import triton_kernel
    from ..device_ir import codegen_node_order
    from ..fx_side_effects import is_impure_node
    from ..loop_dependency_checker import memory_write_target
    from ..loop_dependency_checker import opaque_access_target
    from ..loop_dependency_checker import reaches_through_pointers

    host = bound.host_function
    assert host is not None
    arguments = _tensor_inputs(dict(host.params.arguments))
    storage_to_names: dict[torch.UntypedStorage, set[str]] = {}
    for name, tensor in arguments.items():
        storage_to_names.setdefault(tensor.untyped_storage(), set()).add(name)
    actual = set()
    keyword: set[str] = set()
    unsafe = False
    unknown_write = False
    view_writes = set()
    computed_view_write = False
    stack_store = False

    def record_view_write(value: torch.Tensor) -> None:
        nonlocal computed_view_write, unsafe, unknown_write
        if sources := host.compiler_state.ssa_inputs.get(value.untyped_storage()):
            # A name that device code gives to a tensor is a copy of it (``_new_var``):
            # ``dst = x``, or ``for t in (x, out): t[i] = ...``, which is unrolled to such
            # assignments.
            for source in sources:
                record_view_write(source)
            return
        origins = bound.env.tensor_storage_provenance(value)
        if origins is None or any(
            not fresh and storage not in storage_to_names for storage, fresh in origins
        ):
            unsafe = True
            unknown_write = True
            # An opaque call can invalidate provenance. A computed
            # subscript gets synthetic storage, and a subsequent reshape
            # may copy only in the trace. Keep all possible input owners.
            storages = bound.env.tensor_storage_alternatives(value)
            computed = not bound.env.host_subscript_bases.keys().isdisjoint(storages)
        else:
            storages = tuple(storage for storage, _ in origins)
            computed = False
        for storage in storages:
            if matching := storage_to_names.get(storage):
                actual.update(matching)
                view_writes.update(matching)
                computed_view_write |= computed

    # A host assignment or method can write through the same computed
    # views as an inlined device store, without leaving any FX node.
    for receiver in bound.env.host_written_tensors:
        owners = {name for name, tensor in arguments.items() if tensor is receiver}
        if owners and not bound.env.tensor_may_select_storage(receiver):
            actual.update(owners)
        else:
            record_view_write(receiver)
    with bound.env, host:
        for _, node in codegen_node_order(
            host.device_ir.graphs,
            host.device_ir.root_ids,
            repeat_conditions=False,
            unreached=False,
        ):
            target = memory_write_target(node)
            if target is None:
                # Opaque code can interpret a loaded integer as an address.
                # Its write set cannot be reconstructed from tensor storage
                # identity, even when all its operands are device values.
                if (
                    node.target in (inline_triton, triton_kernel)
                    or (node.target is inline_asm_elementwise and is_impure_node(node))
                    or (
                        node.target is load
                        and node.args
                        and reaches_through_pointers(node.args[0])
                        or opaque_access_target(node)
                    )
                ):
                    unsafe = True
                continue
            if not isinstance(target, torch.fx.Node) or not isinstance(
                value := target.meta.get("val"), torch.Tensor
            ):
                stack_store |= reaches_through_pointers(target)
                unsafe = True
                unknown_write = True
                continue
            direct = [name for name, v in arguments.items() if v is value]
            # A wrapper selection may have reused an argument's fake tensor.
            if direct and not bound.env.tensor_may_select_storage(value):
                actual.update(direct)
                if keyword_sites and isinstance(
                    location := node.meta.get("location"), SourceLocation
                ):
                    name = keyword_sites.get((location, node.target))
                    if name is not None and name in direct:
                        keyword.add(name)
                continue
            record_view_write(value)
    return _BoundMemoryWrites(
        arguments=arguments,
        actual=actual,
        opaque=unsafe,
        unknown_write=unknown_write,
        views=view_writes,
        computed_view_write=computed_view_write,
        keyword=keyword,
        stack_store=stack_store,
    )


def _host_mutates_caller(
    bound: BoundKernel,
    params: dict[str, torch.Tensor],
    *,
    stores: AbstractSet[torch.Tensor] = frozenset(),
    callbacks: bool = False,
) -> bool:
    """Whether the host code may write a tensor of ``params``. ``stores`` are further
    tensors that it writes. ``callbacks``: a function that it calls may also write a
    tensor that it is not given, but holds or finds (``def count(): hits.add_(1)``)."""
    host = bound.host_function
    assert host is not None
    if callbacks and bound.env.host_calls_opaque_code:
        return True
    if bound.env.host_changed_tensor_storage and any(
        bound.env.tensor_storage_provenance(t) is None for t in params.values()
    ):
        return True
    # A value clone cannot implicitly publish a host-side mutation.
    # Metadata-only uses are read-only; mutable receivers and out= operands
    # can change storage before the newly admitted device loop even starts.
    device_nodes = {n for root in host.device_ir.root_nodes for n in ast.walk(root)}
    caller_storages = {t.untyped_storage() for t in params.values()}

    def may_change_caller(operand: ast.AST, keyword: str | None = None) -> bool:
        if isinstance(operand, ast.Starred):
            operand = operand.value
        if not isinstance(operand, ExtendedAST):
            return False
        info = operand._type_info
        if keyword is not None and isinstance(info, DictType):
            info = info.element_types.get(keyword)
        return caller_type(info)

    def caller_type(info: TypeInfo | None) -> bool:
        pending = [info]
        while pending:
            info = pending.pop()
            if isinstance(info, SequenceType):
                pending.extend(info.element_types)
            elif isinstance(info, DictType):
                pending.extend(info.element_types.values())
            elif isinstance(info, TensorType):
                origins = bound.env.tensor_storage_provenance(info.fake_value)
                if origins is None or any(
                    storage in caller_storages or not fresh
                    for storage, fresh in origins
                ):
                    return True
        return False

    host_nodes = tuple(
        n
        for statement in host.body
        for n in ast.walk(statement)
        if n not in device_nodes
    )
    # Type propagation sees the actual receiver selected by host loops,
    # unpacking and branches. Untaken constexpr statements produce no effect.
    for receiver in bound.env.host_written_tensors | stores:
        origins = bound.env.tensor_storage_provenance(receiver)
        if origins is None or any(
            storage in caller_storages or not fresh for storage, fresh in origins
        ):
            return True
    for node in host_nodes:
        if (
            isinstance(node, ast.Subscript)
            and isinstance(node.ctx, ast.Store)
            and may_change_caller(node.value)
        ):
            return True
        if not isinstance(node, ast.Call):
            continue
        if (
            isinstance(node.func, ast.Attribute)
            and node.func.attr.endswith("_")
            and not node.func.attr.endswith("__")
            and may_change_caller(node.func.value)
        ):
            return True
        callee = node.func._type_info if isinstance(node.func, ExtendedAST) else None
        if (
            isinstance(callee, TensorAttributeType)
            and callee.attr().endswith("_")
            and caller_type(callee.tensor)
        ):
            return True
        fn = callee.value if isinstance(callee, CallableType) else None
        if isinstance(fn, (torch._ops.OpOverload, torch._ops.OpOverloadPacket)):
            # A mutable schema names all modified operands, including
            # custom operators and overloads whose Python name is default.
            schemas = (
                (fn._schema,)
                if isinstance(fn, torch._ops.OpOverload)
                else fn._schemas.values()
            )
            for schema in schemas:
                args = schema.arguments
                mutable = {
                    p.name for p in args if p.alias_info and p.alias_info.is_write
                }
                if (
                    any(
                        p.name in mutable and may_change_caller(v)
                        for p, v in zip(args, node.args, strict=False)
                    )
                    or any(
                        isinstance(v, ast.Starred)
                        and mutable
                        and may_change_caller(v.value)
                        for v in node.args
                    )
                    or any(
                        k.arg in mutable
                        and may_change_caller(k.value)
                        or k.arg is None
                        and any(may_change_caller(k.value, n) for n in mutable)
                        for k in node.keywords
                    )
                ):
                    return True
        name = (
            fn.__name__
            if isinstance(
                fn,
                (
                    types.BuiltinFunctionType,
                    types.FunctionType,
                    types.MethodType,
                    types.MethodDescriptorType,
                ),
            )
            else ""
        )
        # A Python host helper can mutate a tensor without an in-place
        # suffix (for example functional.relu(x, inplace=True)).
        if (
            name.endswith("_")
            and not name.endswith("__")
            or isinstance(fn, types.FunctionType)
            or any(
                fn is f
                for f in (
                    operator.iadd,
                    operator.isub,
                    operator.imul,
                    operator.imatmul,
                    operator.itruediv,
                    operator.ifloordiv,
                    operator.imod,
                    operator.ipow,
                    operator.iand,
                    operator.ior,
                    operator.ixor,
                    operator.ilshift,
                    operator.irshift,
                    operator.setitem,
                    operator.delitem,
                )
            )
        ) and any(
            may_change_caller(v)
            for v in (*node.args, *(k.value for k in node.keywords))
        ):
            return True
        if any(
            k.arg == "out"
            and may_change_caller(k.value)
            or k.arg is None
            and may_change_caller(k.value, "out")
            for k in node.keywords
        ):
            return True
    return False


def _capture_device_host_alias_writes(
    bound: BoundKernel,
    effects: _BoundMemoryWrites,
    args: tuple[Any, ...],
    declared: list[str],
    *,
    spec: dict[str, Any] | None = None,
) -> bool:
    """A newly admitted reference may expose an input write to AOT."""
    host = bound.host_function
    assert host is not None
    if host.unresolved_storage_name is not None:
        # A functional backend could otherwise discard the old HOP before
        # regular lowering diagnoses the unresolved storage operand.
        return True
    if not host.stable_alias_sources:
        return False
    params, actual, unknown = effects.arguments, effects.actual, effects.opaque
    declared.extend(name for name in params if name in actual and name not in declared)
    if _host_mutates_caller(bound, params):
        return True
    if not declared:
        return unknown
    # This path deliberately has no general functional backing-storage
    # reconstruction. Require ordinary supplied tensors and a private
    # clone with the original canonical geometry.
    if any(
        isinstance(v, (tuple, list, dict))
        and any(isinstance(x, torch.Tensor) for x in pytree.tree_leaves(v))
        for v in args
    ):
        return True
    if any(
        name not in params or not _complete_host_alias_input(params[name])
        for name in declared
    ):
        return True
    if _may_read_external_tensor(host) or any(
        isinstance(node, ast.Attribute)
        and isinstance(node, ExtendedAST)
        and node._type_info is not None
        and node.attr in {"data_ptr", "_cdata", "storage", "untyped_storage"}
        for stmt in host.body
        for node in ast.walk(stmt)
    ):
        return True
    if spec is not None:
        spec[_DEVICE_HOST_ALIAS_FULL_STORAGE] = tuple(declared)
    return unknown


def _direct_keyword_sites(
    bound: BoundKernel,
) -> dict[tuple[SourceLocation, object], str]:
    """Map fixed keyword memory call sites to their direct tensor parameters."""
    host = bound.host_function
    assert host is not None
    if host.stable_alias_sources or host.unresolved_storage_name is not None:
        return {}
    tensors = _bind_param_tensors(host)
    scalars = {
        name
        for name, value in host.params.arguments.items()
        if type(value) in (int, bool, float, str, type(None))
        or isinstance(
            value,
            (torch.SymInt, torch.SymBool, torch.SymFloat, torch.dtype, torch.device),
        )
    }
    if len(tensors) + len(scalars) != len(host.params.arguments):
        return {}

    local_names = {
        n.id
        for statement in host.body
        for n in ast.walk(statement)
        if isinstance(n, ast.Name) and isinstance(n.ctx, (ast.Store, ast.Del))
    }

    def fixed_reference(expr: ast.expr) -> bool:
        if not isinstance(expr, ExtendedAST) or not isinstance(
            expr._type_info, CallableType
        ):
            return False
        callee = expr._type_info.value
        fields = []
        while isinstance(expr, ast.Attribute):
            fields.append(expr.attr)
            expr = expr.value
        if not (
            isinstance(expr, ast.Name)
            and isinstance(expr, ExtendedAST)
            and expr._type_info is not None
            and isinstance(expr._type_info.origin, GlobalOrigin)
            and expr.id not in local_names
            and expr.id not in host.params.arguments
        ):
            return False
        if not fields or not isinstance(expr._type_info, PythonModuleType):
            # A user-module attribute or bare function alias may be rebound
            # after Dynamo captures the HOP, even if it currently names a
            # framework function. Keep that wrapper on the ordinary route.
            return False
        module = expr._type_info.value
        path = tuple(reversed(fields))
        # These origins are rendered as framework imports. User-module
        # globals have AttributeOrigin(SOURCE_MODULE, name) and are read again
        # whenever the generated host wrapper runs.
        pinned_import = expr._type_info.origin.name
        if module is torch and pinned_import == "torch":
            return (path == ("numel",) and callee is torch.numel) or (
                path == ("Tensor", "numel") and callee is torch.Tensor.numel
            )
        if module is helion and pinned_import == "helion" and path[:1] == ("language",):
            module, path, pinned_import = hl, path[1:], "hl"
        return (
            module is hl
            and pinned_import == "hl"
            and len(path) == 1
            and path[0] == getattr(callee, "__name__", None)
            and vars(hl).get(path[0]) is callee
        )

    def numel_operand(call: ast.Call) -> ast.expr | None:
        fn = call.func
        if not (
            fixed_reference(fn)
            and isinstance(fn, ExtendedAST)
            and isinstance(fn._type_info, CallableType)
            and any(
                fn._type_info.value is op for op in (torch.numel, torch.Tensor.numel)
            )
        ):
            return None
        if len(call.args) == 1 and not call.keywords:
            return call.args[0]
        if (
            not call.args
            and len(call.keywords) == 1
            and call.keywords[0].arg == "input"
        ):
            return call.keywords[0].value
        return None

    def scalar(expr: ast.expr) -> bool:
        if isinstance(expr, ast.Constant):
            return type(expr.value) in (int, bool, float, str, type(None))
        if isinstance(expr, ast.Name):
            return expr.id in scalars
        if isinstance(expr, (ast.Tuple, ast.List)):
            return all(scalar(item) for item in expr.elts)
        if isinstance(expr, ast.UnaryOp):
            return scalar(expr.operand)
        if isinstance(expr, ast.BinOp):
            return scalar(expr.left) and scalar(expr.right)
        if isinstance(expr, ast.Subscript):
            return scalar(expr.value) and scalar(expr.slice)
        if isinstance(expr, ast.Call):
            operand = numel_operand(expr)
            if isinstance(operand, ast.Name) and operand.id in tensors:
                return True
            if (
                isinstance(expr.func, ExtendedAST)
                and isinstance(expr.func._type_info, CallableType)
                and expr.func._type_info.value is register_block_size
                and fixed_reference(expr.func)
            ):
                return all(scalar(arg) for arg in expr.args) and not expr.keywords
            return (
                isinstance(expr.func, ast.Attribute)
                and isinstance(expr.func.value, ast.Name)
                and expr.func.value.id in tensors
                and expr.func.attr in {"size", "numel", "dim", "ndimension"}
                and all(scalar(arg) for arg in expr.args)
                and not expr.keywords
            )
        return (
            isinstance(expr, ast.Attribute)
            and isinstance(expr.value, ast.Name)
            and expr.value.id in tensors
            and expr.attr in {"shape", "ndim"}
        )

    roots = set(host.device_ir.root_nodes)
    direct_uses: set[ast.AST] = set()
    for stmt in host.body:
        if (
            stmt in roots
            and isinstance(stmt, ast.For)
            and isinstance(stmt.iter, ast.Call)
        ):
            fn = stmt.iter.func
            if not (
                isinstance(fn, ExtendedAST)
                and isinstance(fn._type_info, CallableType)
                and fn._type_info.value in (tile, grid)
                and fixed_reference(fn)
                and all(scalar(arg) for arg in stmt.iter.args)
                and all(
                    kw.arg is not None and scalar(kw.value) for kw in stmt.iter.keywords
                )
            ):
                return {}
        elif isinstance(stmt, ast.Return):
            if stmt.value is None or isinstance(stmt.value, ast.Constant):
                continue
            if isinstance(stmt.value, ast.Name) and stmt.value.id in tensors:
                direct_uses.add(stmt.value)
            else:
                return {}
        elif isinstance(stmt, (ast.Assign, ast.AnnAssign)):
            if isinstance(stmt, ast.Assign):
                if len(stmt.targets) != 1:
                    return {}
                target = stmt.targets[0]
            else:
                if stmt.value is None:
                    # Python evaluates the receiver of an attribute or
                    # subscript annotation even without an assigned value.
                    if not isinstance(stmt.target, ast.Name):
                        return {}
                    continue
                target = stmt.target
            rhs = stmt.value
            if rhs is None or not scalar(rhs):
                return {}
            names = (
                target.elts if isinstance(target, (ast.Tuple, ast.List)) else (target,)
            )
            if not all(isinstance(n, ast.Name) and n.id not in tensors for n in names):
                return {}
            scalars.update(n.id for n in names if isinstance(n, ast.Name))
        elif (
            isinstance(stmt, ast.Expr)
            and isinstance(stmt.value, ast.Constant)
            and type(stmt.value.value) is str
        ):
            continue
        else:
            return {}

    parents = {
        n: p
        for root in host.body
        for p in ast.walk(root)
        for n in ast.iter_child_nodes(p)
    }
    sites: dict[tuple[SourceLocation, object], str] = {}
    positional_sites: set[tuple[SourceLocation, object]] = set()
    for op in parents:
        if (
            not isinstance(op, ast.Call)
            or not isinstance(op.func, ExtendedAST)
            or not isinstance(op.func._type_info, CallableType)
        ):
            continue
        measured = numel_operand(op)
        if isinstance(measured, ast.Name) and measured.id in tensors:
            direct_uses.add(measured)
            continue
        fn = op.func._type_info.value
        if not fixed_reference(op.func):
            continue
        if (
            fn is not load
            and fn is not store
            and not any(fn is atomic for atomic in ATOMIC_OPS)
        ):
            continue
        key = "tensor" if fn in (load, store) else "target"
        target = op.args[0] if op.args else None
        if target is None:
            for kw in op.keywords:
                if kw.arg == key:
                    target = kw.value
                elif kw.arg is None and isinstance(kw.value, ast.Dict):
                    for field, value in zip(
                        kw.value.keys, kw.value.values, strict=True
                    ):
                        if isinstance(field, ast.Constant) and field.value == key:
                            target = value
        if isinstance(target, ast.Name) and target.id in tensors:
            direct_uses.add(target)
            if (
                fn is not load
                and isinstance(op, ExtendedAST)
                and type(op._location) is SourceLocation
            ):
                site = (op._location, fn)
                if op.args:
                    positional_sites.add(site)
                else:
                    sites[site] = target.id

    # A transformation may duplicate a location. Only a site unambiguously
    # from the keyword spelling is eligible; positional writes keep their path.
    for site in positional_sites:
        sites.pop(site, None)
    if not sites:
        return {}
    for node, parent in parents.items():
        if (
            not isinstance(node, ast.Name)
            or node.id not in tensors
            or node in direct_uses
        ):
            continue
        if (
            isinstance(parent, ast.AnnAssign)
            and parent.value is None
            and parent.target is node
        ):
            continue
        if not isinstance(node.ctx, ast.Load):
            return {}
        if isinstance(node, ExtendedAST) and node._type_info is None:
            # Untaken constexpr statements do not consume this input.
            continue
        if isinstance(parent, ast.Subscript) and parent.value is node:
            continue
        if isinstance(parent, ast.Attribute) and parent.value is node:
            if parent.attr in {"shape", "ndim", "dtype", "device"}:
                continue
            consumer = parents.get(parent)
            if (
                parent.attr in {"size", "numel", "dim", "ndimension"}
                and isinstance(consumer, ast.Call)
                and consumer.func is parent
            ):
                continue
        return {}
    return sites


def _container_arguments(args: Sequence[object]) -> tuple[bool, bool]:
    """Tensor-bearing containers, and calls newly admitted by unpacking.

    Nested containers used to be numbered by top-level items. FX also
    kept separate list/dict constants immutable on the container path.
    """
    mixed = newly_unpacked = False
    for value in args:
        if not isinstance(value, (list, tuple, dict)):
            continue
        leaves, spec = pytree.tree_flatten(value)
        if any(isinstance(item, torch.Tensor) for item in leaves):
            mixed = True
            newly_unpacked |= any(not child.is_leaf() for child in _children(spec))
        else:
            newly_unpacked |= any(
                isinstance(node, (list, dict)) for node in _constant_nodes(value)
            )
    return mixed, mixed and newly_unpacked


def _constant_nodes(value: object) -> Iterator[object]:
    yield value
    if type(value) is tuple:
        for item in value:
            yield from _constant_nodes(item)


def _uses_absolute_storage(host: HostFunction) -> bool:
    """A clone need not start at the same offset in its storage."""
    for stmt in host.body:
        for node in ast.walk(stmt):
            if isinstance(node, ast.Attribute) and node.attr in (
                "storage_offset",
                "as_strided",
                "as_strided_copy",
                "as_strided_scatter",
            ):
                return True
            if not isinstance(node, ast.Call) or not isinstance(node.func, ExtendedAST):
                continue
            callee = node.func._type_info
            if isinstance(callee, TensorAttributeType) and callee.attr() in (
                "storage_offset",
                "as_strided",
                "as_strided_scatter",
            ):
                return True
            if not isinstance(callee, CallableType):
                continue
            fn = callee.value
            if any(
                fn is op
                for op in (
                    torch.as_strided,
                    torch.as_strided_copy,
                    torch.as_strided_scatter,
                    torch.Tensor.as_strided,
                    torch.Tensor.as_strided_scatter,
                    torch.Tensor.storage_offset,
                )
            ):
                return True
            if isinstance(fn, (torch._ops.OpOverload, torch._ops.OpOverloadPacket)):
                schemas = (
                    (fn._schema,)
                    if isinstance(fn, torch._ops.OpOverload)
                    else fn._schemas.values()
                )
                if any(
                    schema.name.startswith("aten::as_strided")
                    or schema.name
                    in ("aten::storage_offset", "aten::sym_storage_offset")
                    for schema in schemas
                ):
                    return True
    return False


def _container_writes(
    bound: BoundKernel,
    effects: _BoundMemoryWrites,
    flat_leaves: list[object],
    supplied: set[str] | None,
    *,
    newly_unpacked: bool,
    root_tracer: bool,
) -> _BoundMemoryWrites | None:
    """Recover destinations lost when a host function unpacks an argument.

    A functional call writes a private clone. Do not let that clone escape
    through a view or turn a runtime choice of return value into the input
    sampled during capture.
    """
    host = bound.host_function
    assert host is not None
    if not newly_unpacked and (
        not root_tracer
        or (
            effects.actual
            and effects.actual.issubset(
                _mutated_params(host.body, _bind_param_tensors(host))
            )
        )
    ):
        return None
    params = effects.arguments
    omitted = supplied is not None and any(
        name.partition(".")[0] not in supplied for name in params
    )

    def known_result(t: torch.Tensor) -> bool:
        if any(t is arg for arg in params.values()):
            return True
        origins = bound.env.tensor_storage_provenance(t)
        return bool(origins) and all(fresh for _, fresh in origins or ())

    returns_input = any(t is arg for t in flat_leaves for arg in params.values())
    if (
        omitted
        or effects.opaque
        or effects.unknown_write
        or _host_mutates_caller(bound, params)
        or any(not known_result(t) for t in flat_leaves if isinstance(t, torch.Tensor))
        or (
            (newly_unpacked or returns_input or effects.actual)
            and _host_result_metadata_is_unmodeled(host)
        )
        or (
            effects.actual
            and (
                not root_tracer
                or host.stable_alias_sources
                or _may_read_external_tensor(host)
                or _uses_absolute_storage(host)
            )
        )
    ):
        if newly_unpacked:
            # The old path rejected the arguments. Do not now admit the
            # call without being able to account for its effects.
            raise RuntimeError(
                "torch.compile cannot preserve a Helion container call "
                "with an unproven destination or output alias"
            )
        return None
    # Distinguish a proved read-only call from the fallback above. A
    # pass-through result can only be restored if no write would be lost.
    return effects


def _record_container_writes(
    effects: _BoundMemoryWrites | None,
    declared: list[str],
    spec: dict[str, Any],
) -> None:
    if effects is None or not effects.actual:
        return
    declared.extend(
        name
        for name in effects.arguments
        if name in effects.actual and name not in declared
    )
    if effects.views:
        spec[_DEVICE_HOST_ALIAS_FULL_STORAGE] = tuple(declared)
    else:
        # Reuse the write guards and shared clone for repeated graph values.
        spec[_CONTAINER_WRITES] = tuple(declared)


def _record_direct_keyword_writes(
    host: HostFunction,
    writes: _BoundMemoryWrites,
    declared: list[str],
    spec: dict[str, Any],
    supplied: set[str] | None,
) -> None:
    if supplied is not None and not writes.arguments.keys() <= supplied:
        return
    params = writes.arguments
    # A positional store and an inactive keyword store can name the same
    # tensor. Only the exact keyword call emitted by the graph is newly handled.
    verified = writes.keyword
    if not verified:
        return
    declared.extend(
        name for name in params if name in verified and name not in declared
    )
    spec[_KEYWORD_WRITES] = tuple(declared)
    unexplained = any(
        not any(
            params[name] is params[writer] for writer in declared if writer in params
        )
        for name in writes.actual - set(declared)
    )
    if (
        writes.opaque
        or writes.unknown_write
        or unexplained
        or writes.views
        or _may_read_external_tensor(host)
    ):
        spec[_KEYWORD_WRITE_ERROR] = (
            "the kernel also uses an opaque or unproven storage operand"
        )


def _input_alignment(tensor: torch.Tensor) -> tuple[bool, bool]:
    """Capture offset and address alignment independently. Per-compile
    options can override Inductor's offset test after Dynamo capture."""
    return (
        statically_known_true(
            tensor.storage_offset() * tensor.element_size() % GPU_ALIGN_BYTES == 0
        ),
        is_fake(tensor) or tensor.data_ptr() % GPU_ALIGN_BYTES == 0,
    )


def _install_alignment_guard(
    builder: GuardBuilder, guard: Guard, *, expected: tuple[bool, bool]
) -> None:
    builder.get_guard_manager(guard).add_lambda_guard(
        lambda value: _input_alignment(value) == expected,
        ["Helion host observes storage before Inductor alignment copies"],
        guard.user_stack,
    )


def _guard_alignment(
    root: TensorSource, name: str, alignments: dict[str, tuple[bool, bool]]
) -> None:
    if root.source is not None and is_gpu(root.example.device.type):
        aligned = _input_alignment(root.example)
        install_guard(
            root.source.make_guard(partial(_install_alignment_guard, expected=aligned))
        )
        alignments[name] = aligned


def _storage_inputs(
    tx: InstructionTranslatorBase, storages: AbstractSet[torch.UntypedStorage]
) -> Iterator[TensorSource]:
    """Outer inputs backing a graph value, including lifted nested inputs."""
    for node in tx.output.root_tracer.graph.find_nodes(op="placeholder"):
        arg = node.meta.get("grapharg")
        if (
            arg is not None
            and arg.source is not None
            and isinstance(arg.fake_tensor, torch.Tensor)
            and arg.fake_tensor.untyped_storage() in storages
            and isinstance(arg.example, torch.Tensor)
        ):
            yield TensorSource(arg.source, arg.example, arg.fake_tensor)


class _ReturnedStorages:
    """Storage choices of earlier effectful HOPs in one Dynamo trace.

    Their fake returns are independent allocations even when the host will
    return an operand. Key by fake storage so a view of a return retains
    its choices, including across lifted placeholders in a nested graph.
    """

    def __init__(self) -> None:
        self.sources: dict[torch.UntypedStorage, set[torch.UntypedStorage]] = {}
        self.exposed: set[torch.UntypedStorage] = set()

    def record(self, hop: torch.fx.Node, spec: dict[str, Any]) -> None:
        # HOP outputs omit scalars. Direct aliases are replaced by the
        # original Dynamo variables, so only track the remaining tensors.
        tensor_indices = (
            i for i, leaf in enumerate(spec["leaf_specs"]) if leaf["type"] == "tensor"
        )
        results = {
            value.untyped_storage()
            for i, value in zip(tensor_indices, hop.meta["example_value"], strict=True)
            if i not in spec["direct_aliases"]
        }
        if not results:
            return
        # As in _KernelEffect.mutation_targets, a non-direct return can
        # select any operand, including an earlier such return.
        sources: set[torch.UntypedStorage] = set()
        for node in cast("dict[str, object]", hop.kwargs["tensor_args"]).values():
            if isinstance(node, torch.fx.Node) and isinstance(
                value := node.meta.get("example_value"), torch.Tensor
            ):
                storage = value.untyped_storage()
                sources.add(storage)
                sources.update(self.sources.get(storage, ()))
        for storage in results:
            self.sources[storage] = sources
        self.exposed.update(results)
        self.exposed.update(sources)

    def needs_original_inputs(
        self,
        spec: dict[str, Any],
        args: dict[VariableTracker, VariableTracker],
        tx: InstructionTranslatorBase,
    ) -> bool:
        # A private copy can separate a selected reader from a writer, or
        # hide a write through the selected tensor from its original owner.
        writes = spec["mutated_inputs"]
        if not self.sources or not writes:
            return False
        destinations = {
            value.untyped_storage()
            for key, arg in args.items()
            if key.as_python_constant() in writes
            and isinstance(value := _unwrap_arg(arg), torch.Tensor)
        }
        if not destinations.isdisjoint(self.exposed):
            return True
        # Even separate storage objects can wrap the same memory. Guard a
        # decision to keep cloning against these inputs overlapping on reuse.
        peers = list(_storage_inputs(tx, self.exposed))
        return any(
            not guarded_spans_separate(dest, peer, False, False)
            for dest in _storage_inputs(tx, destinations)
            for peer in peers
            if dest.example.device == peer.example.device
        )


def _guard_effectful_inputs(
    spec: dict[str, Any],
    args: dict[VariableTracker, VariableTracker],
    tx: InstructionTranslatorBase,
    returned: _ReturnedStorages,
) -> list[TensorSource]:
    """Preserve repeated operands when binding for cross-lane barriers, and
    guard against Inductor silently aligning inputs by copying them."""
    owners: dict[torch.fx.Node, str] = {}
    storages: dict[str, torch.UntypedStorage] = {}
    roots: dict[str, list[TensorSource]] = {}
    same = {}
    alignments: dict[str, tuple[bool, bool]] = {}
    written = {}
    for key, arg in args.items():
        proxy = arg.as_proxy()
        value = _unwrap_arg(arg)
        if not isinstance(proxy, torch.fx.Proxy) or not isinstance(value, torch.Tensor):
            continue
        name = key.as_python_constant()
        owner = owners.setdefault(proxy.node, name)
        storage = value.untyped_storage()
        if name != owner:
            same[name] = owner
            continue
        storages[name] = storage
        if choices := returned.sources.get(storage):
            # A write through the result can also reach the peers of an
            # operand the earlier kernel only read. The producer already
            # guarded the alignment of each such operand.
            roots[name] = list(_storage_inputs(tx, choices))
            continue
        root, _, _ = tensor_argument_source(tx, proxy.node, value, arg.source)
        if root is None and not tx.output.is_root_tracer():
            root = next(_storage_inputs(tx, {storage}), None)
        if root is not None and root.source is not None:
            roots[name] = [root]
            _guard_alignment(root, name, alignments)
    if same:
        spec[_KEYWORD_SAME_INPUTS] = same
    # Distinct views stay distinct objects. The backend must still see a
    # possible overlap when planning cross-lane memory dependencies.
    destinations = {same.get(n, n) for n in spec["mutated_inputs"]}
    shared = []
    # Independently wrapped inputs can overlap despite separate PyTorch
    # storages. The graph finalizer guards these relationships for reuse.
    for name, storage in storages.items():
        if name not in destinations:
            continue
        candidates = roots.get(name, [])
        for root in candidates:
            if root.source is not None:
                written[root.source] = root
        aliases = [
            other
            for other, peer_storage in storages.items()
            if name != other
            and (
                storage == peer_storage
                or any(
                    not spans_separate(root.example, peer.example, False, False)
                    for root in candidates
                    for peer in roots.get(other, [])
                )
            )
        ]
        if aliases:
            shared.append((name, *aliases))
    if shared:
        spec[_SHARED_STORAGE] = shared
    # The guard selects the Dynamo graph. Keep the choice in Inductor's
    # graph cache key as well.
    if alignments:
        spec[_GUARD_ALIGNMENT] = alignments
    return list(written.values())


def _frame_aliases(
    graph: torch.fx.Graph,
    written: list[TensorSource],
    known: frozenset[torch.fx.Node] = frozenset(),
) -> dict[torch.fx.Node, TensorSource]:
    peers = {}
    for node in graph.nodes:
        if node in known:
            continue
        arg = node.meta.get("grapharg")
        if (
            node.op != "placeholder"
            or arg is None
            or arg.source is None
            or not isinstance(arg.example, torch.Tensor)
        ):
            continue
        peer = TensorSource(arg.source, arg.example, arg.fake_tensor)
        overlaps = False
        for root in written:
            if (
                root.source != peer.source
                and root.example.device == peer.example.device
            ):
                overlaps |= not guarded_spans_separate(root, peer, False, False)
        if overlaps:
            peers[node] = peer
    return peers


def _check_late_aliases(
    graph: torch.fx.GraphModule,
    *,
    written: list[TensorSource],
    known: frozenset[torch.fx.Node],
) -> None:
    # A closed nested graph cannot lift another operand. Check inputs
    # first mentioned after the nested call and guard their storage too.
    if _frame_aliases(graph.graph, written, known):
        raise RuntimeError(
            "A nested Helion write overlaps an input first used after the call"
        )


def _nested_mutation_peers(
    tx: InstructionTranslatorBase,
    written: list[TensorSource],
    spec: dict[str, Any],
) -> dict[str, torch.fx.Proxy]:
    root = tx.output.root_tracer
    known = frozenset(root.graph.nodes)
    peers = {}
    alignments = dict(spec.get(_GUARD_ALIGNMENT, {}))
    for node, peer in _frame_aliases(root.graph, written).items():
        name = f"{_MUTATION_PEER}{len(peers)}"
        # Dynamo lifts this free variable with the other operands.
        peers[name] = torch.fx.Proxy(node, root)
        _guard_alignment(peer, name, alignments)
    if alignments:
        spec[_GUARD_ALIGNMENT] = alignments
    tx.output.add_graph_finalizer(
        partial(_check_late_aliases, written=written, known=known)
    )
    return peers


def _order_frame_aliases(
    graph: torch.fx.GraphModule, *, hop: torch.fx.Node, written: list[TensorSource]
) -> None:
    """A caller can supply another view of the destination, even after
    the kernel call. Order accesses to that input too. Passing it as an
    extra dependency keeps it in the graph key without changing the kernel
    arguments or asking AOT to replace views by newly constructed ones."""
    if hop.graph is not graph.graph or hop not in graph.graph.nodes:
        return
    peers: dict[str, torch.fx.Node] = {}
    spec = dict(cast("dict[str, Any]", hop.kwargs["output_spec"]))
    alignments = dict(spec.get(_GUARD_ALIGNMENT, {}))
    for node, peer in _frame_aliases(graph.graph, written).items():
        name = f"{_MUTATION_PEER}{len(peers)}"
        peers[name] = node
        _guard_alignment(peer, name, alignments)
    if peers:
        if alignments:
            spec[_GUARD_ALIGNMENT] = alignments
        operands = cast("dict[str, torch.fx.node.Argument]", hop.kwargs["tensor_args"])
        hop.kwargs = {
            **hop.kwargs,
            "tensor_args": {**operands, **peers},
            "output_spec": spec,
        }
        graph.recompile()


def _install_host_alias_guard(
    builder: GuardBuilder, guard: Guard, *, expected: bool
) -> None:
    builder.get_guard_manager(guard).add_lambda_guard(
        lambda value: _complete_host_alias_input(value) == expected,
        ["Helion stable alias destination geometry"],
        guard.user_stack,
    )


def _nonoverlapping_write(t: torch.Tensor) -> bool:
    if t.layout != torch.strided or t.is_conj() or t.is_neg():
        return False
    if t.is_contiguous() or statically_known_true(t.numel() == 0):
        return True
    span = 1
    axes = sorted(
        zip(t.stride(), t.shape, strict=True),
        key=lambda axis: (
            int(axis[0].node.hint or 0)
            if isinstance(axis[0], torch.SymInt)
            else axis[0]
        ),
    )
    for stride, size in axes:
        if statically_known_true(size <= 1):
            continue
        if not statically_known_true(stride >= span):
            return False
        span += (size - 1) * stride
    return True


def _build_nonoverlapping_write_guard(
    builder: GuardBuilder, guard: Guard, *, expected: bool
) -> None:
    builder.get_guard_manager(guard).add_lambda_guard(
        lambda t: _nonoverlapping_write(t) == expected,
        ["Helion writable coordinates do not overlap"],
        guard.user_stack,
    )


def _disjoint_basic_views(left: torch.fx.Node, right: torch.fx.Node) -> bool:
    """Prove offset-relative bounds for slices of the same graph input."""

    def base(node: torch.fx.Node) -> torch.fx.Node | None:
        while node.op == "call_function" and node.target is operator.getitem:
            parent, key = node.args
            indices = key if isinstance(key, tuple) else (key,)
            if not isinstance(parent, torch.fx.Node) or not all(
                type(index) is int
                or isinstance(index, slice)
                and all(
                    part is None or type(part) is int
                    for part in (index.start, index.stop, index.step)
                )
                for index in indices
            ):
                return None
            node = parent
        return node if node.op == "placeholder" else None

    root = base(left)
    if root is None or base(right) is not root:
        return False

    a_value = left.meta.get("example_value")
    b_value = right.meta.get("example_value")
    if (
        isinstance(a_value, torch.Tensor)
        and isinstance(b_value, torch.Tensor)
        and all(
            t.layout == torch.strided
            and all(
                type(v) is int for v in (*t.size(), *t.stride(), t.storage_offset())
            )
            and all(stride >= 0 for stride in t.stride())
            for t in (a_value, b_value)
        )
    ):
        if a_value.numel() == 0 or b_value.numel() == 0:
            return True
        # Basic slicing keeps both byte layouts relative to the same graph
        # input. Reuse the binder's proof for interleaved rows/columns.
        offset = (
            b_value.storage_offset() * b_value.element_size()
            - a_value.storage_offset() * a_value.element_size()
        )
        return not _bytes_meet(
            int(offset), _byte_layout(a_value), _byte_layout(b_value)
        )

    def bounds(
        node: torch.fx.Node,
    ) -> tuple[int | torch.SymInt, int | torch.SymInt] | None:
        t = node.meta.get("example_value")
        if not isinstance(t, torch.Tensor) or t.layout != torch.strided:
            return None
        if statically_known_true(t.numel() == 0):
            return (0, 0)
        if not all(statically_known_true(s >= 0) for s in t.stride()):
            return None
        first = t.storage_offset()
        extent = 1 + sum((n - 1) * s for n, s in zip(t.shape, t.stride(), strict=True))
        return first * t.element_size(), (first + extent) * t.element_size()

    a, b = bounds(left), bounds(right)
    return (
        a is not None
        and b is not None
        and (statically_known_true(a[1] <= b[0]) or statically_known_true(b[1] <= a[0]))
    )


def _guard_accepted_host_alias(
    spec: dict[str, Any],
    args: dict[VariableTracker, VariableTracker],
    tx: InstructionTranslatorBase,
) -> tuple[dict[Source, tuple[torch.Tensor, bool]], set[Source]] | None:
    logical_writes = spec.get(_CONTAINER_WRITES, spec.get(_KEYWORD_WRITES))
    logical = logical_writes is not None
    writes = logical_writes if logical else spec.get(_DEVICE_HOST_ALIAS_FULL_STORAGE)
    if not writes:
        return None
    if logical and not tx.output.is_root_tracer() and not spec.get(_EFFECTFUL):
        # A nested tracer's placeholders lack the outer graphargs. Only
        # ordered calls lift and guard peers with _nested_mutation_peers.
        spec[_KEYWORD_WRITE_ERROR] = (
            "the enclosing graph cannot guard the storage of a nested Helion write"
        )
        return None
    error = _KEYWORD_WRITE_ERROR if logical else _DEVICE_HOST_ALIAS_MUTATION
    roots = []
    supplied = set()
    fresh_storages: dict[torch.UntypedStorage, tuple[set[torch.fx.Node], bool]] = {}
    aliases: dict[torch.fx.Node, list[str]] = {}
    for key, value in args.items():
        proxy = value.as_proxy()
        if not isinstance(proxy, torch.fx.Proxy) or not isinstance(
            actual := _unwrap_arg(value), torch.Tensor
        ):
            continue
        name = key.as_python_constant()
        supplied.add(name)
        aliases.setdefault(proxy.node, []).append(name)
        root, direct, fresh = tensor_argument_source(
            tx, proxy.node, actual, value.source
        )
        if logical and name in writes:
            if root is not None and direct and root.source is not None:
                safe = _nonoverlapping_write(root.example)
                install_guard(
                    root.source.make_guard(
                        partial(_build_nonoverlapping_write_guard, expected=safe)
                    )
                )
            else:
                safe = _nonoverlapping_write(actual)
            if not safe:
                spec[error] = (
                    "the destination has overlapping coordinates or an unrepresentable view"
                )
                return None
        if root is None:
            nodes, prior_write = fresh_storages.get(
                actual.untyped_storage(), (set(), False)
            )
            if (
                not fresh
                or nodes
                and (not logical or nodes != {proxy.node})
                and (prior_write or name in writes)
                or name in writes
                and not logical
                and not _complete_host_alias_input(actual)
            ):
                spec[error] = True
                return None
            nodes.add(proxy.node)
            fresh_storages[actual.untyped_storage()] = (
                nodes,
                prior_write or name in writes,
            )
            continue
        roots.append((name, root, proxy.node, logical and direct))
        if name in writes:
            if root.source is None:
                spec[error] = True
                return None
            if not logical:
                safe = _complete_host_alias_input(root.example)
                if not _complete_host_alias_input(actual):
                    spec[error] = True
                install_guard(
                    root.source.make_guard(
                        partial(_install_host_alias_guard, expected=safe)
                    )
                )
                if not safe:
                    spec[error] = True
    if not set(writes).issubset(supplied):
        spec[error] = True
        return None
    for i, (name, a, left, logical_a) in enumerate(roots):
        for peer, b, right, logical_b in roots[i + 1 :]:
            if name in writes or peer in writes:
                if logical and (left is right or _disjoint_basic_views(left, right)):
                    continue
                if not guarded_spans_separate(a, b, logical_a, logical_b):
                    spec[error] = True
    if logical:
        same = {}
        for names in aliases.values():
            owner = next((n for n in names if n in writes), None)
            if owner is not None:
                same.update((n, owner) for n in names if n != owner)
        if same:
            spec[_KEYWORD_SAME_INPUTS] = same
    written = {
        r.source: (r.example, logical_input)
        for n, r, _, logical_input in roots
        if n in writes and r.source is not None
    }
    known = {r.source for _, r, _, _ in roots if r.source is not None}
    return (written, known) if written else None


def _writes_through_a_view(
    kernel: Kernel, args: tuple[Any, ...], supplied: set[str] | None = None
) -> bool:
    """Whether a call of ``kernel`` with ``args`` writes a param through a view:
    the param it writes in place is itself a view, or its host code takes a
    view of a param (``xs = x[:2]``) that the device code writes."""
    bound = kernel._bind_isolated(args)
    host_function = bound.host_function
    assert host_function, "kernel binding succeeded but host_function is None"
    if host_function.stable_alias_sources:
        return True
    bind_param_tensors = _bind_param_tensors(host_function)
    call_args = dict(zip(kernel.signature.parameters, args, strict=False))
    writes = set(_detect_mutated_inputs(host_function.body, set(bind_param_tensors)))
    sites = (
        _direct_keyword_sites(bound)
        if supplied is None or bind_param_tensors.keys() <= supplied
        else None
    )
    if sites or bound.env.host_subscript_bases:
        effects = _bound_memory_destinations(bound, sites)
        # Synthetic storage can hide a view from the AST's identity check.
        if effects.computed_view_write and not effects.stack_store:
            return True
        writes.update(effects.keyword)
    return any(
        isinstance(arg := call_args.get(name), torch.Tensor) and arg._is_view()
        for name in writes
    ) or bool(
        _params_written_through_host_views(host_function.body, bind_param_tensors)
    )


def _detect_output_aliases(
    flat_leaves: list[object],
    bind_param_tensors: dict[str, torch.Tensor],
) -> dict[int, tuple[str, bool]]:
    """Detect output-to-input aliases via tensor identity and storage checks.

    Uses the bound kernel's internal FakeTensors (from host_function.params)
    which share identity/storage with pass-through and view outputs.

    Returns:
        {flat_leaf_index: (input_name, is_direct_alias)} where is_direct_alias
        is True when the output is exactly the input (same tensor object).
    """
    id_to_name = {id(v): n for n, v in bind_param_tensors.items()}
    storage_to_name = {
        id(v.untyped_storage()): n for n, v in bind_param_tensors.items()
    }
    aliases: dict[int, tuple[str, bool]] = {}
    for i, leaf in enumerate(flat_leaves):
        if not isinstance(leaf, torch.Tensor):
            continue
        name = id_to_name.get(id(leaf))
        if name is not None:
            aliases[i] = (name, True)
        else:
            name = storage_to_name.get(id(leaf.untyped_storage()))
            if name is not None:
                aliases[i] = (name, False)
    return aliases


def _get_flat_output(
    host_function: object,
) -> tuple[list[object], pytree.TreeSpec | None, ast.expr | None]:
    """Get flattened output leaves, tree spec, and return AST from a host function."""
    body = getattr(host_function, "body", None)
    if body is None:
        return [], None, None
    for stmt in reversed(body):
        if isinstance(stmt, ast.Return):
            if stmt.value is None:
                return [], None, None
            type_info = getattr(stmt.value, "_type_info", None)
            if type_info is not None:
                proxy_result = type_info.proxy()
                flat, spec = pytree.tree_flatten(proxy_result)
                return flat, spec, stmt.value
            break
    return [], None, None


def _host_result_metadata_is_unmodeled(
    host: HostFunction,
    *,
    result: ast.expr | None = None,
) -> bool:
    """An isolated input preserves shape/type, but may lose view identity and offset."""
    device_nodes = {n for root in host.device_ir.root_nodes for n in ast.walk(root)}
    host_nodes = [
        n for stmt in host.body for n in ast.walk(stmt) if n not in device_nodes
    ]
    assigned: dict[str, int] = {}
    shadowed = {n.arg for n in host_nodes if isinstance(n, ast.arg)}
    for node in host_nodes:
        if isinstance(node, ast.Name) and isinstance(node.ctx, (ast.Store, ast.Del)):
            assigned[node.id] = assigned.get(node.id, 0) + 1
    fields = {}
    for stmt in host.body:
        if (
            isinstance(stmt, ast.Assign)
            and len(stmt.targets) == 1
            and isinstance(stmt.targets[0], ast.Name)
            and isinstance(stmt.value, ast.Constant)
            and type(stmt.value.value) is str
        ):
            name = stmt.targets[0].id
            if (
                assigned.get(name) == 1
                and name not in host.params.arguments
                and name not in shadowed
            ):
                fields[name] = stmt.value.value
    fields.update(
        {
            n: v
            for n, v in host.constexpr_args.items()
            if n not in assigned and n not in shadowed and type(v) is str
        }
    )

    def may_read_offset(node: ast.AST) -> bool:
        if not isinstance(node, ExtendedAST) or node._type_info is None:
            return False
        if isinstance(node, ast.Attribute):
            if node.attr in {
                "storage_offset",
                "_is_view",
                "_base",
                "_version",
                "storage",
                "untyped_storage",
                "data_ptr",
                "_cdata",
            }:
                return True
        if isinstance(node, ast.Call) and isinstance(node.func, ExtendedAST):
            callee = node.func._type_info
            safe_metadata = _TENSOR_METADATA_ATTRIBUTES | {"numel", "element_size"}
            if (
                isinstance(callee, TensorAttributeType)
                and callee.attr() not in safe_metadata
                and not isinstance(
                    node._type_info, (TensorType, SequenceType, DictType)
                )
            ):
                return True
            fn = callee.value if isinstance(callee, CallableType) else None
            if isinstance(fn, (torch._ops.OpOverload, torch._ops.OpOverloadPacket)):
                schemas = (
                    (fn._schema,)
                    if isinstance(fn, torch._ops.OpOverload)
                    else fn._schemas.values()
                )
                for schema in schemas:
                    qualified = schema.name
                    safe_schema = (
                        qualified
                        in {
                            "aten::size",
                            "aten::sym_size",
                            "aten::stride",
                            "aten::sym_stride",
                        }
                        and schema.overload_name in {"", "int"}
                        or qualified
                        in {
                            "aten::dim",
                            "aten::numel",
                            "aten::sym_numel",
                            "aten::element_size",
                            "aten::device",
                        }
                        and not schema.overload_name
                    )
                    if not safe_schema and any(
                        "Tensor" in str(arg.type) for arg in schema.arguments
                    ):
                        return True
            if (
                isinstance(callee, TensorAttributeType)
                and callee.attr() == "storage_offset"
            ):
                return True
            if (
                isinstance(callee, CallableType)
                and callee.value is torch.Tensor.storage_offset
            ):
                return True
        if not (
            isinstance(node, ast.Call)
            and isinstance(node.func, ExtendedAST)
            and isinstance(node.func._type_info, CallableType)
            and node.func._type_info.value is getattr
            and len(node.args) > 1
        ):
            return False
        parameter = node.args[1]
        key = (
            parameter.value
            if isinstance(parameter, ast.Constant)
            else fields.get(parameter.id)
            if isinstance(parameter, ast.Name)
            else None
        )
        # Both bound methods and class descriptors can observe this offset.
        return not isinstance(key, str) or key not in _TENSOR_METADATA_ATTRIBUTES | {
            "numel",
            "element_size",
        }

    if result is None:
        return any(may_read_offset(n) for n in host_nodes)

    # Follow the result's host dependencies. An assertion or an unrelated
    # scalar read cannot select its layout. An opaque helper can make the
    # choice internally without a visible storage_offset call.
    writes: dict[str, list[ast.AST]] = {}
    for node in host_nodes:
        if isinstance(node, ast.FunctionDef):
            writes.setdefault(node.name, []).append(node)
        if isinstance(
            node,
            (ast.Assign, ast.AnnAssign, ast.AugAssign, ast.If, ast.For, ast.NamedExpr),
        ):
            for part in ast.walk(node):
                if isinstance(part, ast.Name) and isinstance(part.ctx, ast.Store):
                    writes.setdefault(part.id, []).append(node)
    pending: list[ast.AST] = [result]
    seen: set[ast.AST] = set()
    while pending:
        current = pending.pop()
        if current in seen or current in device_nodes:
            continue
        seen.add(current)
        if may_read_offset(current):
            return True
        if isinstance(current, ast.Name) and isinstance(current.ctx, ast.Load):
            pending.extend(writes.get(current.id, ()))
        if isinstance(current, ExtendedAST) and current._observes_host_tensors:
            return True
        pending.extend(ast.iter_child_nodes(current))
    return False


def _final_tensor_aliases(host: HostFunction) -> dict[str, str | int]:
    """Local object bindings that still reach the final return."""
    stores: list[tuple[ast.stmt, set[str]]] = []
    mutable: set[str] = set()
    for stmt in host.body:
        names = set()
        for n in ast.walk(stmt):
            if isinstance(n, ast.Name) and isinstance(n.ctx, (ast.Store, ast.Del)):
                names.add(n.id)
            elif isinstance(n, (ast.Global, ast.Nonlocal)):
                mutable.update(n.names)
            elif isinstance(
                n, (ast.FunctionDef, ast.ClassDef, ast.ExceptHandler)
            ) and isinstance(n.name, str):
                names.add(n.name)
        # Unrolling can repeat the same AST object; every execution changes
        # the reaching names and therefore has its own list entry.
        stores.append((stmt, names))
    assigned = set().union(*(names for _, names in stores))
    constants = {
        n: v
        for n, v in host.constexpr_args.items()
        if type(v) is bool and n not in assigned and n not in mutable
    }
    aliases: dict[str, str | int] = {}
    serial = 0
    for stmt, bindings in stores:
        if isinstance(stmt, ast.AnnAssign) and stmt.value is None:
            continue
        value = None
        target = None
        if (
            isinstance(stmt, ast.Assign)
            and len(stmt.targets) == 1
            and isinstance(stmt.targets[0], ast.Name)
        ):
            target = stmt.targets[0].id
            value = stmt.value
        elif isinstance(stmt, ast.AnnAssign) and isinstance(stmt.target, ast.Name):
            target = stmt.target.id
            value = stmt.value
        if isinstance(value, ast.IfExp):
            test = value.test
            if isinstance(test, ast.Name) and test.id in constants:
                value = value.body if constants[test.id] else value.orelse
            elif isinstance(test, ast.Constant) and type(test.value) is bool:
                value = value.body if test.value else value.orelse
        if (
            target is not None
            and target not in mutable
            and isinstance(value, ast.Name)
            and value.id not in mutable
        ):
            aliases[target] = aliases.get(value.id, value.id)
        else:
            for n in bindings:
                serial += 1
                aliases[n] = serial
    return aliases


def _result_exprs(
    node: ast.expr | None, result: object, host: HostFunction | None = None
) -> list[ast.expr | None]:
    """An enclosing expression per result leaf, as precise as the syntax allows."""
    if (
        host is not None
        and isinstance(node, ast.Name)
        and isinstance(result, (list, tuple, dict))
    ):
        stores = [
            n
            for stmt in host.body
            for n in ast.walk(stmt)
            if isinstance(n, ast.Name)
            and n.id == node.id
            and isinstance(n.ctx, ast.Store)
        ]
        if len(stores) == 1 and node.id not in host.params.arguments:
            for stmt in host.body:
                if (
                    isinstance(stmt, ast.Assign)
                    and len(stmt.targets) == 1
                    and stmt.targets[0] is stores[0]
                    and isinstance(stmt.value, (ast.Tuple, ast.List, ast.Dict))
                ):
                    node = stmt.value
                    break
    if (
        isinstance(result, (list, tuple))
        and isinstance(node, (ast.List, ast.Tuple))
        and len(result) == len(node.elts)
    ):
        return [
            n
            for expr, part in zip(node.elts, result, strict=True)
            for n in _result_exprs(expr, part, host)
        ]
    if (
        isinstance(result, dict)
        and isinstance(node, ast.Dict)
        and all(isinstance(k, ast.Constant) for k in node.keys)
    ):
        values = {
            k.value: v
            for k, v in zip(node.keys, node.values, strict=True)
            if isinstance(k, ast.Constant)
        }
        return [
            n
            for key, part in result.items()
            for n in _result_exprs(values.get(key), part, host)
        ]
    return [node for _ in pytree.tree_leaves(result)]


def _returned_tensor_names(node: ast.expr | None, result: object) -> list[str | None]:
    """Names whose equality in the actual return implies object identity."""
    return [
        expr.id
        if (
            isinstance(leaf, torch.Tensor)
            and isinstance(expr, ast.Name)
            and isinstance(expr, ExtendedAST)
            and isinstance(expr._type_info, TensorType)
            and not expr._type_info.origin.is_global()
        )
        else None
        for expr, leaf in zip(
            _result_exprs(node, result), pytree.tree_leaves(result), strict=True
        )
    ]


def _install_zero_offset_guard(
    builder: GuardBuilder, guard: Guard, *, zero: bool
) -> None:
    builder.get_guard_manager(guard).add_lambda_guard(
        lambda value: (value.storage_offset() == 0) == zero,
        ["Helion return layout depends on whether the storage offset is zero"],
        guard.user_stack,
    )


class _ConditionalAlias(NamedTuple):
    name: str
    body: torch.Tensor
    orelse: torch.Tensor
    test: ast.expr


def _conditional_alias(
    host: HostFunction,
    expr: ast.expr | None,
    params: dict[str, torch.Tensor],
    assigned: dict[str, str | int],
) -> _ConditionalAlias | None:
    """A selection between an input and another tensor of the same shape."""
    if not isinstance(expr, ast.IfExp):
        return None
    arms = []
    name = None
    for arm in (expr.body, expr.orelse):
        if not (
            isinstance(arm, ast.Name)
            and isinstance(arm, ExtendedAST)
            and isinstance(arm._type_info, TensorType)
        ):
            return None
        value = arm._type_info.fake_value
        if value is params.get(arm.id) and arm.id not in assigned:
            name = arm.id
        elif _host_result_metadata_is_unmodeled(host, result=arm):
            return None
        arms.append(value)
    left, right = arms
    if (
        name is None
        or left.dtype != right.dtype
        or left.device != right.device
        or left.ndim != right.ndim
        or not all(
            statically_known_true(a == b)
            for a, b in zip(left.shape, right.shape, strict=True)
        )
    ):
        return None
    return _ConditionalAlias(name, left, right, expr.test)


def _offset_helper_code(
    host: HostFunction, call: ast.Call, helpers: set[str]
) -> list[dis.Instruction]:
    """Inspect the actual code of a guardable global, even for decorators."""
    func = call.func
    if not (
        isinstance(func, ast.Name)
        and not host.binding_counts[func.id]
        and isinstance(func, ExtendedAST)
        and isinstance(func._type_info, CallableType)
        and func._type_info.origin.is_global()
        and type(fn := func._type_info.value) is types.FunctionType
        and host.fn.__globals__.get(func.id) is fn
        and not call.keywords
        and fn.__code__.co_argcount == len(call.args)
        and all(
            isinstance(arg, ExtendedAST) and isinstance(arg._type_info, TensorType)
            for arg in call.args
        )
    ):
        raise RuntimeError(_UNMODELED_RESULT_STRIDE)
    helpers.add(func.id)
    return [
        op
        for op in dis.get_instructions(fn.__code__)
        if op.opname not in ("RESUME", "NOP", "PRECALL")
    ]


def _offset_test_at_zero(
    choice: _ConditionalAlias, host: HostFunction, helpers: set[str]
) -> bool:
    """Prove the entire condition tests the unmodified input in the result.

    A helper can short-circuit on the type of a symbolic offset without
    ever making a symbolic comparison.
    """
    match choice.test:
        case ast.Compare(
            left=ast.Call(
                func=ast.Attribute(value=ast.Name(id=name), attr="storage_offset"),
                args=[],
                keywords=[],
            ),
            ops=[(ast.Eq() | ast.NotEq()) as op],
            comparators=[ast.Constant(value=zero)],
        ) if name == choice.name and type(zero) is int and zero == 0:
            return isinstance(op, ast.Eq)
        case ast.Call(args=[ast.Name(id=name)]) as call if name == choice.name:
            match _offset_helper_code(host, call, helpers):
                case [
                    dis.Instruction(opname="LOAD_FAST" | "LOAD_FAST_BORROW", arg=0),
                    dis.Instruction(
                        opname="LOAD_METHOD" | "LOAD_ATTR", argval="storage_offset"
                    ),
                    dis.Instruction(opname="CALL" | "CALL_METHOD", arg=0),
                    dis.Instruction(
                        opname="LOAD_CONST" | "LOAD_SMALL_INT", argval=zero
                    ),
                    dis.Instruction(opname="COMPARE_OP", argval=("==" | "!=") as cmp),
                    dis.Instruction(opname="RETURN_VALUE"),
                ] if type(zero) is int and zero == 0:
                    return cmp == "=="
    raise RuntimeError(_UNMODELED_RESULT_STRIDE)


def _read_only_metadata_op(op: dis.Instruction, nargs: int) -> bool:
    # An unrelated assertion can combine multiple metadata comparisons.
    # It need only leave the input intact, so short-circuiting is fine.
    if op.opname in ("LOAD_FAST", "LOAD_FAST_BORROW"):
        return op.arg is not None and op.arg < nargs
    if op.opname in ("LOAD_METHOD", "LOAD_ATTR"):
        return op.argval in _TENSOR_METADATA_ATTRIBUTES | {
            "storage_offset",
            "_is_view",
            "numel",
        }
    return op.opname.startswith(("POP_JUMP", "JUMP_IF")) or op.opname in {
        "CALL",
        "CALL_METHOD",
        "LOAD_CONST",
        "LOAD_SMALL_INT",
        "COMPARE_OP",
        "RETURN_VALUE",
        "COPY",
        "TO_BOOL",
        "NOT_TAKEN",
        "POP_TOP",
    }


def _check_input_offsets(
    host: HostFunction, tests: set[ast.expr], helpers: set[str]
) -> None:
    # The guard runs before the wrapper. Resetting the offset to zero can
    # be invisible on the isolated bind's zero offset, even through a helper.
    moves = {"as_strided_", "set_"}
    device_nodes = {n for root in host.device_ir.root_nodes for n in ast.walk(root)}
    for stmt in host.body:
        for node in ast.walk(stmt):
            if not (
                isinstance(node, ast.Call)
                and isinstance(node, ExtendedAST)
                and isinstance(node.func, ExtendedAST)
                and node not in device_nodes
                and node not in tests
            ):
                continue
            # The compiler wraps computed host reads in this pure check
            # after typing. Its argument is still visited by ast.walk.
            if (
                isinstance(node.func, ast.Name)
                and node.func.id == host.compiler_state.rank_check
            ):
                continue
            callee = node.func._type_info
            # An arm skipped by the zero-offset bind can run at launch
            # and change the offset directly or through an opaque helper.
            if (
                callee is None
                or isinstance(node.func, ast.Attribute)
                and node.func.attr in moves
                or isinstance(callee, TensorAttributeType)
                and callee.attr() in moves
                or isinstance(callee, CallableType)
                and isinstance(
                    callee.value,
                    (
                        types.BuiltinFunctionType,
                        types.MethodDescriptorType,
                        torch._ops.OpOverload,
                        torch._ops.OpOverloadPacket,
                    ),
                )
                and callee.value.__name__.partition(".")[0] in moves
            ):
                raise RuntimeError(_UNMODELED_RESULT_STRIDE)
            if node._observes_host_tensors and not all(
                _read_only_metadata_op(op, len(node.args))
                for op in _offset_helper_code(host, node, helpers)
            ):
                raise RuntimeError(_UNMODELED_RESULT_STRIDE)


def _paired_leaves(
    args: Sequence[object], fake_args: Sequence[object]
) -> Iterator[tuple[object, object]]:
    """Match each original input leaf to its value in the bound ShapeEnv."""
    for orig_arg, fake_arg in zip(args, fake_args, strict=True):
        orig_leaves, orig_spec = pytree.tree_flatten(orig_arg)
        fake_leaves, fake_spec = pytree.tree_flatten(fake_arg)
        if orig_spec == fake_spec:
            yield from zip(orig_leaves, fake_leaves, strict=True)


def _guard_specialized_symints(
    args: Sequence[object], fake_args: Sequence[object], env: CompileEnvironment
) -> bool:
    """Guard foreign SymInts that Helion specialized into constants."""
    to_guard: list[object] = []
    for orig, fake in _paired_leaves(args, fake_args):
        if isinstance(orig, torch.Tensor) and isinstance(fake, torch.Tensor):
            orig_vals = orig.shape + orig.stride()
            fake_vals = fake.shape + fake.stride()
            if env.specialized_strides and (source := env.input_sources.get(fake)):
                to_guard.extend(
                    orig.stride()[s.idx]
                    for s in env.specialized_strides
                    if s.base == source and s.idx is not None
                )
        else:
            orig_vals, fake_vals = (orig,), (fake,)
        to_guard.extend(
            orig_s
            for orig_s, fake_s in zip(orig_vals, fake_vals, strict=True)
            if isinstance(fake_s, torch.SymInt)
            and fake_s.node.expr.free_symbols <= env.specialized_vars
        )
    guarded = False
    for s in to_guard:
        if isinstance(s, torch.SymInt) and foreign_literal(s) is None:
            # Recorded, so that the next bind takes a compound size
            # (another kernel's m // 2 rows) as the literal too.
            pin_foreign_size(s)
            guarded = True
    return guarded


def _input_symbols(args: Sequence[object], bound: BoundKernel) -> dict[Any, Any]:
    # Remap helion-internal SymInts back to the caller's values.
    # Kernel binding creates FakeTensors in Helion's own ShapeEnv, so output
    # SymInts aren't tracked by external tracers (make_fx, Dynamo). Build a
    # mapping from helion's input symbols to the caller's original values
    # (which may be tracer SymInts or concrete ints), then substitute.
    helion_shape_env = bound.env.shape_env
    sym_remap: dict[Any, Any] = {}
    for orig_val, fake_val in _paired_leaves(args, bound.fake_args):
        if isinstance(orig_val, torch.Tensor) and isinstance(fake_val, torch.Tensor):
            for orig_s, fake_s in zip(orig_val.shape, fake_val.shape, strict=True):
                if (
                    isinstance(fake_s, torch.SymInt)
                    and fake_s.node.shape_env is helion_shape_env
                ):
                    sym_remap[fake_s.node.expr] = orig_s
            for dim, (orig_s, fake_s) in enumerate(
                zip(orig_val.stride(), fake_val.stride(), strict=True)
            ):
                # Explicit stride reads get independent symbols even when
                # the fake layout expresses that stride as a product of sizes.
                stride = bound.env.input_stride_symbol(fake_val, dim)
                if stride is not None:
                    sym_remap[stride.node.expr] = orig_s
                if (
                    isinstance(fake_s, torch.SymInt)
                    and fake_s.node.shape_env is helion_shape_env
                ):
                    sym_remap[fake_s.node.expr] = orig_s
        elif isinstance(fake_val, _SYM_SCALAR_TYPES):
            if fake_val.node.shape_env is helion_shape_env:
                sym_remap[fake_val.node.expr] = orig_val
    return sym_remap


def _handles(expr: sympy.Basic) -> bool:
    """Whether ``sympy_interp`` has a ``_ScalarReferenceAnalysis`` handler for
    every function of ``expr`` (``ModularIndexing`` has none)."""
    for node in sympy.preorder_traversal(expr):
        # Leaves, and the functions sympy_interp converts with a dtype.
        if not node.args or isinstance(node, _CONVERSIONS):
            continue
        name = getattr(node.func, "_torch_handler_name", None) or sympy_handlers().get(
            node.func
        )
        if name is None or not hasattr(_ScalarReferenceAnalysis, name):
            return False
    return True


def _symbolic_result_values(
    leaves: list[object], shape_env: ShapeEnv
) -> Iterator[tuple[torch.SymInt | torch.SymFloat, bool]]:
    """The sizes, strides and numbers of the result ``leaves`` that are
    symbolic in ``shape_env``, each with whether it is a tensor's size."""
    for leaf in leaves:
        values: list[tuple[object, bool]] = (
            [
                *((size, True) for size in leaf.shape),
                *((stride, False) for stride in leaf.stride()),
            ]
            if isinstance(leaf, torch.Tensor)
            else [(leaf, False)]
        )
        for val, is_size in values:
            if isinstance(val, _SYM_SCALAR_TYPES) and val.node.shape_env is shape_env:
                yield val, is_size


# The caller's expressions of the tensor sizes and the integers that a capture
# rebuilt for a kernel's result, by the caller's ShapeEnv. Before results were
# rebuilt such a value was the first call's: a literal for the kernel that
# takes the result, a view of it, or a slice by the number.
_REBUILT_SIZES: weakref.WeakKeyDictionary[ShapeEnv, set[sympy.Basic]] = (
    weakref.WeakKeyDictionary()
)
_INT64_MAX = 2**63 - 1


def _holds_rebuilt_size(value: torch.SymInt) -> bool:
    """Whether ``value``, a size or a stride of the caller, holds a value
    that a capture rebuilt for a kernel's result (``_REBUILT_SIZES``): by
    the expressions as they are now, since an equality guard taken after
    the capture can have replaced a symbol of theirs. Where one did, a
    function of the expression tells as well: with ``m`` replaced by
    ``w + 4``, ``m // 2`` is ``w // 2 + 2``, and a view of those rows has
    ``w // 2 + 1``."""
    shape_env = cast("ShapeEnv", value.node.shape_env)
    expr = value.node.expr
    for recorded in _REBUILT_SIZES.get(shape_env, ()):
        current = shape_env.replace(recorded)
        # A guard can have made it a constant, which says nothing.
        if current.free_symbols and (
            expr.has(current)
            or (
                current != recorded
                and any(
                    node.args
                    and not isinstance(node, (sympy.Add, sympy.Mul))
                    and expr.has(node)
                    for node in sympy.preorder_traversal(current)
                )
            )
        ):
            return True
    return False


def _pin_rebuilt_sizes(args: Sequence[object]) -> bool:
    """Fix each size of the tensor arguments that holds another kernel's
    rebuilt size (``_holds_rebuilt_size``); whether there was one to fix."""
    pinned = False
    for arg in pytree.tree_leaves(args):
        if isinstance(arg, torch.Tensor):
            for size in arg.shape:
                if (
                    isinstance(size, torch.SymInt)
                    and _holds_rebuilt_size(size)
                    and foreign_literal(size) is None
                    and not free_unbacked_symbols(size.node.expr)
                ):
                    pin_foreign_size(size)
                    pinned = True
    return pinned


@contextlib.contextmanager
def _quiet_sympy_interp() -> Iterator[None]:
    """Without the warning that ``sympy_interp`` logs for a handler that
    raises, in this thread: an evaluation at the lowering's placeholders
    expects that."""
    logger = logging.getLogger(sympy_interp.__module__)
    thread = threading.get_ident()

    def other_threads(record: logging.LogRecord) -> bool:
        return record.thread != thread

    logger.addFilter(other_threads)
    try:
        yield
    finally:
        logger.removeFilter(other_threads)


class _PlaceholderAnalysis(_ScalarReferenceAnalysis):
    """``_ScalarReferenceAnalysis`` for numbers that can be far from any real
    size: an integer power raises for a negative exponent and is infinite
    past int64 (``1 << (1 << (n - 30))`` at 64), where Python's would be 0.5
    or an integer of gigabytes."""

    @staticmethod
    def pow_by_natural(a: int, b: int) -> int:
        # int_oo past int64, which is no int to the check either.
        return cast("int", safe_pow(cast("sympy.Integer", a), cast("sympy.Integer", b)))


def _decided_against_placeholders(
    args: Sequence[object],
    bound: BoundKernel,
    leaves: list[object],
    passthrough_sizes: set[sympy.Symbol],
) -> list[torch.SymInt]:
    """Sizes that this bind used in a way the lowering's bind cannot repeat.

    Check both another kernel's rebuilt results and the sizes of inputs a
    container call returns directly alongside a rebuilt scalar. Both used
    to be literals in the lowering.

    A bind takes each comparison of sizes at the hints: host code's (a
    builtin ``min`` or ``max`` of a size, a comparison in a helper) and
    torch's own (that the ``n - 100`` rows of a new tensor are not
    negative). The lowering binds again where every size that capture left
    a symbol is a placeholder: 64, and 1 for an explicit stride read. Where
    a comparison comes out otherwise there, the lowering refuses the trace
    or fails, and it fails where a result is undefined there
    (``torch._sym_asin(n / 10)``, ``128 // (n - 64)``, a tensor of a
    negative size, an integer that is none there: ``1 << (n - 65)``, or
    past int64: ``2**n``). For a size that a capture rebuilt (another
    kernel's ``m // 2`` rows) that would be new, since it was a literal in
    both traces: fixing it keeps the call compiling under Inductor, at the
    price of one graph per value of the size, with every graph backend,
    while the trace differs from the placeholder's. A comparison of host
    code becomes a guard of the caller as well: the sizes that decide alike
    share the graph, and one that decides otherwise is captured again.
    Where it cannot be rebuilt over the caller's values, every size it
    reads is fixed. No guard can say one on a data-dependent size, which
    keeps its outcome.
    Two things are not looked at:
    arithmetic that only feeds device code (a loop bound, under no
    comparison), and a part that SymPy folds out of a result
    (``(n * (128 // (n - 64))) % n``).

    Such a size is known by its expression (``_REBUILT_SIZES``), which
    sets two limits. A size that holds a rebuilt one counts
    (``half(x)[1:]``, ``m // 2 - 1``), and so do a stride that holds one
    (of a contiguous result) and a size of another origin with an equal
    expression (``x[: m // 2]`` after ``half(x)``). A view whose size SymPy
    folds into another expression does not (``m + 1`` rows of a result of
    ``m + 2``): like any other size, it gets the lowering's refusal.
    """
    shape_env = bound.env.shape_env
    # By the symbols before this ShapeEnv's replacements, which the recorded
    # comparisons name: an equality that held turned its size into the other
    # side.
    placeholders: dict[sympy.Symbol, int | float] = {}
    # The caller's value of each of those symbols.
    callers: dict[sympy.Symbol, object] = {}
    rebuilt: dict[sympy.Basic, torch.SymInt] = {}
    for orig, fake in _paired_leaves(args, bound.fake_args):
        if isinstance(orig, torch.Tensor) and isinstance(fake, torch.Tensor):
            for dim, (orig_size, size) in enumerate(
                zip(orig.shape, fake.shape, strict=True)
            ):
                if isinstance(size, torch.SymInt) and size.node.shape_env is shape_env:
                    symbol = cast("sympy.Symbol", size.node._expr)
                    if symbol.is_Symbol:
                        placeholders[symbol] = 64
                        callers[symbol] = orig_size
                        if isinstance(orig_size, torch.SymInt) and (
                            symbol in passthrough_sizes
                            or _holds_rebuilt_size(orig_size)
                        ):
                            rebuilt[symbol] = orig_size
                stride = bound.env.input_stride_symbol(fake, dim)
                if stride is not None:
                    symbol = cast("sympy.Symbol", stride.node._expr)
                    placeholders[symbol] = 1
                    # The stride of a contiguous result over a rebuilt size.
                    orig_stride = orig.stride(dim)
                    callers[symbol] = orig_stride
                    if isinstance(orig_stride, torch.SymInt) and _holds_rebuilt_size(
                        orig_stride
                    ):
                        rebuilt[symbol] = orig_stride
        elif isinstance(fake, _SYM_SCALAR_TYPES) and isinstance(orig, (int, float)):
            # A number argument is the same constant in both traces.
            symbol = cast("sympy.Symbol", fake.node._expr)
            placeholders[symbol] = callers[symbol] = orig

    def evaluate(expr: sympy.Basic) -> sympy.Basic:
        # By Python's rules, as the lowering computes its hints, where each
        # function has a handler: math.cosh overflows where SymPy's returns
        # a number.
        if _handles(expr):
            return sympy.sympify(
                sympy_interp(
                    _PlaceholderAnalysis, placeholders, cast("sympy.Expr", expr)
                )
            )
        return expr.xreplace({s: sympy.sympify(v) for s, v in placeholders.items()})

    def guarded_in_caller(comparison: sympy.Basic) -> bool:
        # Whether ``comparison``, which held in this bind, is a guard of the
        # caller now: it has to be rebuilt over the caller's values as it
        # was taken.
        return (
            _handles(comparison)
            and not _float_remainder(comparison)
            and guard_bool(
                sympy_interp(
                    _ScalarReferenceAnalysis, callers, cast("sympy.Expr", comparison)
                )
            )
        )

    def data_dependent(symbols: AbstractSet[sympy.Basic]) -> bool:
        return any(
            isinstance(value, _SYM_SCALAR_TYPES)
            and free_unbacked_symbols(value.node.expr)
            for value in (callers[cast("sympy.Symbol", s)] for s in symbols)
        )

    def at_placeholders(expr: sympy.Basic) -> sympy.Basic | None:
        # None where expr or a part of it is undefined there: 128 // (n - 64),
        # the square root of n - 100, or an integer that is none or past
        # int64 (1 << (n - 65) is 2 ** (n - 65) here; 2 ** n).
        value = None
        for node in sympy.postorder_traversal(expr):
            if node.args or node is expr:
                try:
                    with _quiet_sympy_interp():
                        value = evaluate(node)
                except (ArithmeticError, ValueError, TypeError):
                    return None
                if value.has(sympy.nan, sympy.zoo) or (
                    isinstance(node, sympy.Expr)
                    and node.is_integer  # pyrefly: ignore[missing-attribute]
                    # torch's remainders claim an integer for floats too.
                    and not isinstance(node, _REMAINDERS)
                    and not (
                        isinstance(value, sympy.Integer)
                        and -_INT64_MAX <= int(value) <= _INT64_MAX
                    )
                ):
                    return None
        return value

    sizes: list[torch.SymInt] = []
    for guard in shape_env.guards:
        symbols = guard.expr.free_symbols
        read = [rebuilt[symbol] for symbol in symbols if symbol in rebuilt]
        if not read or not symbols <= placeholders.keys():
            continue
        # Undefined at the placeholders: no branch for the lowering to take.
        decided = at_placeholders(guard.expr)
        if (
            not _recorded_by_compiler(guard)
            and not data_dependent(symbols)
            and not guarded_in_caller(guard.expr)
        ):
            # A decision of host code is a guard of the caller, also where
            # the size is fixed, since it can read another size as well
            # (rows < cols). One that no guard can say fixes every size it
            # reads.
            sizes.extend(
                value
                for value in (callers[cast("sympy.Symbol", s)] for s in symbols)
                if isinstance(value, torch.SymInt)
            )
        elif decided is None or decided == sympy.false:
            sizes.extend(read)
    for val, is_size in _symbolic_result_values(leaves, shape_env):
        symbols = val.node.expr.free_symbols
        read = [rebuilt[symbol] for symbol in symbols if symbol in rebuilt]
        if read and symbols <= placeholders.keys():
            value = at_placeholders(val.node.expr)
            # A tensor of a negative size cannot be created.
            if value is None or (is_size and value.is_negative):
                sizes.extend(read)
    return sizes


# torch's two remainders claim an integer value whatever their operands are,
# so SymPy can drop a TruncToInt around one without a trace (PyTorch 2.15 and
# later). A float remainder of a size is a Mod on PyTorch 2.15 and a PythonMod
# on later versions.
_REMAINDERS = (Mod, PythonMod)
_TRUNC_OF_FLOAT_REMAINDER_DROPPED = any(
    not isinstance(
        TruncToInt(remainder(sympy.Symbol("x"), sympy.Float(2.0))), TruncToInt
    )
    for remainder in _REMAINDERS
)
# round leaves an int as it is, so a remainder under its conversion is a
# float: no TruncToInt was dropped around it.
_ROUNDINGS = (RoundDecimal, RoundToInt)


def _float_remainder(expr: sympy.Basic, whole: bool = False) -> bool:
    """Whether ``expr`` holds a remainder of floats that may have lost a
    ``TruncToInt``: what is left agrees with the kernel's value only where
    the remainder is whole. Two operands lost none, or nothing by it: that
    of a rounding, and the floor of a remainder by a positive divisor,
    which is its trunc (``whole``). ``math.ceil`` converts an int as well,
    so a ``CeilToInt`` tells nothing."""
    if not _TRUNC_OF_FLOAT_REMAINDER_DROPPED:
        return False
    if (
        not whole
        and isinstance(expr, _REMAINDERS)
        and not all(
            operand.is_integer  # pyrefly: ignore[missing-attribute]
            for operand in expr.args
        )
    ):
        return True
    return any(
        _float_remainder(
            arg,
            isinstance(expr, _ROUNDINGS)
            or (
                isinstance(expr, FloorToInt)
                and isinstance(arg, _REMAINDERS)
                and bool(
                    arg.args[1].is_positive  # pyrefly: ignore[missing-attribute]
                )
            ),
        )
        for arg in expr.args
    )


def _unfaithful_symbols(
    value: torch.SymInt | torch.SymFloat, sym_remap: dict[Any, Any]
) -> set[Any]:
    """The symbols to specialize so that the caller has the value of a
    compound result: none where ``sympy_interp`` rebuilds it over the
    caller's values. That needs a caller value for each symbol and a handler
    for each function. Nor may SymPy have changed the value
    (``_float_remainder``). At the hints the expression has to give the
    result's value and type as well."""
    expr = cast("sympy.Expr", value.node.expr)
    symbols = cast("set[sympy.Symbol]", expr.free_symbols)
    if not symbols <= sym_remap.keys() or not _handles(expr) or _float_remainder(expr):
        return symbols
    hints = {
        symbol: original.node.hint
        if isinstance(original, _SYM_SCALAR_TYPES)
        else original
        for symbol, original in ((s, sym_remap[s]) for s in symbols)
    }
    if None not in hints.values():
        rebuilt = sympy_interp(_ScalarReferenceAnalysis, hints, expr)
        # An int argument has no hint in Helion's ShapeEnv; the result has a type.
        hint = value.node.hint
        if type(rebuilt) is not value.node.pytype or (
            hint is not None and rebuilt != hint
        ):
            return symbols
    return set()


def _symbolic_input_sizes(
    args: Sequence[object], bound: BoundKernel
) -> list[torch.SymInt]:
    """The caller's symbolic sizes that the bind traced as symbols."""
    sizes: list[torch.SymInt] = []
    for orig_val, fake_val in _paired_leaves(args, bound.fake_args):
        if isinstance(orig_val, torch.Tensor) and isinstance(fake_val, torch.Tensor):
            for orig_s, fake_s in zip(orig_val.shape, fake_val.shape, strict=True):
                if isinstance(fake_s, torch.SymInt) and isinstance(
                    orig_s, torch.SymInt
                ):
                    sizes.append(orig_s)
    return sizes


def _guard_unfaithful_results(
    args: Sequence[object],
    bound: BoundKernel,
    leaves: list[object],
    has_container: bool,
) -> bool:
    """Fix the caller's sizes where capture does not rebuild a compound
    result over them, before the final binding and fingerprinting. Bind
    again with them, literals now (``foreign_literal``), so that capture and
    lowering agree.

    - A result that capture cannot rebuild faithfully
      (``_unfaithful_symbols``) fixes the sizes it reads.
    - A call with a container argument that produces a new tensor fixes the
      sizes that its compound results read, as before. A scalar derived
      from a returned input can instead use that input's dynamic sizes.
      A compound result over data-dependent input sizes is refused in
      either case. Where a layout is unproven (an unbacked symbol that
      no input names, such as a stride read from a new allocation) it
      fixes every size.
    - A size of another kernel's rebuilt result is fixed where this bind
      compared it otherwise than the lowering's placeholder would, or a
      result is undefined there (``_decided_against_placeholders``).
    """
    sym_remap = _input_symbols(args, bound)
    unfaithful: set[Any] = set()
    compound: set[Any] = set()
    for val, _ in _symbolic_result_values(leaves, bound.env.shape_env):
        if val.node.expr not in sym_remap:
            compound |= val.node.expr.free_symbols
            unfaithful |= _unfaithful_symbols(val, sym_remap)
    passthrough_sizes: set[sympy.Symbol] = set()
    if has_container:
        # A pass-through result uses the original graph operand. There is
        # no new layout for Inductor to reconstruct, so a count returned
        # with it can follow its sizes across calls. Still check host
        # decisions and arithmetic at the lowering's placeholder sizes,
        # even on the constant arm of a choice like min(n, 128) + 1.
        tensors = [t for t in leaves if isinstance(t, torch.Tensor)]
        if tensors and len(tensors) < len(leaves):
            inputs = {id(t) for t in pytree.tree_leaves(bound.fake_args)}
            if all(id(t) in inputs for t in tensors):
                passthrough_sizes = {
                    size.node._expr
                    for t in tensors
                    for size in t.shape
                    if isinstance(size, torch.SymInt)
                    and isinstance(size.node._expr, sympy.Symbol)
                }
        unfaithful.update(compound - passthrough_sizes)
    if has_container and any(
        isinstance(original, torch.SymInt) and free_unbacked_symbols(original.node.expr)
        for dim, original in sym_remap.items()
        if dim in compound
    ):
        # No guard fixes a data-dependent size: refused, as before
        # (GuardOnDataDependentSymNode then).
        raise exc.DataDependentOutputShapeNotSupported(
            op_desc="A compound result of a container call"
        )
    to_guard = [
        original
        for dim, original in sym_remap.items()
        if dim in unfaithful and isinstance(original, torch.SymInt)
    ]
    if has_container and any(
        free_unbacked_symbols(s) for s in unfaithful.difference(sym_remap)
    ):
        to_guard.extend(_symbolic_input_sizes(args, bound))
    to_guard.extend(
        _decided_against_placeholders(args, bound, leaves, passthrough_sizes)
    )
    guarded = False
    for original in to_guard:
        # Not a value that is fixed already, nor a data-dependent one,
        # which no guard can fix.
        if foreign_literal(original) is None and not free_unbacked_symbols(
            original.node.expr
        ):
            pin_foreign_size(original)
            guarded = True
    return guarded


def _pin_degenerate_sizes(args: Sequence[object]) -> None:
    """Fix the compound sizes of the arguments that are 0 or 1 at this call,
    before the first bind: a bind takes them as literals, as the caller's
    ShapeEnv takes its own sizes of 0 or 1
    (``CompileEnvironment._maybe_recreate_symint``). Fixing one inside the
    bind could turn a size that the same bind already read as a symbol into
    a constant (``x`` beside ``x[1:]`` at length 2)."""
    for arg in pytree.tree_leaves(args):
        if isinstance(arg, torch.Tensor):
            for size in arg.shape:
                if (
                    isinstance(size, torch.SymInt)
                    and not size.node.expr.is_Symbol
                    and size.node.hint in (0, 1)
                    and cast("ShapeEnv", size.node.shape_env).specialize_zero_one
                    and not free_unbacked_symbols(size.node.expr)
                    and foreign_literal(size) is None
                ):
                    pin_foreign_size(size)


def infer_output_spec(
    kernel: Kernel,
    args: tuple[Any, ...],
    *,
    supplied: set[str] | None = None,
    root_tracer: bool = True,
    bound_layouts: dict[int, _BoundLayout] | None = None,
) -> dict[str, Any]:
    """Infer the HOP output_spec by binding the kernel and analyzing its outputs.

    Remaps helion-internal SymInts back to the caller's values so that symbolic
    shape relationships are preserved for external tracers (make_fx, Dynamo).

    A kernel that cannot be traced for a symbolic size of another kernel's
    rebuilt result (an ``if`` on it in the kernel's body, ``float()`` of it,
    a result that is a comparison of it) is traced for its value under a
    guard instead: the literal it got before results were rebuilt, one graph
    per value now. That covers the binds and the check of what the kernel
    returned (``_tracing_symbolic_sizes``), not the rest of the analysis.
    """
    while True:
        try:
            return _infer_output_spec(
                kernel,
                args,
                supplied=supplied,
                root_tracer=root_tracer,
                bound_layouts=bound_layouts,
            )
        except _SymbolicSizeFailure as failure:
            error = failure.__cause__
        assert error is not None
        if not _pin_rebuilt_sizes(args):
            # No size to fix, or none left: the kernel's own error.
            raise error
        log.info(
            "%s is traced for the values of another kernel's rebuilt sizes: "
            "with them symbolic it raised %s: %s",
            kernel.name,
            type(error).__name__,
            error,
        )


class _SymbolicSizeFailure(Exception):
    """A step that a symbolic size can fail in raised ``__cause__``
    (``_tracing_symbolic_sizes``)."""


@contextlib.contextmanager
def _tracing_symbolic_sizes() -> Iterator[None]:
    """Around the steps of ``_infer_output_spec`` that a symbolic size can
    fail in, the binds and the check of what the kernel returned:
    ``infer_output_spec`` runs it again with a literal for each rebuilt
    size. Dynamo's own exceptions pass."""
    try:
        yield
    except TorchDynamoException:
        raise
    except Exception as error:
        raise _SymbolicSizeFailure from error


def _infer_output_spec(
    kernel: Kernel,
    args: tuple[Any, ...],
    *,
    supplied: set[str] | None,
    root_tracer: bool,
    bound_layouts: dict[int, _BoundLayout] | None,
) -> dict[str, Any]:
    names = list(kernel.signature.parameters.keys())
    param_tensors = {
        n: v for n, v in zip(names, args, strict=True) if isinstance(v, torch.Tensor)
    }

    _pin_degenerate_sizes(args)
    # Only supplied arguments are packed in the graph. A default list
    # never became an immutable FX value at this call.
    has_container, newly_unpacked = _container_arguments(
        args
        if supplied is None
        else [v for n, v in zip(names, args, strict=True) if n in supplied]
    )
    with _tracing_symbolic_sizes():
        # Dynamo capture must not publish fake-tensor-derived bounds into eager
        # caches.
        bound = kernel._bind_isolated(args)
        # Propagate Helion specializations to Dynamo's ShapeEnv so Dynamo guards
        # those dims and capture/lowering agree on their concrete values.
        if bound.env.specialized_vars and _guard_specialized_symints(
            args, bound.fake_args, bound.env
        ):
            bound = kernel._bind_isolated(args)
        assert bound.host_function, "kernel binding succeeded but host_function is None"
        flat_leaves, tree_spec, return_value = _get_flat_output(bound.host_function)
        # Also for a kernel without a result: a host decision can need a size
        # fixed.
        while _guard_unfaithful_results(args, bound, flat_leaves, has_container):
            bound = kernel._bind_isolated(args)
            assert bound.host_function is not None
            flat_leaves, tree_spec, return_value = _get_flat_output(bound.host_function)
    if bound_layouts is not None:
        # What this bind made of each input tensor, by the identity of the
        # caller's tensor: the lowering binds the same.
        for orig, fake in _paired_leaves(args, bound.fake_args):
            if isinstance(orig, torch.Tensor) and isinstance(fake, torch.Tensor):
                bound_layouts[id(orig)] = (
                    tuple(_literal_or_none(size) for size in fake.shape),
                    tuple(_literal_or_none(stride) for stride in fake.stride()),
                )
    _refuse_store_calls_on_stack_tensors(bound.host_function.body)
    # Any user global can be rebound or mutated between capture and lowering.
    # The host fingerprint is intentionally conservative rather than a complete
    # serializer for arbitrary Python state, so such bounds lower in isolation.
    requires_isolated_lowering = bool(bound.host_function.global_imports)

    bind_param_tensors = _bind_param_tensors(bound.host_function)
    effects = _bound_memory_destinations(bound, _direct_keyword_sites(bound))
    container_writes = (
        _container_writes(
            bound,
            effects,
            flat_leaves,
            supplied,
            newly_unpacked=newly_unpacked,
            root_tracer=root_tracer,
        )
        if has_container
        else None
    )
    output_aliases = _detect_output_aliases(
        flat_leaves,
        container_writes.arguments if container_writes else bind_param_tensors,
    )
    direct_aliases: dict[int, str] = {}
    sampled_alias = False
    choices: dict[int, _ConditionalAlias] = {}
    if tree_spec is not None:
        assert return_value is not None
        _validate_return(bound.host_function.body, return_value, flat_leaves)
        leaves = pytree.tree_unflatten(flat_leaves, tree_spec)
        expressions = _result_exprs(return_value, leaves, bound.host_function)
        assigned = (
            _final_tensor_aliases(bound.host_function)
            if output_aliases or any(isinstance(e, ast.IfExp) for e in expressions)
            else {}
        )
        for i, (leaf, expr) in enumerate(zip(flat_leaves, expressions, strict=True)):
            if not isinstance(leaf, torch.Tensor):
                continue
            name, direct = output_aliases.get(i, ("", False))
            # A bare, unmodified parameter always denotes the original object.
            if (
                direct
                and isinstance(expr, ast.Name)
                and expr.id == name
                and name not in assigned
            ):
                direct_aliases[i] = name
                continue
            unusual = not _has_default_strides(leaf)
            if not (direct or unusual or isinstance(expr, ast.IfExp)):
                continue
            if not _host_result_metadata_is_unmodeled(bound.host_function, result=expr):
                if direct:
                    direct_aliases[i] = name
                continue
            # A zero-offset bind can choose either the input or the fresh
            # tensor. In both cases leave the choice to the runtime wrapper.
            choice = _conditional_alias(
                bound.host_function, expr, bind_param_tensors, assigned
            )
            sampled_alias |= direct or choice is not None
            if choice is not None:
                if not all(
                    statically_known_true(a == b)
                    for a, b in zip(
                        choice.body.stride(), choice.orelse.stride(), strict=True
                    )
                ):
                    choices[i] = choice
            elif unusual:
                raise RuntimeError(_UNMODELED_RESULT_STRIDE)
    mutated = _mutated_params(bound.host_function.body, bind_param_tensors)
    # The device graph sees normalized stores after inlining helpers and
    # unpacking keywords. A host selection can name more than one destination.
    # Without a proof that a private copy is equivalent, retain the original
    # call and its effects. Device addresses are different: even after AOT
    # replaces a tensor, its address in the table still names the original.
    # Keep the existing functionalization boundary for stack stores.
    missing = effects.actual.difference(mutated, effects.keyword)
    # Several parameters can already share one guarded keyword clone.
    if effects.keyword:
        covered = {effects.arguments[n] for n in effects.keyword}
        missing = {n for n in missing if effects.arguments[n] not in covered}
    unproven_container = (
        has_container
        and container_writes is None
        and (effects.opaque or _host_mutates_caller(bound, effects.arguments))
    )
    # Even if a separate store already named the input, cloning it can
    # compact a padded layout and turn a computed reshape copy into a view,
    # or reset the storage offset that selects a returned alias.
    effectful = (
        not effects.stack_store
        and not bound.host_function.stable_alias_sources
        and container_writes is None
        and (
            bool(missing)
            or effects.computed_view_write
            or unproven_container
            or sampled_alias
        )
    )
    if effects.stack_store:
        # The pointer table is outside functionalization. Keep the
        # ordinary mutation record for host views, even when a computed
        # subscript has synthetic storage and the AST missed its owner.
        mutated.extend(
            name
            for name in bind_param_tensors
            if name in missing and name in effects.views
        )
    if effectful:
        mutated.extend(
            name
            for name in effects.arguments
            if (name in effects.actual or unproven_container) and name not in mutated
        )
    host_semantic_input_normalization = bound._get_host_semantic_input_normalization()
    host_semantic_fingerprint = bound._get_host_semantic_fingerprint(
        flat_leaves,
        input_normalization=host_semantic_input_normalization,
    )

    result_spec: dict[str, Any] = {
        "leaf_specs": [],
        "tree_spec_str": None,
        "mutated_inputs": mutated,
        _HOST_SEMANTIC_FINGERPRINT: host_semantic_fingerprint,
        _HOST_SEMANTIC_INPUT_NORMALIZATION: host_semantic_input_normalization,
        _REQUIRES_ISOLATED_LOWERING: requires_isolated_lowering,
        CONFIGS_AND_SETTINGS: configs_and_settings(kernel, args),
    }
    if effects.stack_store and effects.views:
        # Cloning a padded input contiguously can make a reshape a
        # view of the clone even when it copies in the original kernel.
        result_spec[_PRESERVE_VIEW_LAYOUT] = True
    if effectful:
        result_spec[_EFFECTFUL] = True
    if bound.host_function.device_ir.has_assertions:
        result_spec[CHECKS_ON_THE_DEVICE] = True

    if not effectful:
        if container_writes is None:
            for alias_name, _ in output_aliases.values():
                if alias_name not in mutated:
                    mutated.append(alias_name)
        _record_direct_keyword_writes(
            bound.host_function, effects, mutated, result_spec, supplied
        )
        _record_container_writes(container_writes, mutated, result_spec)
    if (
        effects.stack_store
        and not mutated
        and not any(isinstance(leaf, torch.Tensor) for leaf in flat_leaves)
    ):
        result_spec[_STACK_TENSOR_STORES_ALONE] = True
    if tree_spec is None:
        if _capture_device_host_alias_writes(
            bound, effects, args, mutated, spec=result_spec
        ):
            result_spec[_DEVICE_HOST_ALIAS_MUTATION] = True
        return result_spec

    assert return_value is not None
    if choices:
        if not effectful:
            raise RuntimeError(_UNMODELED_RESULT_STRIDE)
        offsets = {}
        helpers: set[str] = set()
        _check_input_offsets(
            bound.host_function, {c.test for c in choices.values()}, helpers
        )
        for i, choice in choices.items():
            at_zero = _offset_test_at_zero(choice, bound.host_function, helpers)
            zero = guard_bool(param_tensors[choice.name].storage_offset() == 0)
            offsets[i] = (choice.name, zero)
            flat_leaves[i] = choice.body if zero == at_zero else choice.orelse
        result_spec[_RESULT_OFFSET_GUARDS] = offsets
        if helpers:
            result_spec[_RESULT_OFFSET_HELPERS] = tuple(sorted(helpers))
    leaf_specs: list[dict[str, Any]] = []
    result_names: list[str | None] = [None] * len(flat_leaves)
    tensors = [id(v) for v in flat_leaves if isinstance(v, torch.Tensor)]
    if len(tensors) != len(set(tensors)) and all(
        isinstance(n, (ast.Name, ast.Load, ast.Constant, ast.Tuple, ast.List, ast.Dict))
        for n in ast.walk(return_value)
    ):
        result_names = _returned_tensor_names(
            return_value, pytree.tree_unflatten(flat_leaves, tree_spec)
        )
        aliases = _final_tensor_aliases(bound.host_function)
    else:
        aliases = {}
    first_result: dict[tuple[str | int, int], int] = {}
    repeated_results: dict[int, int] = {}
    for index, (leaf, name) in enumerate(zip(flat_leaves, result_names, strict=True)):
        if isinstance(leaf, torch.Tensor):
            if name is not None:
                first = first_result.setdefault(
                    (aliases.get(name, name), id(leaf)), index
                )
                if first != index:
                    repeated_results[index] = first
            leaf_specs.append(
                {
                    "type": "tensor",
                    "shape": list(leaf.shape),
                    "stride": list(leaf.stride()),
                    "dtype": leaf.dtype,
                    "device": str(leaf.device),
                }
            )
        elif (
            isinstance(leaf, (*_SYM_SCALAR_TYPES, int, float, bool, str))
            or leaf is None
        ):
            leaf_specs.append({"type": "scalar", "scalar_value": leaf})
        else:
            # A comparison of a symbolic size is a SymBool.
            with _tracing_symbolic_sizes():
                raise RuntimeError(
                    f"Returning {type(leaf).__name__} values from a Helion kernel "
                    f"is not supported with torch.compile."
                )

    helion_shape_env = bound.env.shape_env
    sym_remap = _input_symbols(args, bound)
    unrepresented_alias_dimension = False

    def _remap_or_resolve(val: object, kind: str) -> object:
        """``val`` over the caller's values; ``kind`` is "size" or "stride"
        of a result tensor, or "scalar"."""
        nonlocal unrepresented_alias_dimension
        if (
            isinstance(val, _SYM_SCALAR_TYPES)
            and val.node.shape_env is helion_shape_env
        ):
            expr = cast("sympy.Expr", val.node.expr)
            mapped = sym_remap.get(expr)
            if mapped is not None:
                return mapped
            # For compound expressions like `flag * 2` (= 2*u0), reject
            # only if some unbacked symbol is NOT an input arg to the Helion kernel
            # (i.e. was produced by a data-dependent op like `.item()`).
            unbacked = free_unbacked_symbols(expr)
            if unbacked and not unbacked.issubset(sym_remap.keys()):
                assert return_value is not None
                raise exc.DataDependentOutputShapeNotSupported(
                    op_desc=f"`{ast.unparse(return_value)}`"
                )
            if expr.free_symbols and not _unfaithful_symbols(val, sym_remap):
                rebuilt = sympy_interp(_ScalarReferenceAnalysis, sym_remap, expr)
                if (
                    kind != "stride"
                    and isinstance(rebuilt, torch.SymInt)
                    and rebuilt.node.expr.free_symbols
                    and not rebuilt.node.expr.is_Symbol
                ):
                    _REBUILT_SIZES.setdefault(
                        cast("ShapeEnv", rebuilt.node.shape_env), set()
                    ).add(rebuilt.node.expr)
                return rebuilt
            # What is left has no size to fix (_guard_unfaithful_results):
            # it reads numbers of the caller, or data-dependent sizes.
            originals = {}
            for symbol in expr.free_symbols:
                original = sym_remap.get(symbol)
                if isinstance(original, torch.SymInt):
                    # An explicit stride read, whose stride a guard fixed.
                    literal = foreign_literal(original)
                    original = original if literal is None else literal
                originals[symbol] = original
            if originals and all(
                isinstance(o, (int, float)) for o in originals.values()
            ):
                # Numbers of the caller (an int argument): the expression
                # at them, as the result's type.
                value = expr.xreplace(
                    {s: sympy.sympify(o) for s, o in originals.items()}
                )
                if value.is_number:
                    # A remainder of floats alone is the kernel's value too:
                    # for an int result, int() is the trunc that SymPy
                    # dropped. Inside a larger expression (another
                    # remainder's operand as well) nothing tells whether
                    # one was.
                    if _float_remainder(expr) and not (
                        isinstance(expr, _REMAINDERS)
                        and not any(_float_remainder(arg) for arg in expr.args)
                    ):
                        assert return_value is not None
                        raise RuntimeError(
                            "torch.compile cannot recover a result of "
                            f"`{ast.unparse(return_value)}` from the kernel's "
                            "trace: a remainder of floats inside a larger "
                            "expression of number arguments"
                        )
                    return val.node.pytype(value)
            if kind == "scalar" and any(
                isinstance(o, _SYM_SCALAR_TYPES) and free_unbacked_symbols(o.node.expr)
                for o in originals.values()
            ):
                # A data-dependent size of the caller, which no guard fixes:
                # the hint below would be a made-up value. The size of a
                # tensor keeps it, as before: the tensor has the size that
                # the kernel computes, and the graph the made-up one
                # (KNOWN_GAPS.md,
                # torch-compile-makes-up-the-size-of-a-result-over-data-dependent-rows).
                assert return_value is not None
                raise exc.DataDependentOutputShapeNotSupported(
                    op_desc=f"`{ast.unparse(return_value)}`"
                )
            if bound.host_function.stable_alias_sources and expr.free_symbols:
                unrepresented_alias_dimension = True
            return shape_env_size_hint(helion_shape_env, expr)
        return val

    with _tracing_symbolic_sizes():
        for spec in leaf_specs:
            if spec["type"] == "tensor":
                spec["shape"] = [_remap_or_resolve(s, "size") for s in spec["shape"]]
                spec["stride"] = [
                    _remap_or_resolve(s, "stride") for s in spec["stride"]
                ]
            elif spec["type"] == "scalar":
                sv = spec.get("scalar_value")
                if isinstance(sv, _SYM_SCALAR_TYPES):
                    spec["scalar_value"] = _remap_or_resolve(sv, "scalar")

    if (
        len(mutated) > 1
        and not effectful
        and _KEYWORD_WRITES not in result_spec
        and not container_writes
    ):
        storage_to_names: dict[int, list[str]] = {}
        for mut_name in mutated:
            if mut_name in param_tensors:
                sid = id(param_tensors[mut_name].untyped_storage())
                storage_to_names.setdefault(sid, []).append(mut_name)
        for shared_names in storage_to_names.values():
            if len(shared_names) > 1:
                raise RuntimeError(
                    f"torch.compile does not support multiple mutated arguments "
                    f"that share storage ({', '.join(shared_names)}) in a Helion kernel"
                )

    result_spec["leaf_specs"] = leaf_specs
    result_spec["tree_spec_str"] = pytree.treespec_dumps(tree_spec)
    result_spec["direct_aliases"] = direct_aliases
    if repeated_results:
        result_spec["repeated_outputs"] = repeated_results
    if bound.host_function.unresolved_storage_name is not None:
        result_spec[_DEVICE_HOST_ALIAS_MUTATION] = True
    if bound.host_function.stable_alias_sources:
        unsafe = _capture_device_host_alias_writes(
            bound, effects, args, mutated, spec=result_spec
        )
        if _host_result_metadata_is_unmodeled(bound.host_function):
            # Dynamo can consume metadata before functionalization. Check it
            # even if the call would also refuse a functional mutation.
            # The isolated bind rebuilds an input with offset zero. Its choice
            # of a result's dtype or shape is no proof for a caller view.
            raise RuntimeError(
                "A newly resolved tensor alias cannot preserve a host result selected by storage offset or other unmodeled tensor metadata."
            )
        if unrepresented_alias_dimension:
            raise RuntimeError(
                "A newly resolved Helion tensor alias has an output dimension that capture cannot derive from its inputs."
            )
        arg_storage = {
            t.untyped_storage()
            for t in _tensor_inputs(dict(bound.host_function.params.arguments)).values()
        }
        private_results: set[torch.UntypedStorage] = set()
        for index, leaf in enumerate(flat_leaves):
            if (
                not isinstance(leaf, torch.Tensor)
                or index in direct_aliases
                or index in repeated_results
            ):
                continue
            origins = bound.env.tensor_storage_provenance(leaf)
            if (
                not _complete_host_alias_input(leaf)
                or origins is None
                or leaf.untyped_storage() in private_results
                or any(
                    not fresh
                    or storage in arg_storage
                    or storage != leaf.untyped_storage()
                    for storage, fresh in origins
                )
            ):
                raise RuntimeError(
                    "A newly resolved Helion tensor alias has an output layout or input view that capture cannot represent."
                )
            private_results.add(leaf.untyped_storage())
        if unsafe:
            result_spec[_DEVICE_HOST_ALIAS_MUTATION] = True
    return result_spec


def _literal_or_none(value: int | torch.SymInt) -> int | None:
    return None if isinstance(value, torch.SymInt) else int(value)


def _unwrap_arg(a: VariableTracker) -> object:
    """Extract a concrete/fake value from a single Dynamo VariableTracker."""
    if a.is_python_constant():
        return a.as_python_constant()

    def unwrap(leaf: object) -> object:
        if isinstance(leaf, torch.fx.Proxy):
            leaf = leaf.node.meta.get("example_value")
        # The isolated bind and the HOP both take Python scalar arguments.
        # Guard scalar leaves, including those in containers. Passing a
        # size explicitly specializes that expression, even in dynamic mode.
        if isinstance(leaf, (torch.SymInt, torch.SymFloat, torch.SymBool)):
            return guard_scalar(leaf)
        return leaf

    return pytree.tree_map(unwrap, a.as_proxy())


def _replace_direct_aliases(
    result: VariableTracker,
    output_spec: dict[str, object],
    param_vars: dict[str, VariableTracker],
) -> VariableTracker:
    """Replace direct-alias outputs with the original input variables."""
    direct_aliases = cast("dict[int, str]", output_spec.get("direct_aliases", {}))
    replacements = {
        i: param_vars[name] for i, name in direct_aliases.items() if name in param_vars
    }
    repeated = cast("dict[int,int]", output_spec.get("repeated_outputs", {}))
    if not replacements and not repeated:
        return result
    seen: dict[int, VariableTracker] = {}

    # Walk the variable tree, replacing leaves at aliased positions
    counter = [0]

    def walk(vt: VariableTracker) -> VariableTracker:
        if isinstance(vt, (TupleVariable, ListVariable)):
            new_items = [walk(item) for item in vt.items]
            return vt.clone(items=new_items)
        if isinstance(vt, ConstDictVariable):
            return vt.clone(items={key: walk(item) for key, item in vt.items.items()})
        idx = counter[0]
        counter[0] += 1
        resolved = seen[repeated[idx]] if idx in repeated else replacements.get(idx, vt)
        seen[idx] = resolved
        return resolved

    return walk(result)


def _children(spec: pytree.TreeSpec) -> list[pytree.TreeSpec]:
    # Older supported PyTorch versions expose only the attribute.
    return spec.children() if hasattr(spec, "children") else spec.children_specs


# Before PyTorch made NamedTupleVariable a TupleVariable subclass, both
# exposed the same ordered field trackers through .items.
_SEQUENCE_TRACKERS = (ListVariable, TupleVariable, NamedTupleVariable)
_CONTAINER_TRACKERS = (*_SEQUENCE_TRACKERS, ConstDictVariable)


def _container_items(
    var: VariableTracker, spec: pytree.TreeSpec
) -> list[VariableTracker]:
    """Flatten trackers in exactly the order used to reconstruct a call."""
    if spec.is_leaf():
        return [var]
    if isinstance(var, ConstDictVariable):
        items = list(var.items.values())
    elif isinstance(var, _SEQUENCE_TRACKERS):
        items = var.items
    else:
        return [
            variables.ConstantVariable.create(item)
            for item in spec.flatten_up_to(var.as_python_constant())
        ]
    return [
        leaf
        for item, child in zip(items, _children(spec), strict=True)
        for leaf in _container_items(item, child)
    ]


class _ProxyReferenceAnalysis(_ScalarReferenceAnalysis):
    # FX proxies have no rounding methods, so emit the calls directly. The
    # checks drop these once a PyTorch release gives Proxy __round__, __floor__
    # and __ceil__ (pytorch/pytorch#210947, open when this was written).
    if not hasattr(torch.fx.Proxy, "__round__"):

        @staticmethod
        def round_to_int(a: torch.fx.Proxy, dtype: torch.dtype) -> torch.fx.Proxy:
            return a.tracer.create_proxy("call_function", round, (a,), {})

        @staticmethod
        def round_decimal(a: torch.fx.Proxy, b: int) -> torch.fx.Proxy:
            return a.tracer.create_proxy("call_function", round, (a, b), {})

    if not hasattr(torch.fx.Proxy, "__floor__"):

        @staticmethod
        def floor_to_int(x: torch.fx.Proxy, dtype: torch.dtype) -> torch.fx.Proxy:
            return x.tracer.create_proxy("call_function", math.floor, (x,), {})

        @staticmethod
        def ceil_to_int(x: torch.fx.Proxy, dtype: torch.dtype) -> torch.fx.Proxy:
            return x.tracer.create_proxy("call_function", math.ceil, (x,), {})


def _constant_scalars(var: VariableTracker) -> VariableTracker:
    """Replace the symbolic scalars of an argument by their guarded values.

    A kernel compiles each value of a scalar argument as a constant
    (``Kernel._specialization_key`` refuses a SymInt), so guard the value and
    let Dynamo recompile when it changes: ``k(x, x.size(0))``, or a scalar
    that another kernel returned.
    """
    if isinstance(var, variables.SymNodeVariable):
        return variables.ConstantVariable.create(var.evaluate_expr())
    if isinstance(var, NamedTupleVariable):
        # Dynamo's clone() replays cached attributes as constructor
        # arguments, which fails for a user-defined tuple. Keep the
        # original field trackers and guard its scalars in _unwrap_arg.
        return var
    if isinstance(var, (TupleVariable, ListVariable)):
        items = [_constant_scalars(item) for item in var.items]
        if any(new is not old for new, old in zip(items, var.items, strict=True)):
            return var.clone(items=items)
    elif isinstance(var, ConstDictVariable):
        entries = {key: _constant_scalars(item) for key, item in var.items.items()}
        if any(entries[key] is not item for key, item in var.items.items()):
            return var.clone(items=entries)
    return var


def _bind_operand_symbols(
    tracer: SubgraphTracer, operands: dict[str, object]
) -> dict[str, object]:
    """Lift the kernel's operands into ``tracer`` and bind their symbols there.

    The output spec is rebuilt from the symbols bound in the current tracer.
    A nested tracer (a ``torch.cond`` branch, a nested compile region, an
    ``autograd.Function`` forward) lifts an outer operand, and binds its
    symbols, only when a node uses it.  Export binds no input symbols at
    all, so bind the plain sizes and strides of the operands, and those of
    the current tracer's inputs, as lazy reads: a slice of an input exposes
    the input's size only compounded.
    """
    lifted = pytree.tree_map(tracer.maybe_lift_tracked_freevar_to_input, operands)
    proxies = pytree.tree_leaves(lifted)
    if tracer.is_export:
        proxies.extend(tracer.input_name_to_proxy.values())
    for proxy in proxies:
        if isinstance(proxy, torch.fx.Proxy) and isinstance(
            value := proxy.node.meta["example_value"], torch.Tensor
        ):
            tracer.track_produced_symints(value, proxy)
    return lifted


def _inside_cond(tracer: SubgraphTracer | None) -> bool:
    while tracer is not None:
        if tracer.source_target is torch.ops.higher_order.cond:
            return True
        tracer = tracer.parent
    return False


def _lookup_unbound_symbols(
    tracer: SubgraphTracer, value: torch.SymInt | torch.SymFloat
) -> list[sympy.Symbol]:
    # Dynamo moved this method to _symbol_binding in pytorch/pytorch#211635.
    # Both forms read value.node.expr and resolve any lazy proxies on tracer.
    lookup = getattr(tracer, "lookup_unbound_symbols", None)
    if lookup is not None:
        return lookup(value)
    binding = importlib.import_module("torch._dynamo._symbol_binding")
    return binding.lookup_unbound_symbols(tracer, value)


def _inexpressible_symbols(
    tracer: SubgraphTracer, leaf_specs: list[dict[str, Any]]
) -> set[sympy.Symbol]:
    """Symbols of the output spec that the graph cannot keep symbolic.

    Those that ``tracer`` has not bound (in export, a symbol that no operand
    or input exposes as a plain size); those of an expression that the
    proxies cannot give the value of (a size of the caller with a float
    remainder in it that may have lost its trunc, passed through), which
    is refused over a data-dependent size; and before
    PyTorch 2.14, inside a ``torch.cond``, those of a stride with a ``Max``:
    cond's output check there rejects the stride PyTorch gives a contiguous
    ``[b, m // 2, n]`` (``n * Max(1, m // 2)``) for plain PyTorch ops as
    well.
    """
    symbols: set[sympy.Symbol] = set()
    for value in pytree.tree_leaves(leaf_specs):
        if isinstance(value, _SYM_SCALAR_TYPES):
            unbound = _lookup_unbound_symbols(tracer, value)
            symbols.update(unbound)
            expr = value.node.expr
            if not _handles(expr) or _float_remainder(expr):
                if free_unbacked_symbols(expr):
                    raise exc.DataDependentOutputShapeNotSupported(
                        op_desc=f"a result size `{expr}` of data-dependent sizes"
                    )
                symbols.update(cast("set[sympy.Symbol]", expr.free_symbols))
    if not requires_torch_version("2.14") and _inside_cond(tracer):
        for spec in leaf_specs:
            for stride in spec.get("stride", ()):
                if isinstance(stride, torch.SymInt):
                    for term in stride.node.expr.atoms(Max):
                        symbols.update(term.free_symbols)
    return symbols


def _specialize_symbols(shape_env: ShapeEnv, symbols: set[sympy.Symbol]) -> None:
    """Guard each symbol to its value, making the sizes it is in static."""
    for symbol in sorted(symbols, key=str):
        guard_int(shape_env.create_symintnode(symbol, hint=None))


class HelionKernelVariable(VariableTracker):
    """Variable tracker for Helion kernel objects."""

    def __init__(
        self,
        kernel: Kernel,
        kernel_idx: int | None,
        inline: VariableTracker | None = None,
        **kwargs: object,
    ) -> None:  # pyrefly: ignore[bad-argument-type]
        from helion._compiler._dynamo.higher_order_ops import helion_kernel_side_table

        super().__init__(**kwargs)  # pyrefly: ignore[bad-argument-type]
        self._kernel = kernel
        self._kernel_idx = (
            kernel_idx
            if kernel_idx is not None
            else helion_kernel_side_table.add_kernel(kernel)
        )
        # The kernel traced as a plain object, which Dynamo inlines down to
        # the launch; calls that write no input through a view take it.
        self._inline = inline

    # Older PyTorch builds read attributes through var_getattr; newer ones
    # dropped it from VariableTracker.
    def var_getattr(self, tx: InstructionTranslator, name: str) -> VariableTracker:
        if self._inline is not None:
            return self._inline.var_getattr(tx, name)  # pyrefly: ignore[missing-attribute]
        return super().var_getattr(tx, name)  # pyrefly: ignore[missing-attribute]

    def call_function(
        self,
        tx: InstructionTranslatorBase,
        args: Sequence[VariableTracker],
        kwargs: dict[str, VariableTracker],
    ) -> VariableTracker:
        """Handle a call to a Helion kernel during Dynamo tracing."""
        # Lazy import: higher_order_ops requires PyTorch >= 2.11 (checked in wrap_helion_kernel)
        from helion._compiler._dynamo.higher_order_ops import helion_kernel_side_table
        from helion._compiler._dynamo.higher_order_ops import (
            helion_kernel_wrapper_mutation,
        )

        sig_params = self._kernel.signature.parameters
        args = [_constant_scalars(arg) for arg in args]
        kwargs = {name: _constant_scalars(arg) for name, arg in kwargs.items()}

        # Map positional args and kwargs to parameter names, partition into constants vs tensors
        param_vars = dict(zip(sig_params.keys(), args, strict=False))
        param_vars.update(kwargs)
        bind_values = {
            name: _unwrap_arg(param_vars[name]) if name in param_vars else p.default
            for name, p in sig_params.items()
            if name in param_vars or p.default is not p.empty
        }
        if self._inline is not None and not _writes_through_a_view(
            self._kernel, tuple(bind_values.values()), set(param_vars)
        ):
            return self._inline.call_function(tx, list(args), kwargs)
        # Lift tensor defaults as graph operands and put the identity of
        # named tuple defaults in the same cache key as supplied records.
        constant_args: dict[str, object] = {}
        for name, param in sig_params.items():
            if name in param_vars or param.default is param.empty:
                continue
            if not isinstance(param.default, (torch.Tensor, tuple, list, dict)):
                continue
            record = any(
                pytree.is_namedtuple(v)
                for v in pytree.tree_leaves(param.default, is_leaf=pytree.is_namedtuple)
            )
            if not record and not any(
                isinstance(x, torch.Tensor) for x in pytree.tree_leaves(param.default)
            ):
                continue
            if self.source is not None:
                params = AttrSource(AttrSource(self.source, "signature"), "parameters")
                source = AttrSource(GetItemSource(params, name), "default")
                param_vars[name] = VariableBuilder(tx, source)(param.default)
                bind_values[name] = _unwrap_arg(param_vars[name])
            elif record:
                constant_args[name] = param.default
        bind_args = tuple(bind_values.values())
        tensor_args: dict[VariableTracker, VariableTracker] = {}
        container_specs: dict[str, str] = {}

        def pack_leaf(name: str, var: VariableTracker, value: object) -> None:
            if var.is_python_constant():
                constant_args[name] = var.as_python_constant()
            elif isinstance(value, (int, float)):
                # _unwrap_arg guarded this value, but the tracker is still symbolic.
                constant_args[name] = value
            else:
                tensor_args[variables.ConstantVariable.create(name)] = var

        for name, var in param_vars.items():
            value = bind_values[name]
            if isinstance(var, _CONTAINER_TRACKERS) and not var.is_python_constant():
                # Number leaves in the same order the binding uses when
                # it reconstructs the container from graph operands.
                leaves, spec = pytree.tree_flatten(value)
                flat_items = _container_items(var, spec)
                packed = helion_kernel_side_table.pack_record(value)
                container_specs[name] = (
                    packed[1] if packed is not None else pytree.treespec_dumps(spec)
                )
                for i, (item, leaf) in enumerate(zip(flat_items, leaves, strict=True)):
                    pack_leaf(f"{name}.{i}", item, leaf)
            else:
                pack_leaf(name, var, value)
        helion_kernel_side_table.pack_constants(constant_args)
        if container_specs:
            constant_args["__container_specs"] = container_specs

        # Emit HOP node into FX graph and unflatten output
        bound_layouts: dict[int, _BoundLayout] = {}

        def output_spec_of_call() -> dict[str, Any]:
            bound_layouts.clear()
            return infer_output_spec(
                self._kernel,
                bind_args,
                supplied=set(param_vars),
                root_tracer=tx.output.is_root_tracer(),
                bound_layouts=bound_layouts,
            )

        output_spec = output_spec_of_call()
        tracer = tx.output.current_tracer
        tensor_proxies = _bind_operand_symbols(
            tracer, ConstDictVariable(tensor_args).as_proxy()
        )
        if symbols := _inexpressible_symbols(tracer, output_spec["leaf_specs"]):
            # Make those sizes static, and bind again with them so that
            # capture and lowering agree; Dynamo recompiles when they change.
            _specialize_symbols(tx.output.shape_env, symbols)
            output_spec = output_spec_of_call()
        # The host wrapper looks the helper up again on every call. Guard
        # both rebinding the global and replacing the function's code.
        for helper in output_spec.pop(_RESULT_OFFSET_HELPERS, ()):
            if self.source is None:
                raise RuntimeError(_UNMODELED_RESULT_STRIDE)
            module = AttrSource(AttrSource(self.source, "fn"), "__globals__")
            callee = DictGetItemSource(module, helper)
            install_guard(
                callee.make_guard(GuardBuilder.FUNCTION_MATCH),
                callee.make_guard(GuardBuilder.CLOSURE_MATCH),
            )
        for name, zero in output_spec.get(_RESULT_OFFSET_GUARDS, {}).values():
            source = param_vars[name].source
            if source is None:
                raise RuntimeError(
                    "Cannot guard the storage offset selecting a Helion result layout"
                )
            install_guard(
                source.make_guard(partial(_install_zero_offset_guard, zero=zero))
            )
        # The lowering binds each tensor argument as this capture did: a
        # literal where it bound one, a symbol where it traced one. The graph
        # can differ by then. A later kernel's capture can specialize a size
        # that this one traced as a symbol, and a guard on a compound size
        # (s // 2 == 1) fixes it without making it a constant in the graph.
        captured_layout: dict[str, _BoundLayout] = {}
        for key, var in tensor_args.items():
            value = _unwrap_arg(var)
            if isinstance(value, torch.Tensor) and id(value) in bound_layouts:
                captured_layout[key.as_python_constant()] = bound_layouts[id(value)]
        output_spec[_CAPTURED_INPUT_LAYOUT] = captured_layout
        # Nested tracers share their root's fake storages. Keep this table
        # local to capture and out of both the graph and the kernel caches.
        returned: _ReturnedStorages = vars(tx.output.root_tracer).setdefault(
            "_helion_returned_storages", _ReturnedStorages()
        )
        if not output_spec.get(_EFFECTFUL) and returned.needs_original_inputs(
            output_spec, tensor_args, tx
        ):
            output_spec[_EFFECTFUL] = True
        # Keep the destination checks (in particular, non-overlapping
        # coordinates) even when the ordered call needs no private copy.
        alias_frame_guard = _guard_accepted_host_alias(output_spec, tensor_args, tx)
        written = (
            _guard_effectful_inputs(output_spec, tensor_args, tx, returned)
            if output_spec.get(_EFFECTFUL)
            else []
        )

        def guard_inputs() -> None:
            if output_spec.get(_EFFECTFUL):
                hop = next(
                    node
                    for node in reversed(tx.output.graph.nodes)
                    if node.target is helion_kernel_wrapper_mutation
                )
                if tree_spec_str is not None:
                    returned.record(hop, output_spec)
                if written and tx.output.is_root_tracer():
                    tx.output.add_graph_finalizer(
                        partial(_order_frame_aliases, hop=hop, written=written)
                    )
                return
            guard_other_frame_inputs(
                tx,
                alias_frame_guard,
                helion_kernel_wrapper_mutation,
                _KEYWORD_WRITE_ERROR
                if _KEYWORD_WRITES in output_spec or _CONTAINER_WRITES in output_spec
                else _DEVICE_HOST_ALIAS_MUTATION,
            )

        def proxy_expr(value: torch.SymInt | torch.SymFloat) -> object:
            # Emit the arithmetic in Dynamo: older make_fx cannot rebuild e.g.
            # a three-factor stride. The lookup resolves lazy symbol proxies.
            unbound = _lookup_unbound_symbols(tracer, value)
            assert not unbound, f"{value} has unbound symbols {unbound}"
            expr = cast("sympy.Expr", value.node.expr)
            return sympy_interp(_ProxyReferenceAnalysis, tracer.bound_symbols, expr)

        leaf_specs = pytree.tree_map_only(
            _SYM_SCALAR_TYPES, proxy_expr, output_spec["leaf_specs"]
        )
        output_spec["leaf_specs"] = leaf_specs
        if written and not tx.output.is_root_tracer():
            tensor_proxies.update(_nested_mutation_peers(tx, written, output_spec))
        hop_kwargs = {
            "kernel_idx": self._kernel_idx,
            "constant_args": constant_args,
            "tensor_args": tensor_proxies,
            "output_spec": output_spec,
        }

        tree_spec_str = cast("str | None", output_spec.get("tree_spec_str"))
        if tree_spec_str is None:
            # Pure mutation kernel: emit HOP for side effects, return None
            tx.output.create_proxy(
                "call_function",
                helion_kernel_wrapper_mutation,
                (),
                hop_kwargs,
            )
            guard_inputs()
            return variables.ConstantVariable.create(None)

        tree_spec = pytree.treespec_loads(tree_spec_str)
        masks = [s["type"] == "scalar" for s in leaf_specs]
        # Dynamo's sourceless builder only wraps bare symbols, not expressions.
        const_values = []
        for spec in leaf_specs:
            value = spec.get("scalar_value")
            if isinstance(value, torch.fx.Proxy):
                value = variables.SymNodeVariable.create(tx, value)
            const_values.append(value)
        ret_spec = _HopOutputSpec(
            treespec=tree_spec,
            masks_to_filter_const_values=masks if any(masks) else None,
            const_values=const_values if any(masks) else None,
        )
        result = _call_function_and_unflatten_output(
            cast("Any", tx),
            helion_kernel_wrapper_mutation,
            (),
            hop_kwargs,
            None,
            ret_spec,
            None,
        )
        guard_inputs()
        if container_specs and output_spec.get("direct_aliases"):
            param_vars.update(
                (key.as_python_constant(), item) for key, item in tensor_args.items()
            )
        return _replace_direct_aliases(result, output_spec, param_vars)


def torch_compile_captures_kernel_hop(backend: str) -> bool:
    """Whether ``torch.compile`` captures ``backend`` kernels as the Helion HOP.

    Builds with Helion's fusion entrypoints capture every kernel as the HOP.
    Older builds let Dynamo trace the call inline, except on backends whose
    launch Dynamo cannot trace; those take the HOP with an unfused lowering.
    """
    return (
        supports_torch_compile_fusion()
        or not get_backend(backend).dynamo_captures_kernel_launch
    )


def register_dynamo_variable() -> None:
    """Register HelionKernelVariable with Dynamo's VariableBuilder."""

    def wrap_helion_kernel(self: VariableBuilder, value: Kernel) -> VariableTracker:
        inline = None
        if not supports_torch_compile_fusion():
            backend = get_backend(value.settings.backend)
            # A backend that lowers unfused anyway gains nothing from upgrading.
            if value.settings.torch_compile_fusion and backend.supports_inductor_fusion:
                raise RuntimeError(
                    "torch_compile_fusion=True requires PyTorch nightly build. "
                    "Please upgrade PyTorch or disable torch_compile_fusion."
                )
            # Without the fusion entrypoints, Dynamo traces the call inline
            # unless it cannot trace the launch (torch_compile_captures_kernel_hop).
            if backend.dynamo_captures_kernel_launch:
                if not (
                    supports_torch_compile_template_lowering()
                    and backend.dynamo_inline_capture_loses_view_writes
                ):
                    return self.wrap_user_defined(value)
                # A call that writes an input through a view (see
                # _writes_through_a_view) is captured as the HOP, which
                # functionalizes the whole input; any other call is still
                # traced inline.
                inline = self.wrap_user_defined(value)
            elif not supports_torch_compile_template_lowering():
                raise RuntimeError(
                    "torch.compile of a Helion kernel on the "
                    f"{value.settings.backend!r} backend requires a PyTorch "
                    "build with Helion's Inductor template lowering. "
                    "Please upgrade PyTorch."
                )
        # Import template_buffer to register the HOP's Inductor lowering
        from helion._compiler._inductor import template_buffer  # noqa: F401

        self.install_guards(GuardBuilder.ID_MATCH)
        return HelionKernelVariable(value, None, inline=inline, source=self.source)

    VariableBuilder._type_dispatch()[Kernel] = wrap_helion_kernel
