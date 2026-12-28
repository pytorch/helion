"""Guarded layout facts for static host views of one input allocation."""

from __future__ import annotations

import ast
import math

import torch

from ...language.constexpr import specialize
from ..ast_extension import ExtendedAST
from ..ast_extension import LoopType
from ..compile_environment import CompileEnvironment
from ..host_function import HostFunction
from ..output_header import library_import_value
from ..type_info import CallableType
from ..type_info import TensorAttributeType
from ..type_info import TensorType
from .contiguous_copy import CopyTensorFacts
from .memory_ops import tensor_has_specialized_base_alignment

_VIEWS = frozenset(
    {
        "view",
        "reshape",
        "flatten",
        "t",
        "transpose",
        "permute",
        "squeeze",
        "unsqueeze",
        "detach",
    }
)
_METADATA = frozenset(
    {"size", "stride", "dim", "ndimension", "numel", "element_size", "is_contiguous"}
)
_PURE_HOST_CALLS = frozenset(
    {
        torch.empty,
        torch.empty_like,
        torch.zeros,
        torch.zeros_like,
        torch.ones,
        torch.ones_like,
        torch.full,
        torch.full_like,
        torch.promote_types,
        specialize,
        math.ceil,
        math.exp,
        math.floor,
        math.gcd,
        math.isqrt,
        math.log,
        math.log2,
        math.prod,
        math.sqrt,
    }
)


def _keyed_geometry(value: ast.expr, known: set[str], torch_names: set[str]) -> bool:
    """Literal values, bound tensors and metadata from known tensor operations."""
    if isinstance(value, ast.Constant):
        return True
    if isinstance(value, ast.Name):
        return value.id in known
    if isinstance(value, ast.UnaryOp):
        return isinstance(value.op, (ast.USub, ast.UAdd)) and isinstance(
            value.operand, ast.Constant
        )
    if isinstance(value, (ast.Tuple, ast.List)):
        return all(_keyed_geometry(i, known, torch_names) for i in value.elts)
    if isinstance(value, ast.Attribute):
        base = value.value
        if isinstance(base, ast.Name) and base.id in torch_names:
            return isinstance(getattr(torch, value.attr, None), torch.dtype)
        return (
            isinstance(base, ExtendedAST)
            and isinstance(base._type_info, TensorType)
            and value.attr in {"shape", "ndim", "device", "dtype"}
            and _keyed_geometry(base, known, torch_names)
        )
    if (
        not isinstance(value, ast.Call)
        or not isinstance(value.func, ast.Attribute)
        or not isinstance(value.func, ExtendedAST)
        or any(kw.arg in (None, "out") for kw in value.keywords)
    ):
        return False
    receiver = value.func.value
    callee = value.func._type_info
    if isinstance(callee, TensorAttributeType):
        if callee.attr() not in _VIEWS | _METADATA or not _keyed_geometry(
            receiver, known, torch_names
        ):
            return False
    elif (
        isinstance(callee, CallableType)
        and isinstance(receiver, ast.Name)
        and receiver.id in torch_names
        and any(callee.value is fn for fn in _PURE_HOST_CALLS)
    ):
        # These factories can consult the process default dtype. A later
        # element_size() can turn that external setting into an extent.
        if callee.value in (
            torch.empty,
            torch.zeros,
            torch.ones,
            torch.full,
        ) and not any(
            kw.arg == "dtype"
            and isinstance(kw.value, ExtendedAST)
            and kw.value._type_info is not None
            and isinstance(kw.value._type_info.proxy(), torch.dtype)
            for kw in value.keywords
        ):
            return False
    else:
        return False
    return all(
        _keyed_geometry(arg, known, torch_names)
        for arg in (*value.args, *(kw.value for kw in value.keywords))
    )


def pointer_preserving_views(
    *, require_keyed_geometry: bool = False
) -> dict[torch.Tensor, torch.Tensor] | None:
    """Follow known host view and relative-slice operations, declining unknown
    prefix effects.

    Fake input creation can normalize the source storage offset to zero. An
    explicit absolute ``as_strided(storage_offset=...)`` therefore cannot be
    proved from fake offsets alone. Only operations guaranteed either to
    preserve the source data pointer (alongside pure tensor-factory and
    ``math.*`` scalar calls in ``_PURE_HOST_CALLS``) or to shift it by a
    static relative slice offset (``ast.Subscript`` without tensor indices)
    are followed; the callers check the alignment of that relative offset
    (``input_view_copy_facts`` requires 16 bytes). An unknown call, an
    earlier host loop, or the absence of a top-level grid leaves the prefix
    unproved. A shape-specialized grid also needs the prefix to read only
    keyed tensor metadata.
    """
    result: dict[torch.Tensor, torch.Tensor] = {}
    host = HostFunction.current()
    # Only modules imported by the generated host code retain their identity.
    # Other module globals, including aliases of torch, are reread at launch.
    imports = (
        CompileEnvironment.current().backend.library_imports
        if require_keyed_geometry
        else {}
    )
    torch_names = {
        name
        for name in imports
        if name not in host.params.arguments
        and host.fn.__globals__.get(name) is torch
        and library_import_value(name, imports) is torch
    }
    known = {
        key
        for key, arg in host.params.arguments.items()
        if isinstance(arg, torch.Tensor)
    }
    for statement in host.body:
        if isinstance(statement, ast.For):
            if (
                isinstance(statement, ExtendedAST)
                and statement._loop_type is LoopType.GRID
            ):
                if require_keyed_geometry:
                    call = statement.iter
                    if (
                        not isinstance(call, ast.Call)
                        or any(kw.arg in (None, "out") for kw in call.keywords)
                        or not all(
                            _keyed_geometry(arg, known, torch_names)
                            for arg in (*call.args, *(kw.value for kw in call.keywords))
                        )
                    ):
                        return None
                return result
            return None
        if not isinstance(statement, (ast.Assign, ast.AnnAssign, ast.Expr, ast.Assert)):
            return None
        targets = (
            statement.targets
            if isinstance(statement, ast.Assign)
            else [statement.target]
            if isinstance(statement, ast.AnnAssign)
            else []
        )
        if any(
            isinstance(node, (ast.Attribute, ast.Subscript))
            for target in targets
            for node in ast.walk(target)
        ):
            return None
        # A subscription can take a data-dependent number of elements, and
        # a global/module attribute can be reread with a new value on a cached
        # host call. Limit a shape-specialized grid to tensor metadata, local
        # values derived from it, and the literal Torch factories below.
        if require_keyed_geometry:
            value = (
                statement.test if isinstance(statement, ast.Assert) else statement.value
            )
            if value is None or not _keyed_geometry(value, known, torch_names):
                return None
            known.update(
                node.id
                for target in targets
                for node in ast.walk(target)
                if isinstance(node, ast.Name) and isinstance(node.ctx, ast.Store)
            )
        for node in ast.walk(statement):
            if (
                isinstance(node, ast.Subscript)
                and isinstance(node.ctx, ast.Load)
                and isinstance(node, ExtendedAST)
                and isinstance(node._type_info, TensorType)
                and isinstance(node.value, ExtendedAST)
                and isinstance(node.value._type_info, TensorType)
            ):
                # Pure static tensor slicing (e.g. ``w[k0:k1]`` or ``out[:, n0:n1]``)
                # shifts the data pointer by a constant relative offset from its base
                # tensor rather than setting an absolute storage offset. Skip any
                # tensor-valued or non-static subscript (leaving it unmapped without
                # invalidating unrelated views).
                if any(
                    isinstance(sub, ExtendedAST)
                    and isinstance(sub._type_info, TensorType)
                    for sub in ast.walk(node.slice)
                ):
                    continue
                value = node._type_info.proxy()
                base = node.value._type_info.proxy()
                if (
                    value.dtype != base.dtype
                    or value.untyped_storage()._cdata != base.untyped_storage()._cdata
                    or type(value.storage_offset()) is not int
                    or type(base.storage_offset()) is not int
                    or value.storage_offset() < base.storage_offset()
                ):
                    continue
                if value is not base:
                    result[value] = base
                continue
            if not isinstance(node, ast.Call):
                continue
            if (
                not isinstance(node, ExtendedAST)
                or not isinstance(node.func, ExtendedAST)
                or any(keyword.arg in (None, "out") for keyword in node.keywords)
            ):
                return None
            callee = node.func._type_info
            if isinstance(callee, CallableType) and any(
                callee.value is fn for fn in _PURE_HOST_CALLS
            ):
                continue
            if not isinstance(callee, TensorAttributeType):
                return None
            method = callee.attr()
            if method in _METADATA:
                continue
            if method not in _VIEWS or not isinstance(node._type_info, TensorType):
                return None
            value, base = node._type_info.proxy(), callee.tensor.proxy()
            if (
                value.dtype != base.dtype
                or value.untyped_storage()._cdata != base.untyped_storage()._cdata
                or type(value.storage_offset()) is not int
                or type(base.storage_offset()) is not int
                or value.storage_offset() != base.storage_offset()
            ):
                return None
            if value is not base:
                result[value] = base
    return None


def pointer_preserving_input_base(
    env: CompileEnvironment, tensor: torch.Tensor
) -> torch.Tensor | None:
    """The unique input from which a chain of static host views derives ``tensor``.

    Each link preserves the data pointer or shifts it by a static relative
    slice offset (``pointer_preserving_views``); the fake storage offsets of
    ``tensor`` and the input give the relative offset of the chain.
    """
    storage = tensor.untyped_storage()._cdata
    inputs = [
        source
        for source in env.input_sources
        if source.untyped_storage()._cdata == storage
    ]
    if len(inputs) != 1:
        return None
    base = inputs[0]
    views = pointer_preserving_views()
    if views is None:
        return None
    current = tensor
    visited: set[torch.Tensor] = set()
    while current is not base:
        if current in visited or current not in views:
            return None
        visited.add(current)
        current = views[current]
    return base


def input_view_copy_facts(
    env: CompileEnvironment, tensor: torch.Tensor
) -> CopyTensorFacts | None:
    """Recover exact strides and pointer alignment through a static alias view.

    Full input metadata is part of the bound-kernel key. A proved pointer-
    preserving view with literal strides from exactly one traced input
    therefore inherits that input's guarded pointer alignment. Multiple input
    aliases are deliberately ambiguous: their relative offsets could change
    while the runtime storage-overlap classifier still reports overlap.

    Fresh allocations, symbolic view layouts, dtype reinterpretation and
    unguarded inputs do not receive a proof from this helper.
    """
    if (
        "input_tensor_metadata" not in env.compiler_fact_specialization_facts
        or not env.settings.static_shapes
        or env.tensor_input_source(tensor) is not None
    ):
        return None
    strides = tuple(tensor.stride())
    offset = tensor.storage_offset()
    if any(type(stride) is not int for stride in strides) or type(offset) is not int:
        return None
    base = pointer_preserving_input_base(env, tensor)
    if base is None:
        return None
    base_offset = base.storage_offset()
    if (
        base.dtype != tensor.dtype
        or type(base_offset) is not int
        or env.tensor_input_source(base) is None
        or (offset - base_offset) * tensor.element_size() % 16
        or not tensor_has_specialized_base_alignment(env, base, 16)
    ):
        return None
    return CopyTensorFacts(env.backend.dtype_str(tensor.dtype), strides, 16)
