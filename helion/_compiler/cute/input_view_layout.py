"""Guarded placement and layout facts for host tensors."""

from __future__ import annotations

import ast
import math
import types
from typing import TYPE_CHECKING

import torch

from ..._utils import cdiv
from ..._utils import next_power_of_2
from ...language.constexpr import specialize
from ..ast_extension import ExtendedAST
from ..ast_extension import LoopType
from ..compile_environment import CompileEnvironment
from ..compile_environment import _has_unbacked
from ..compile_environment import _symint_expr
from ..host_function import HostFunction
from ..output_header import library_import_value
from ..type_info import HOST_DTYPE_CASTS
from ..type_info import CallableType
from ..type_info import CollectionType
from ..type_info import DictType
from ..type_info import LiteralType
from ..type_info import NestedFunctionType
from ..type_info import SequenceType
from ..type_info import SymBoolType
from ..type_info import SymIntType
from ..type_info import TensorAttributeType
from ..type_info import TensorType
from ..utils import is_basic_host_subscript
from ..variable_origin import BuiltinOrigin
from ..variable_origin import GlobalOrigin
from .contiguous_copy import CopyTensorFacts
from .host_values import _constant
from .memory_ops import tensor_has_specialized_base_alignment
from .state import cute_env_state

if TYPE_CHECKING:
    from collections.abc import Collection
    from collections.abc import Iterable
    from collections.abc import Iterator
    from collections.abc import Sequence
    from typing import Literal

    from ..type_info import TypeInfo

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
# ``torch.t(x)`` and ``torch.transpose(x, d0, d1)``: the views ``x.t()`` and
# ``x.transpose(d0, d1)`` of their first argument (any two dims: a transpose
# keeps the data pointer, which ``_same_data_pointer`` checks).
_VIEW_FUNCTIONS = (torch.t, torch.transpose)
_METADATA = frozenset(
    {"size", "stride", "dim", "ndimension", "numel", "element_size", "is_contiguous"}
)
_VIEW_METHODS = _VIEWS | {
    "as_strided",
    "expand",
    "expand_as",
    "narrow",
    "select",
    "unfold",
    "view_as",
    "reshape_as",
}
_ALLOCATIONS = frozenset(
    {
        "clone",
        "new_empty",
        "new_zeros",
        "new_full",
        "new_ones",
        "new_empty_strided",
        "repeat",
    }
)
_TORCH_VIEWS = (
    torch.as_strided,
    torch.detach,
    torch.flatten,
    torch.narrow,
    torch.permute,
    torch.reshape,
    torch.select,
    torch.squeeze,
    torch.t,
    torch.transpose,
    torch.unsqueeze,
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


def _tensor(node: ast.AST) -> torch.Tensor | None:
    if isinstance(node, ExtendedAST) and isinstance(node._type_info, TensorType):
        return node._type_info.fake_value
    return None


def _collection(node: ast.AST) -> SequenceType | DictType | None:
    if isinstance(node, ExtendedAST) and isinstance(
        node._type_info, (SequenceType, DictType)
    ):
        return node._type_info
    return None


def _mutable_container(node: ast.AST) -> SequenceType | DictType | None:
    info = _collection(node)
    if isinstance(info, DictType) or (
        isinstance(info, SequenceType) and info.python_type is list
    ):
        return info
    return None


def _tensor_argument(value: object) -> bool:
    """Arguments held by tensor metadata, including nested tensor containers.

    The binding holds a dict's entries by key. Its insertion order can vary.
    A number in an argument container need not be specialized by value.
    """
    if type(value) is dict:
        return all(_tensor_argument(item) for item in value.values())
    if type(value) is tuple or type(value) is list:
        return all(_tensor_argument(item) for item in value)
    return isinstance(value, torch.Tensor) or value is None


def _explicit_dtype(node: ast.Call) -> bool:
    return any(
        kw.arg == "dtype"
        and isinstance(kw.value, ExtendedAST)
        and isinstance(kw.value._type_info, LiteralType)
        and isinstance(kw.value._type_info.value, torch.dtype)
        for kw in node.keywords
    )


def _keyed_geometry(
    value: ast.expr,
    known: set[str],
    torch_names: set[str],
    *,
    views: bool = False,
    container: bool = False,
) -> bool:
    """Literal values, bound tensors and metadata from known tensor operations.

    A slice needs its bounds and its base's geometry. A shape-specialized
    grid has a narrower contract and admits no indexing or arithmetic.
    """

    def held(expr: ast.expr, *, container: bool = False) -> bool:
        return _keyed_geometry(
            expr, known, torch_names, views=views, container=container
        )

    def scalar(expr: ast.expr) -> bool:
        # A tensor contributes metadata, never its contents (including
        # a scalar tensor used as a predicate or an offset).
        return _tensor(expr) is None and held(expr)

    # Arithmetic can turn a symbolic predicate into its hint. Even for
    # an input size, the key need not hold the inequality.
    if isinstance(value, ExtendedAST) and isinstance(value._type_info, SymBoolType):
        return False
    if isinstance(value, ast.Constant):
        return True
    if isinstance(value, ast.Name):
        return value.id in known and (
            not views or container or _mutable_container(value) is None
        )
    if isinstance(value, ast.UnaryOp):
        if views and isinstance(value.op, (ast.Not, ast.USub, ast.UAdd)):
            return scalar(value.operand)
        return isinstance(value.op, (ast.USub, ast.UAdd)) and isinstance(
            value.operand, ast.Constant
        )
    if isinstance(value, (ast.Tuple, ast.List)):
        return all(held(i) for i in value.elts)
    if views:
        if (
            isinstance(value, ast.Call)
            and isinstance(value.func, ast.Name)
            and isinstance(value.func, ExtendedAST)
            and isinstance(value.func._type_info, CallableType)
            and value.func._type_info.value is range
            and isinstance(value.func._type_info.origin, BuiltinOrigin)
            and value.func.id == "range"
        ):
            return not value.keywords and all(scalar(arg) for arg in value.args)
        if isinstance(value, ast.Dict):
            return all(key is not None and scalar(key) for key in value.keys) and all(
                held(item) for item in value.values
            )
        if isinstance(value, ast.IfExp):
            return scalar(value.test) and held(value.body) and held(value.orelse)
        if isinstance(value, ast.BoolOp):
            return all(scalar(item) for item in value.values)
        if isinstance(value, ast.Compare):
            if len(value.ops) == 1 and isinstance(value.ops[0], (ast.Is, ast.IsNot)):
                other = value.comparators[0]
                return (
                    isinstance(other, ast.Constant)
                    and other.value is None
                    and held(value.left)
                )
            return scalar(value.left) and all(scalar(x) for x in value.comparators)
        if isinstance(value, ast.Slice):
            return all(
                item is None or scalar(item)
                for item in (value.lower, value.upper, value.step)
            )
        if isinstance(value, ast.BinOp):
            return (
                isinstance(
                    value.op, (ast.Add, ast.Sub, ast.Mult, ast.FloorDiv, ast.Mod)
                )
                and scalar(value.left)
                and scalar(value.right)
            )
        if isinstance(value, ast.Subscript):
            # Permit looking up a tensor in a held list or mapping. Don't
            # promote a mutable scalar list or a dict's iteration order
            # into held metadata along with it.
            if not container and _mutable_container(value) is not None:
                return False
            if _mutable_container(value.value) is not None:
                return (
                    (
                        _tensor(value) is not None
                        or container
                        and _collection(value) is not None
                    )
                    and held(value.value, container=True)
                    and scalar(value.slice)
                )
            source = _collection(value.value)
            return (
                (
                    _tensor(value.value) is not None
                    or isinstance(source, SequenceType)
                    and source.python_type in (tuple, torch.Size)
                )
                and held(value.value)
                and held(value.slice)
                and isinstance(value.slice, ExtendedAST)
                and value.slice._type_info is not None
                and is_basic_host_subscript(value.slice._type_info.proxy())
            )
    if isinstance(value, ast.Attribute):
        base = value.value
        if isinstance(base, ast.Name) and base.id in torch_names:
            return isinstance(getattr(torch, value.attr, None), torch.dtype)
        if views and value.attr == "itemsize":
            # A module attribute can trace as the same dtype as an input
            # and still change between launches. Check the dtype's source.
            return (
                isinstance(base, ExtendedAST)
                and isinstance(base._type_info, LiteralType)
                and isinstance(base._type_info.value, torch.dtype)
                and held(base)
            )
        return (
            isinstance(base, ExtendedAST)
            and isinstance(base._type_info, TensorType)
            and (
                value.attr in {"shape", "ndim", "device", "dtype"}
                or views
                and value.attr in {"T", "mT"}
            )
            and held(base)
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
        methods = _VIEW_METHODS | _ALLOCATIONS if views else _VIEWS
        if not held(receiver) or callee.attr() not in methods | _METADATA:
            return False
    elif (
        isinstance(callee, CallableType)
        and isinstance(receiver, ast.Name)
        and receiver.id in torch_names
        and (
            any(callee.value is fn for fn in _PURE_HOST_CALLS)
            or views
            and any(
                callee.value is fn
                for fn in (
                    *_TORCH_VIEWS,
                    torch.clone,
                    torch.empty_strided,
                    torch.constant_pad_nd,
                )
            )
        )
    ):
        # These factories can consult the process default dtype. A later
        # element_size() can turn that external setting into an extent.
        if callee.value in (
            torch.empty,
            torch.empty_strided,
            torch.zeros,
            torch.ones,
            torch.full,
        ) and not _explicit_dtype(value):
            return False
    elif not (
        views
        and isinstance(callee, CallableType)
        and (
            callee.value is specialize
            or isinstance(receiver, ast.Name)
            and receiver.id == "helion"
            and receiver.id in known
            and (callee.value is cdiv or callee.value is next_power_of_2)
        )
    ):
        return False
    return all(held(arg) for arg in (*value.args, *(kw.value for kw in value.keywords)))


def _keyed_truth(test: ast.expr, known: set[str], torch_names: set[str]) -> bool:
    """Whether type propagation could choose the same arm as every launch."""
    # A tensor's contents are not keyed. Even a comparison of keyed metadata
    # may be symbolic, in which case propagation visits both arms.
    info = test._type_info if isinstance(test, ExtendedAST) else None
    return (
        isinstance(info, LiteralType)
        or isinstance(info, CollectionType)
        and info.contents_exact
    ) and _keyed_geometry(test, known, torch_names, views=True)


def _held_callee(func: ast.expr, callee_names: set[str], torch_names: set[str]) -> bool:
    """Is the operation itself fixed by the wrapper or its arguments?"""
    if not isinstance(func, ExtendedAST):
        return False
    callee = func._type_info
    if isinstance(func, ast.Name):
        return func.id in callee_names or (
            isinstance(callee, CallableType)
            and isinstance(callee.origin, BuiltinOrigin)
            and callee.origin.name == func.id
        )
    if isinstance(func, ast.Attribute):
        if isinstance(callee, TensorAttributeType):
            # Even a tensor of unproved layout has a fixed method. Its
            # layout can still flow to the result via _tensor_operands.
            return True
        # Include unbound methods (torch.Tensor.repeat) and torch.ops.
        root = func.value
        while isinstance(root, ast.Attribute):
            root = root.value
        return isinstance(root, ast.Name) and (
            root.id in torch_names
            or isinstance(root, ExtendedAST)
            and root._type_info is not None
            and isinstance(root._type_info.origin, GlobalOrigin)
            and root._type_info.origin.name == root.id
        )
    return (
        isinstance(func, ast.Call)
        and isinstance(func.func, ast.Name)
        and isinstance(func.func, ExtendedAST)
        and isinstance(func.func._type_info, CallableType)
        and func.func._type_info.value is getattr
        and _held_callee(func.func, callee_names, torch_names)
        and len(func.args) == 2
        and _tensor(func.args[0]) is not None
        and isinstance(func.args[1], ast.Constant)
    )


def _torch_names(host: HostFunction) -> set[str]:
    # Other module globals, including aliases of torch, are reread at launch.
    imports = CompileEnvironment.current().backend.library_imports
    return {
        name
        for name in imports
        if name not in host.params.arguments
        and host.fn.__globals__.get(name) is torch
        and library_import_value(name, imports) is torch
    }


def _host_nodes(node: ast.AST) -> Iterator[ast.AST]:
    if (
        isinstance(node, ast.For)
        and isinstance(node, ExtendedAST)
        and node._loop_type in (LoopType.GRID, LoopType.DEVICE)
    ):
        yield from _host_nodes(node.iter)
        return
    yield node
    if isinstance(node, ast.FunctionDef):
        # The body executes at a call, possibly only on the device.
        # Defaults and decorators execute when the definition is reached.
        for expr in (*node.decorator_list, *node.args.defaults, *node.args.kw_defaults):
            if expr is not None:
                yield from _host_nodes(expr)
        return
    for child in ast.iter_child_nodes(node):
        yield from _host_nodes(child)


def _written_names(nodes: Iterable[ast.AST]) -> set[str]:
    names = set()
    for node in nodes:
        if isinstance(node, ast.Name) and isinstance(node.ctx, (ast.Store, ast.Del)):
            names.add(node.id)
        elif isinstance(node, ast.FunctionDef):
            names.add(node.name)
    return names


def _both_arms_allocate(branch: ast.If, torch_names: set[str]) -> bool:
    """A conditional fill can have an unknown layout but fresh storage.

    Only one arm need have types. Recognize a direct torch allocation,
    optionally followed by arithmetic with a literal, in both arms.
    """

    def allocation(body: list[ast.stmt]) -> str | None:
        if (
            len(body) != 1
            or not isinstance(stmt := body[0], ast.Assign)
            or len(stmt.targets) != 1
            or not isinstance(target := stmt.targets[0], ast.Name)
        ):
            return None
        rhs = stmt.value
        if (
            isinstance(rhs, ast.BinOp)
            and isinstance(rhs.op, (ast.Add, ast.Sub, ast.Mult))
            and isinstance(rhs.right, ast.Constant)
            and type(rhs.right.value) in (int, float)
        ):
            rhs = rhs.left
        if (
            isinstance(rhs, ast.Call)
            and isinstance(rhs.func, ast.Attribute)
            and isinstance(rhs.func.value, ast.Name)
            and rhs.func.value.id in torch_names
            and rhs.func.attr in ("empty", "full", "zeros", "ones")
            and not any(kw.arg in (None, "out") for kw in rhs.keywords)
        ):
            return target.id
        return None

    name = allocation(branch.body)
    return name is not None and name == allocation(branch.orelse)


def _unpacked_keys(target: ast.expr, fields: Sequence[TypeInfo]) -> Iterator[str]:
    """Names that read mapping iteration order in a nested unpack."""
    if not isinstance(target, (ast.Tuple, ast.List)):
        return
    # A star takes the middle fields and can itself unpack them.
    offset = 0
    for i, item in enumerate(target.elts):
        if isinstance(item, ast.Starred):
            offset = len(fields) - len(target.elts)
            if isinstance(item.value, (ast.Tuple, ast.List)):
                yield from _unpacked_keys(item.value, fields[i : i + offset + 1])
        elif isinstance(item, (ast.Tuple, ast.List)):
            field = fields[i + offset]
            if isinstance(field, DictType):
                yield from _written_names(ast.walk(item))
            elif isinstance(field, SequenceType):
                yield from _unpacked_keys(item, field.element_types)


def _nested_test_inputs(
    branch: ast.If, names: set[str]
) -> Iterator[tuple[ast.If, set[str]]]:
    # An elif or nested if sees neither its own assignments nor those
    # in the opposite arm. Earlier statements in its arm can rebind a
    # name. Stop at loops, whose earlier iterations can do the same.
    for arm in (branch.body, branch.orelse):
        before = names
        for stmt in arm:
            if isinstance(stmt, ast.If):
                yield stmt, before
                yield from _nested_test_inputs(stmt, before)
            if stmt is not arm[-1]:
                before = before - _written_names(_host_nodes(stmt))


def _argument(node: ast.Call, position: int, name: str) -> ast.expr | None:
    if position < len(node.args):
        return node.args[position]
    return next((kw.value for kw in node.keywords if kw.arg == name), None)


def _receiver(node: ast.Call, *, method: bool) -> ast.expr | None:
    if method:
        return node.func.value if isinstance(node.func, ast.Attribute) else None
    return _argument(node, 0, "input")


def _held_extent(
    arg: ast.expr, known: set[str], torch_names: set[str], *, inplace: bool = False
) -> bool:
    # Only an unbacked width still requires a runtime stride check.
    # A SymInt can already be a literal (64 + (n > 64)) or the symbol
    # of a keyed input size with an unkeyed addend folded away. In
    # place, an alias may still hold the old concrete extent.
    if isinstance(arg, (ast.Tuple, ast.List)):
        return all(
            _held_extent(item, known, torch_names, inplace=inplace) for item in arg.elts
        )
    if isinstance(arg, ast.Starred):
        arg = arg.value
    return (
        not inplace
        and isinstance(arg, ExtendedAST)
        and isinstance(arg._type_info, SymIntType)
        and _has_unbacked(arg._type_info.to_sympy())
    ) or _keyed_geometry(arg, known, torch_names, views=True)


def _held_strided_layout(
    node: ast.Call,
    known: set[str],
    torch_names: set[str],
    *,
    first: int,
    inplace: bool = False,
) -> bool:
    # A packet proof reads the traced row strides too. Even when the
    # pointer stays put, an unkeyed stride can misalign every other row.
    if any(isinstance(arg, ast.Starred) for arg in node.args) or any(
        kw.arg is None for kw in node.keywords
    ):
        return False

    size = _argument(node, first, "size")
    stride = _argument(node, first + 1, "stride")
    return (
        size is not None
        and stride is not None
        and _held_extent(size, known, torch_names, inplace=inplace)
        and _keyed_geometry(stride, known, torch_names, views=True)
    )


def _strided_origin(
    node: ast.Call,
    known: set[str],
    torch_names: set[str],
    *,
    method: bool,
    inplace: bool = False,
) -> Literal["receiver", "storage"] | None:
    """Which pointer a layout with held sizes and strides starts from."""
    first = 0 if method else 1
    if not _held_strided_layout(node, known, torch_names, first=first, inplace=inplace):
        return None
    receiver = _receiver(node, method=method)
    # A constant layout can be a no-op on the selected example and
    # resize a different tensor when the selector changes.
    if inplace and (
        receiver is None
        or not _keyed_geometry(receiver, known, torch_names, views=True)
    ):
        return None
    offset = _argument(node, first + 2, "storage_offset")
    if offset is None or isinstance(offset, ast.Constant) and offset.value is None:
        return "receiver"
    # x.storage_offset() names x's own start, even if the stand-in
    # starts at zero. Require the same name, not just a traced alias.
    if (
        isinstance(receiver, ast.Name)
        and isinstance(offset, ast.Call)
        and isinstance(offset.func, ast.Attribute)
        and offset.func.attr == "storage_offset"
        and isinstance(offset.func.value, ast.Name)
        and offset.func.value.id == receiver.id
        and _tensor(offset.func.value) is _tensor(receiver)
        and not any(isinstance(child, ast.NamedExpr) for child in ast.walk(node))
    ):
        return "receiver"
    return "storage" if _tensor(offset) is None else None


_LAYOUT_MUTATIONS = frozenset(
    {
        "as_strided_",
        "set_",
        "resize_",
        "resize_as_",
        "squeeze_",
        "unsqueeze_",
        "swapaxes_",
        "swapdims_",
        "t_",
        "transpose_",
    }
)


def _out_arguments(node: ast.Call) -> Iterator[TypeInfo]:
    """Destinations a call can resize, including tuple and named outputs."""
    if not node.keywords:
        return
    names = {"out"}
    callee = node.func._type_info if isinstance(node.func, ExtendedAST) else None
    fn = callee.value if isinstance(callee, CallableType) else None
    if isinstance(fn, (torch._ops.OpOverload, torch._ops.OpOverloadPacket)):
        # An overload can name each destination, e.g. sort.values.
        schemas = (
            (fn._schema,)
            if isinstance(fn, torch._ops.OpOverload)
            else fn._schemas.values()
        )
        for schema in schemas:
            names.update(arg.name for arg in schema.arguments if arg.is_out)
    for kw in node.keywords:
        if not isinstance(kw.value, ExtendedAST) or kw.value._type_info is None:
            continue
        info = kw.value._type_info
        if kw.arg in names:
            yield info
        elif kw.arg is None and isinstance(info, DictType):
            for key, value in info.element_types.items():
                if key in names:
                    yield value


def _native_operation(node: ast.Call) -> tuple[str, bool] | None:
    """The operation name and whether the callee holds the receiver."""
    if not isinstance(node.func, ExtendedAST):
        return None
    callee = node.func._type_info
    if isinstance(callee, TensorAttributeType):
        return callee.attr(), True
    if not isinstance(callee, CallableType):
        return None
    fn = callee.value
    if fn is torch.split:
        return "split", False
    if isinstance(fn, torch._ops.OpOverload):
        return fn._schema.name.removeprefix("aten::"), False
    if isinstance(fn, torch._ops.OpOverloadPacket):
        return fn._qualified_op_name.removeprefix("aten::"), False
    if isinstance(fn, (types.BuiltinFunctionType, types.MethodDescriptorType)):
        method = isinstance(fn, types.BuiltinFunctionType) and isinstance(
            fn.__self__, torch.Tensor
        )
        return fn.__name__, method
    return None


def _comprehension_writes(
    node: ast.DictComp | ast.ListComp | ast.GeneratorExp,
    callee_names: set[str],
    torch_names: set[str],
) -> Iterator[TypeInfo]:
    """Possible targets across iterations, even for a scalar result.

    Call sites keep only the final iteration's types. A call can write
    through an iteration variable or index another collection in the body.
    """
    for child in ast.walk(node):
        if not isinstance(child, ast.Call):
            continue
        op = _native_operation(child)
        if (
            not _held_callee(child.func, callee_names, torch_names)
            or any(_out_arguments(child))
            or op is not None
            and op[0] in _LAYOUT_MUTATIONS
        ):
            break
    else:
        return
    for child in ast.walk(node):
        if isinstance(child, ast.comprehension):
            child = child.iter
        elif not isinstance(child, ast.Name):
            continue
        if isinstance(child, ExtendedAST) and child._type_info is not None:
            yield child._type_info


def _unheld_dtype(
    node: ast.Call, name: str, known: set[str], torch_names: set[str]
) -> bool:
    if any(
        kw.arg in (None, "dtype")
        and not _keyed_geometry(kw.value, known, torch_names, views=True)
        for kw in node.keywords
    ):
        return True
    # full infers its element type from the fill, including with dtype=None.
    # new_full and full_like instead inherit the template's dtype.
    if (
        name == "full"
        and not _explicit_dtype(node)
        and not any(isinstance(out, TensorType) for out in _out_arguments(node))
    ):
        fill = _argument(node, 1, "fill_value")
        return fill is None or not _keyed_geometry(fill, known, torch_names, views=True)
    return False


def _invalidates_layout(
    node: ast.Call,
    value: torch.Tensor,
    known: set[str],
    torch_names: set[str],
    variable_extents: set[torch.Tensor],
    variable_dtypes: set[torch.UntypedStorage],
) -> bool:
    """Could this call change a tensor's placement or its keyed geometry?"""
    operation = _native_operation(node)
    if operation is None:
        return False
    name, method = operation
    env = CompileEnvironment.current()
    if name in ("full", "full_like", "new_full"):
        # An explicit dtype holds the packet type, not the initial value.
        position = 2 if name == "new_full" and not method else 1
        fill = _argument(node, position, "fill_value")
        if fill is None or not _keyed_geometry(fill, known, torch_names, views=True):
            env.forget_allocation_fill(value)
    if name in HOST_DTYPE_CASTS or name == "type":
        # A conversion that allocated during tracing may later return
        # its input. The dtype or the copy flag can be positional.
        receiver = _receiver(node, method=method)
        if (
            receiver is None
            or not _keyed_geometry(receiver, known, torch_names, views=True)
            or any(k.arg is None for k in node.keywords)
            or not all(
                _keyed_geometry(arg, known, torch_names, views=True)
                for arg in (*node.args, *(k.value for k in node.keywords))
            )
        ):
            base = _tensor(receiver) if receiver is not None else None
            env.record_host_tensor_selection(
                value, (base,) if base is not None else None
            )
            variable_dtypes.add(value.untyped_storage())
            return True
    # A packet uses the traced element width and bit representation even
    # if the wrapper rereads a different dtype at the same element strides.
    if _unheld_dtype(
        node, name, known, torch_names
    ) and env.tensor_storage_is_compiler_allocated(value):
        variable_dtypes.add(value.untyped_storage())
        return True
    if name == "as_strided_":
        # The trace already detected an actual change. An alias (another
        # input standing for the same tensor) can still have literal sizes.
        return CompileEnvironment.current().tensor_has_runtime_layout(value) or (
            _strided_origin(node, known, torch_names, method=method, inplace=True)
            != "receiver"
        )
    if name in ("repeat", "constant_pad_nd"):
        # The new strides also depend on input sizes. For instance,
        # repeating a vector as rows turns its (otherwise immaterial)
        # leading extent into the row stride.
        source = _receiver(node, method=method)
        if source is None or not _keyed_geometry(
            source, known, torch_names, views=True
        ):
            return True
        if name == "constant_pad_nd":
            # Even leading padding can switch from a clone of a cropped
            # input to a contiguous allocation. The fill value is immaterial.
            pad = _argument(node, 1, "pad")
            return pad is None or not _keyed_geometry(
                pad, known, torch_names, views=True
            )
    repeat = name == "repeat"
    if repeat or name.removeprefix("new_") in ("empty", "zeros", "ones", "full"):
        # A fresh allocation can have an unkeyed contiguous row stride.
        # repeat accepts variadic factors just as empty, zeros and ones
        # accept variadic extents. Unbound methods take a receiver first.
        first = int(not method and (repeat or name.startswith("new_")))
        sizes = node.args[first:]
        if not sizes:
            keyword = "repeats" if repeat else "size"
            sizes = [kw.value for kw in node.keywords if kw.arg == keyword]
        if name.endswith("full"):
            # Only full and new_full have a positional fill value.
            sizes = sizes[:1]
        if not sizes:
            return True
        # In a contiguous allocation the first extent contributes to
        # no stride. It can change, even down to zero, without moving
        # the start of any row that the kernel can access.
        if len(sizes) == 1 and isinstance(sizes[0], (ast.Tuple, ast.List)):
            sizes = sizes[0].elts
        if (
            len(sizes) == value.ndim
            and not any(isinstance(size, ast.Starred) for size in sizes)
            and not any(k.arg in (None, "memory_format") for k in node.keywords)
        ):
            if sizes and not _held_extent(sizes[0], known, torch_names):
                # A user can turn this length into a row stride by
                # broadcasting it over a matrix or stacking vectors.
                variable_extents.add(value)
            sizes = sizes[1:]
        return not all(_held_extent(size, known, torch_names) for size in sizes)
    if name in ("empty_strided", "new_empty_strided"):
        # A fresh storage base does not establish the requested strides.
        return not _held_strided_layout(
            node,
            known,
            torch_names,
            first=0 if method or name == "empty_strided" else 1,
        )
    if name in _LAYOUT_MUTATIONS:
        return True
    # A native schema can prove a fresh storage base without saying
    # which arguments determine the result strides. This includes tile,
    # repeat_interleave, narrow_copy and the operand count of cat/stack.
    # Follow tensor inputs via layout_users. Check everything else here.
    if CompileEnvironment.current().tensor_storage_is_compiler_allocated(value):
        if any(
            t.untyped_storage() == value.untyped_storage()
            for t in _tensor_operands(node, layout_only=True)
        ):
            return False
        return any(
            _tensor(arg) is None and not _held_extent(arg, known, torch_names)
            for arg in (*node.args, *(kw.value for kw in node.keywords))
        )
    return False


def _tensor_operands(node: ast.expr, *, layout_only: bool) -> set[torch.Tensor]:
    """Tensor operands a call can move or a result can inherit layouts from.

    The preserve-format factories and clone can copy a dense template's
    strides verbatim. Casts and pointwise operations can do the same.
    Tensor.new_* factories take their own sizes and strides, but can
    still inherit the receiver's dtype (tracked separately).
    """
    inputs: set[torch.Tensor] = set()

    def collect(info: TypeInfo) -> None:
        if isinstance(info, TensorType):
            inputs.add(info.fake_value)
        elif isinstance(info, TensorAttributeType):
            if not layout_only or not info.attr().startswith("new_"):
                inputs.add(info.tensor.fake_value)
        elif (
            isinstance(info, CallableType)
            and isinstance(
                info.value,
                (types.BuiltinMethodType, types.MethodType, types.MethodWrapperType),
            )
            and isinstance(info.value.__self__, torch.Tensor)
            and (not layout_only or not info.value.__name__.startswith("new_"))
        ):
            # An indirect bound call (for example getattr(row, "tile"))
            # has the same layout dependencies as the direct spelling.
            inputs.add(info.value.__self__)

    if isinstance(node, ast.Call):
        operands = (node.func, *node.args, *(kw.value for kw in node.keywords))
    else:
        operands = ast.iter_child_nodes(node)
    for operand in operands:
        if isinstance(operand, ast.Starred):
            operand = operand.value
        if isinstance(operand, ExtendedAST) and operand._type_info is not None:
            operand._type_info.tree_map(collect)
    return inputs


def _metadata_owners(env: CompileEnvironment, tensor: torch.Tensor) -> Iterator[int]:
    # A selection can name any of its alternatives. Static tracing also
    # makes distinct stand-ins for two arguments passed the same Tensor.
    # Sharing storage alone does not make two tensors share metadata.
    for owner in env.tensor_layout_alternatives(tensor) or (tensor,):
        if owner in env.input_sources:
            yield id(env.runtime_value_for_tensor(owner))
        else:
            yield id(owner)


def _explicit_view_size(info: TypeInfo | None) -> bool:
    """A view extent (or sequence of extents) that cannot request inference."""
    if isinstance(info, SequenceType):
        return info.contents_exact and all(
            _explicit_view_size(item) for item in info.element_types
        )
    if isinstance(info, SymIntType):
        return CompileEnvironment.current().known_nonnegative(info.to_sympy())
    return isinstance(info, LiteralType) and type(info.value) is int and info.value >= 0


def _view_base(
    node: ast.expr, env: CompileEnvironment, known: set[str], torch_names: set[str]
) -> torch.Tensor | None:
    """The base of a view whose displacement the trace can supply."""
    if isinstance(node, ast.Attribute) and node.attr in {"T", "mT"}:
        return _tensor(node.value)
    if isinstance(node, ast.Subscript):
        base = _tensor(node.value)
        if not env.settings.static_shapes:
            # A dynamic prefix (kv[:, :, :width]) starts at the receiver
            # for every width. Its endpoint need not be a fixed size.
            slices = (
                node.slice.elts if isinstance(node.slice, ast.Tuple) else [node.slice]
            )
            if all(
                isinstance(item, ast.Slice)
                and item.lower is None
                and (
                    item.step is None
                    or _keyed_geometry(item.step, known, torch_names, views=True)
                )
                for item in slices
            ):
                return base
    elif isinstance(node, ast.Call) and isinstance(node.func, ExtendedAST):
        callee = node.func._type_info
        if isinstance(callee, TensorAttributeType):
            method = callee.attr()
            if method not in _VIEW_METHODS:
                return None
            base = callee.tensor.fake_value
            args = (*node.args, *(kw.value for kw in node.keywords))
            # An allocation's leading extent affects none of its own strides.
            # But expand uses it to choose a zero stride, and view with a -1
            # infers an extent from the receiver's entire element count.
            if method not in {
                "as_strided",
                "select",
                "narrow",
                "reshape",
                "reshape_as",
                "flatten",
                "expand",
                "expand_as",
            } and (
                method != "view"
                or all(
                    isinstance(arg, ExtendedAST) and _explicit_view_size(arg._type_info)
                    for arg in args
                )
            ):
                # A transpose or view keeps the pointer but its arguments
                # determine which axis has unit stride.
                if all(
                    _keyed_geometry(arg, known, torch_names, views=True) for arg in args
                ):
                    return base
                return None
            strided = method == "as_strided"
        elif (
            isinstance(callee, CallableType)
            and any(callee.value is fn for fn in _TORCH_VIEWS)
            and isinstance(node.func, ast.Attribute)
            and isinstance(node.func.value, ast.Name)
            and node.func.value.id in torch_names
        ):
            arg = _argument(node, 0, "input")
            base = _tensor(arg) if arg is not None else None
            strided = callee.value is torch.as_strided
        else:
            return None
        if strided and base is not None:
            origin = _strided_origin(
                node, known, torch_names, method=isinstance(callee, TensorAttributeType)
            )
            if origin == "receiver":
                return base
            # The storage start is known only for a fresh allocation.
            # The offset itself must be held as well.
            if origin is None or not env.tensor_storage_is_compiler_allocated(base):
                return None
    else:
        return None
    if base is None or not _keyed_geometry(node, known, torch_names, views=True):
        return None
    return base


def record_view_placements() -> None:
    """Check the typed host code once, before rewrites and seed selection.

    Storage provenance handles opaque calls and observed metadata changes.
    Even a trace that sees no change can move a tensor at launch, e.g.
    ``x.as_strided_(..., x.storage_offset() // 4)`` when the fake starts
    at zero. Keep these invalidations separate from the view edges so they
    also reach uses through aliases and later grids.
    """
    env = CompileEnvironment.current()
    host = HostFunction.current()
    views: dict[torch.Tensor, torch.Tensor] = {}
    layout_users: dict[torch.Tensor, set[torch.Tensor]] = {}
    variable_extents: set[torch.Tensor] = set()
    dtype_users: dict[torch.UntypedStorage, set[torch.Tensor]] = {}
    variable_dtypes: set[torch.UntypedStorage] = set()
    moved: set[torch.Tensor] = set()
    moved_here: set[torch.Tensor] = set()
    selected: set[torch.Tensor] = set()
    changed_metadata: set[int] = set()
    changed_containers: set[CollectionType] = set()
    mutable_picks: dict[CollectionType, list[TypeInfo]] = {}
    captured_receivers: set[torch.Tensor] = set()
    nested_names: set[str] = set()
    host_uses_nested = False
    host_tensors = set(env.input_sources)
    pending_nodes: list[ast.AST] = []
    tensor_names = {
        name: arg
        for name, arg in host.params.arguments.items()
        if isinstance(arg, torch.Tensor)
    }
    torch_names = _torch_names(host)

    def changed(info: TypeInfo, *, structure_only: bool = False) -> bool:
        if isinstance(info, TensorType) and not structure_only:
            # Only a surviving fresh storage proves the tensor was made
            # after the last opaque call. A conditional copy (reshape)
            # may have no tracked storage fact for the call to invalidate.
            return (
                env.host_calls_opaque_code
                and not env.tensor_storage_is_compiler_allocated(info.fake_value)
            ) or not changed_metadata.isdisjoint(_metadata_owners(env, info.fake_value))
        if not isinstance(info, (SequenceType, DictType)):
            return False
        items = (
            info.element_types.values()
            if isinstance(info, DictType)
            else info.element_types
        )
        return info in changed_containers or any(
            changed(item, structure_only=structure_only) for item in items
        )

    def unaffected(names: set[str], nodes: list[ast.AST]) -> set[str]:
        # An opaque call can resize an input even if the example call
        # leaves its metadata alone and returns no tensor at all.
        if (
            not changed_metadata
            and not changed_containers
            and not env.host_calls_opaque_code
        ):
            return names
        return names - {
            node.id
            for node in nodes
            if isinstance(node, ast.Name)
            and node.id in names
            and isinstance(node, ExtendedAST)
            and node._type_info is not None
            and changed(node._type_info)
        }

    def remember_tensor(info: TypeInfo) -> None:
        if isinstance(info, TensorType):
            host_tensors.add(info.fake_value)
        elif isinstance(info, TensorAttributeType):
            host_tensors.add(info.tensor.fake_value)

    def tensors_so_far() -> set[torch.Tensor]:
        # tensor_to_origin names tensors visible at a grid. It can miss a
        # transient local and include allocations *after* a possible write.
        # Walk the prefix, including unpacked locals, only for a fallback.
        while pending_nodes:
            node = pending_nodes.pop()
            if isinstance(node, ast.FunctionDef):
                # Include locals used by a grid inside the helper.
                for stmt in node.body:
                    pending_nodes.extend(_host_nodes(stmt))
            if isinstance(node, ExtendedAST) and isinstance(
                node._type_info,
                (TensorType, TensorAttributeType, SequenceType, DictType),
            ):
                node._type_info.tree_map(remember_tensor)
        return host_tensors

    def inherit_dtype(value: torch.Tensor, sources: Iterable[torch.Tensor]) -> None:
        storage = value.untyped_storage()
        for source in sources:
            origin = source.untyped_storage()
            if origin != storage:
                dtype_users.setdefault(origin, set()).add(value)

    def mark_selected(
        info: TypeInfo, choices: Collection[torch.Tensor] | None = None
    ) -> None:
        # A selector can return an existing tensor, even inside a tuple.
        # Its identity at launch need not be the one seen by the trace.
        if isinstance(info, TensorAttributeType):
            info = info.tensor
        if isinstance(info, TensorType):
            value = info.fake_value
            selected.add(value)
            env.record_host_tensor_selection(value, choices)
            # A new_* call can inherit a selection's dtype without its layout.
            # Even candidates that agree now may inherit a changing dtype.
            if choices is None or any(t.dtype != value.dtype for t in choices):
                variable_dtypes.add(value.untyped_storage())
            else:
                inherit_dtype(value, choices)

    def move(tensor: torch.Tensor) -> None:
        if tensor not in moved_here:
            moved_here.add(tensor)
            changed_metadata.update(_metadata_owners(env, tensor))

    def move_all() -> None:
        for tensor in tensors_so_far():
            move(tensor)

    def mark_output(info: TypeInfo) -> None:
        if isinstance(info, TensorType):
            move(info.fake_value)
        elif isinstance(info, TensorAttributeType):
            move(info.tensor.fake_value)

    def unheld_test(test: ast.expr, names: set[str]) -> bool:
        # Both literals and collections can supply a truth value during
        # type propagation. Do not run __bool__ again here.
        return (
            isinstance(test, ExtendedAST)
            and isinstance(test._type_info, (LiteralType, CollectionType))
            and not _keyed_geometry(test, names, torch_names, views=True)
        )

    def check_branch_effects(branch: ast.If) -> None:
        # Only one arm was typed. A call in either can move a tensor in
        # place. A skipped arm can also save a method for a later call.
        for stmt in (*branch.body, *branch.orelse):
            for child in _host_nodes(stmt):
                if isinstance(child, (ast.Call, ast.AugAssign)) or (
                    isinstance(child, (ast.Attribute, ast.Subscript))
                    and isinstance(child.ctx, (ast.Store, ast.Del))
                ):
                    move_all()
                    return
                if (
                    isinstance(child, ast.Attribute)
                    and child.attr in _LAYOUT_MUTATIONS
                    and isinstance(child, ExtendedAST)
                    and child._type_info is None
                ):
                    # Use the tensor bound before the branch, even if the
                    # wrapper reassigns its name before calling the method.
                    if (
                        isinstance(child.value, ast.Name)
                        and child.value.id in tensor_names
                    ):
                        captured_receivers.add(tensor_names[child.value.id])
                    else:
                        captured_receivers.update(tensors_so_far())

    unheld_names: set[str] = set()
    # Dtypes, mode strings and explicitly specialized integer arguments
    # key by value. Check the original argument symbol, since arithmetic
    # that folds away a predicate can leave that same symbol behind.
    known = {
        name
        for name, arg in host.params.arguments.items()
        if _tensor_argument(arg)
        or type(arg) is torch.dtype
        or type(arg) is str
        or (isinstance(arg, torch.SymInt) and _symint_expr(arg) in env.specialized_vars)
        or (name in host.constexpr_args and _constant(arg))
    }
    # Which element an index picks is independent of the element's
    # geometry. A metadata write through a tuple does not change its slots.
    container_names = {
        name
        for name, arg in host.params.arguments.items()
        if type(arg) is dict or type(arg) is tuple or type(arg) is list
    }
    # A builtin passed as an argument is specialized on the callable.
    callee_names = {
        name
        for name, arg in host.params.arguments.items()
        if type(arg) is types.BuiltinFunctionType
    }

    def held_container(expr: ast.expr) -> bool:
        # A nested subscript or unpack can select inside any member.
        # Tensor leaves have separate checks for placement and geometry.
        if isinstance(expr, ast.Starred):
            # Unpacking changes the positions of all following items.
            # A range, for example, has a literal type, not a collection.
            if _collection(expr.value) is not None:
                return held_container(expr.value)
            return _keyed_geometry(expr.value, known, torch_names, views=True)
        info = _collection(expr)
        if info is None:
            return True
        if isinstance(expr, ast.Name):
            return expr.id in container_names and not (
                changed_containers and changed(info, structure_only=True)
            )
        if isinstance(expr, ast.Subscript):
            return held_container(expr.value) and held_index(expr.slice)
        if isinstance(expr, (ast.List, ast.Tuple)):
            return all(held_container(item) for item in expr.elts)
        if isinstance(expr, ast.Dict):
            return all(
                key is not None and held_index(key) for key in expr.keys
            ) and all(held_container(item) for item in expr.values)
        if isinstance(expr, ast.BinOp) and isinstance(expr.op, (ast.Add, ast.Mult)):
            # Concatenation depends on the operands' structure. Repetition
            # also depends on the scalar count, on either side.
            return all(
                held_container(arg) if _collection(arg) is not None else held_index(arg)
                for arg in (expr.left, expr.right)
            )
        return _keyed_geometry(expr, known, torch_names, views=True)

    def held_index(expr: ast.expr) -> bool:
        return _tensor(expr) is None and _keyed_geometry(
            expr, known, torch_names, views=True
        )

    def select_member(info: TypeInfo, source: ast.expr, *, fixed: bool) -> None:
        # A varying index into a fixed collection can pick any member.
        # Keep proofs against unrelated tensors. Even without a fixed
        # length, a native split returns only views of its input.
        items = _collection(source)
        choices: set[torch.Tensor] | None = None
        if fixed and items is not None and items.contents_exact:
            if _mutable_container(source) is not None:
                mutable_picks.setdefault(items, []).append(info)
            leaves: list[TypeInfo] = []
            items.tree_map(leaves.append)
            choices = {
                item.fake_value for item in leaves if isinstance(item, TensorType)
            }
        elif (
            isinstance(source, ast.Call)
            and _held_callee(source.func, callee_names, torch_names)
            and (op := _native_operation(source)) is not None
            and op[0]
            in {"chunk", "split", "split_with_sizes", "tensor_split", "unbind"}
        ):
            choices = _tensor_operands(source, layout_only=False)
        info.tree_map(lambda item: mark_selected(item, choices or None))

    # The generated wrapper imports helion itself. Its integer helpers
    # preserve a held extent (for example, K padded to a whole tile).
    # A module alias supplied by the caller need not be the same on reuse.
    if (
        "helion" not in host.params.arguments
        and "helion" in env.backend.library_imports
        and host.fn.__globals__.get("helion")
        is library_import_value("helion", env.backend.library_imports)
    ):
        known.add("helion")

    def straight_line(body: list[ast.stmt]) -> Iterator[ast.stmt]:
        # A constexpr flag can select a different order to unpack
        # dimensions in. Only the executed branch assigns the sizes.
        for stmt in body:
            if (
                isinstance(stmt, ast.If)
                and isinstance(stmt.test, ast.Name)
                and stmt.test.id in host.constexpr_args
                and stmt.test.id in known
                and isinstance(stmt.test, ExtendedAST)
                and isinstance(stmt.test._type_info, LiteralType)
                and type(stmt.test._type_info.value) is bool
            ):
                yield from straight_line(
                    stmt.body if stmt.test._type_info.value else stmt.orelse
                )
            else:
                yield stmt

    for statement in straight_line(host.body):
        nodes = list(_host_nodes(statement))
        if (
            unheld_names
            and isinstance(statement, ast.For)
            and isinstance(statement, ExtendedAST)
            and statement._loop_type is LoopType.GRID
        ):
            # Include the grid's reads of a name a skipped arm may
            # rebind. A local alias can keep its input's original name
            # in tensor_to_origin, and a later assignment can kill it.
            nodes.extend(
                use
                for stmt in statement.body
                for use in ast.walk(stmt)
                if isinstance(use, ast.Name)
                and isinstance(use.ctx, ast.Load)
                and use.id in unheld_names
            )
        writes = _written_names(nodes)
        for name in writes:
            tensor_names.pop(name, None)
        # A walrus, unlike the enclosing assignment, can bind a name
        # before a sibling expression reads it in the same statement.
        walrus = {
            node.target.id
            for node in nodes
            if isinstance(node, ast.NamedExpr) and isinstance(node.target, ast.Name)
        }
        torch_names.difference_update(walrus)
        if container_names:
            for node in nodes:
                if (
                    isinstance(node, ast.Subscript)
                    and isinstance(node.ctx, (ast.Store, ast.Del))
                    and (info := _mutable_container(node.value)) is not None
                ):
                    # Aliases of a local literal share its type object.
                    # Distinct argument containers can alias at launch,
                    # and a selection can write a different container.
                    if not info.origin.is_argument() and held_container(node.value):
                        changed_containers.add(info)
                        continue
                elif not (
                    isinstance(node, ast.AugAssign)
                    and isinstance(node.target, ast.Name)
                    and node.target.id in container_names
                ):
                    continue
                known.difference_update(container_names)
                container_names.clear()
                break
        reassigned = (
            walrus if isinstance(statement, (ast.Assign, ast.AnnAssign)) else writes
        )
        callee_names.difference_update(reassigned)
        container_names.difference_update(reassigned)
        # The condition of a top-level branch sees the names from
        # before the branch, even those its body reassigns or mutates.
        incoming = unaffected(known, nodes) - walrus
        known = (
            incoming
            if isinstance(statement, (ast.Assign, ast.AnnAssign))
            else incoming - writes
        )
        # A metadata write can be a no-op on the example. Forget the
        # receiver and its aliases before proving any expression in this
        # statement, including a slice that surrounds the call. One write
        # may unkey the arguments of another in the same statement.
        pending_nodes.extend(nodes)
        moved_here.clear()
        calls = []
        branches = []
        unheld_call = False
        for node in nodes:
            if (
                mutable_picks
                and isinstance(node, ast.Subscript)
                and isinstance(node.ctx, (ast.Store, ast.Del))
                and (container := _mutable_container(node.value)) is not None
            ):
                # Type propagation updates a list or dict's element types
                # in place. A later write can hide an earlier alternative
                # even though it cannot change the value already picked.
                for pick in mutable_picks.pop(container, ()):
                    pick.tree_map(mark_selected)
            elif isinstance(node, ast.FunctionDef):
                nested_names.add(node.name)
                if node.decorator_list:
                    # Applying the decorator is an implicit call. It can
                    # change even an argument reached through a closure.
                    move_all()
                    unheld_call = True
            elif isinstance(node, ast.Call):
                callee = (
                    node.func._type_info if isinstance(node.func, ExtendedAST) else None
                )
                if isinstance(callee, NestedFunctionType) or (
                    isinstance(callee, (CallableType, TensorAttributeType))
                    and not _held_callee(node.func, callee_names, torch_names)
                ):
                    # A global or a selected callable can return a view
                    # instead of a copy, or move an argument in place even
                    # when its result is discarded.
                    unheld_call = True
                    for tensor in _tensor_operands(node, layout_only=False):
                        move(tensor)
                    if isinstance(node, ExtendedAST) and node._type_info is not None:
                        # The callable can lack a layout proof even when
                        # typing resolved a fixed factory or already linked
                        # the result to the possible operands and receivers
                        # of a selected call. A later rebinding of this
                        # result still records its own storage choice.
                        result = _tensor(node)
                        if result is not None and node in env.tracked_host_calls:
                            selected.add(result)
                            # Typing proved the possible owners, but not
                            # the element type or the value of a fill.
                            variable_dtypes.add(result.untyped_storage())
                            env.forget_allocation_fill(result)
                            if (op := _native_operation(node)) is not None and (
                                op[0] in HOST_DTYPE_CASTS or op[0] == "type"
                            ):
                                # A lookup of a bound cast can also return
                                # its receiver instead of an allocation.
                                env.record_host_tensor_selection(
                                    result,
                                    _tensor_operands(node, layout_only=False) or None,
                                )
                        else:
                            node._type_info.tree_map(mark_selected)
                    continue
                # out= can resize even when the call returns a tuple or
                # the destination already has the right shape at bind.
                for output in _out_arguments(node):
                    output.tree_map(mark_output)
                if (value := _tensor(node)) is not None:
                    calls.append((node, value))
            elif (
                isinstance(node, ast.If)
                and isinstance(node, ExtendedAST)
                and node._type_info is not None
            ):
                branches.append(node)
            elif isinstance(node, (ast.DictComp, ast.ListComp, ast.GeneratorExp)):
                for target in _comprehension_writes(node, callee_names, torch_names):
                    target.tree_map(mark_output)
            elif (
                isinstance(node, ast.Attribute)
                and node.attr in _LAYOUT_MUTATIONS
                and (receiver := _tensor(node.value)) is not None
                and not any(
                    isinstance(call, ast.Call) and call.func is node for call in nodes
                )
            ):
                # A method taken as a value can be an alternative the
                # trace never selected, e.g. torch.empty vs x.resize_.
                captured_receivers.add(receiver)
        if nested_names and not host_uses_nested:
            # A skipped arm can save a helper for a later call without
            # leaving any type information. Count reads in host code only.
            host_uses_nested = any(
                isinstance(node, ast.Name)
                and isinstance(node.ctx, ast.Load)
                and node.id in nested_names
                for node in nodes
            )
        if unheld_call and host_uses_nested:
            # An unheld callee can select a nested function even when the
            # trace called an ordinary builtin. Its body can access any
            # live tensor, and has no separate annotations for each call.
            move_all()
        while True:
            known = unaffected(known, nodes)
            before = len(moved_here)
            # An untyped arm can save a method that is called later in
            # this same statement. A write can in turn unkey a nested test.
            if branches:
                test_inputs: dict[ast.AST, set[str]] = {statement: incoming}
                if isinstance(statement, ast.If) and writes:
                    test_inputs.update(
                        _nested_test_inputs(statement, unaffected(incoming, nodes))
                    )
                for branch in branches:
                    if unheld_test(branch.test, test_inputs.get(branch, known)):
                        if (
                            branch is statement
                            and len(writes) == 1
                            and not walrus
                            and _both_arms_allocate(branch, torch_names)
                        ):
                            # Both arms allocate, but only the traced
                            # arm tells us its dtype and initial contents.
                            for stmt in (*branch.body, *branch.orelse):
                                assert isinstance(stmt, ast.Assign)
                                if (output := _tensor(stmt.value)) is not None:
                                    env.forget_allocation_fill(output)
                                    variable_dtypes.add(output.untyped_storage())
                        else:
                            unheld_names.update(writes)
                        check_branch_effects(branch)
            if unheld_call:
                for receiver in captured_receivers:
                    move(receiver)
            for call, value in calls:
                # Even an already moved tensor can seed a dtype dependency.
                if _invalidates_layout(
                    call, value, known, torch_names, variable_extents, variable_dtypes
                ):
                    move(value)
            if len(moved_here) == before:
                break
        # A conditional expression can rebind a tensor read only
        # by the grid. Even a skipped arm can run on the next call.
        if walrus:
            for expr in nodes:
                if isinstance(expr, ast.Assert) and expr.msg is not None:
                    # The trace visits the message even on success.
                    tests, arms = None, [expr.msg]
                elif isinstance(
                    expr, (ast.ListComp, ast.SetComp, ast.DictComp, ast.GeneratorExp)
                ):
                    # A walrus in a comprehension writes the enclosing
                    # scope in Python but the inner one in the trace.
                    tests, arms = None, [expr]
                elif not isinstance(expr, ExtendedAST) or expr._type_info is None:
                    continue
                elif isinstance(expr, ast.IfExp):
                    tests, arms = [expr.test], [expr.body, expr.orelse]
                elif isinstance(expr, ast.BoolOp):
                    tests, arms = expr.values[:-1], expr.values[1:]
                elif isinstance(expr, ast.Compare):
                    # Type propagation visits every comparator in the
                    # current scope, even after a known false comparison.
                    # Python only guarantees execution of the first one.
                    tests, arms = None, expr.comparators[1:]
                else:
                    continue
                if tests is None or not all(
                    _keyed_truth(test, known, torch_names) for test in tests
                ):
                    unheld_names.update(
                        child.target.id
                        for arm in arms
                        for child in ast.walk(arm)
                        if isinstance(child, ast.NamedExpr)
                        and isinstance(child.target, ast.Name)
                    )
        for node in nodes:
            if not isinstance(node, ExtendedAST) or node._type_info is None:
                continue
            if isinstance(node, ast.IfExp) and unheld_test(node.test, known):
                left, right = _tensor(node.body), _tensor(node.orelse)
                if left is not None and right is not None:
                    mark_selected(node._type_info, (left, right))
                else:
                    node._type_info.tree_map(mark_selected)
            elif isinstance(node, ast.BoolOp) and not all(
                _keyed_truth(test, known, torch_names) for test in node.values[:-1]
            ):
                node._type_info.tree_map(mark_selected)
            elif isinstance(node, (ast.DictComp, ast.ListComp, ast.GeneratorExp)):
                # The nodes of a comprehension keep the last iteration's
                # types. No placement proof for its earlier allocations
                # can be recovered from those nodes.
                node._type_info.tree_map(mark_selected)
            elif (
                isinstance(node, ast.Assign)
                and any(isinstance(t, (ast.Tuple, ast.List)) for t in node.targets)
                and isinstance(node.value, ExtendedAST)
                and isinstance(node.value._type_info, SequenceType)
                and not held_container(node.value)
            ):
                # Unpacking makes the same selections as integer indexing.
                select_member(node.value._type_info, node.value, fixed=False)
            elif (
                isinstance(node, ast.Name)
                and node.id in unheld_names
                and isinstance(node.ctx, ast.Load)
            ):
                node._type_info.tree_map(mark_selected)
            elif isinstance(node, ast.Subscript) and _tensor(node.value) is None:
                # Even a literal key can name a different element if a
                # dict key or a sequence repetition count varies at launch.
                fixed = held_container(node.value)
                if not fixed or not held_index(node.slice):
                    select_member(node._type_info, node.value, fixed=fixed)
        if not moved_here.isdisjoint(selected):
            # An in-place call through an unkeyed selection can change an
            # owner the trace never selected. Invalidate its metadata before
            # recording a slice bound, even one assigned by this statement.
            move_all()
            known = unaffected(known, nodes)
        moved.update(moved_here)
        for node in nodes:
            if not isinstance(node, ast.expr) or (value := _tensor(node)) is None:
                continue
            base = _view_base(node, env, known, torch_names)
            if (
                base is not None
                and value is not base
                and value.untyped_storage() == base.untyped_storage()
            ):
                views[value] = base
                if (
                    isinstance(node, ast.Subscript)
                    and not env.settings.static_shapes
                    and not _keyed_geometry(node.slice, known, torch_names, views=True)
                ):
                    # A dynamic prefix stays at the start of the tensor,
                    # but can determine a later allocation's row stride.
                    variable_extents.add(value)
            elif isinstance(node, ast.Subscript):
                # Advanced indexing can copy the selected tensor.
                if (source := _tensor(node.value)) is not None:
                    inherit_dtype(value, (source,))
            elif isinstance(node, (ast.Call, ast.BinOp, ast.UnaryOp, ast.Compare)):
                allocated = env.tensor_storage_is_compiler_allocated(value)
                # A reshape can copy into a different storage without proving
                # freshness. Mutable picks can lose a candidate to a later write.
                track_dtype = bool(variable_dtypes or mutable_picks) and not (
                    isinstance(node, ast.Call) and _explicit_dtype(node)
                )
                if not allocated and not track_dtype:
                    continue
                inputs = _tensor_operands(node, layout_only=True)
                if all(t.untyped_storage() != value.untyped_storage() for t in inputs):
                    if allocated:
                        for source in inputs:
                            layout_users.setdefault(source, set()).add(value)
                    # A new_* receiver can supply just the dtype, even
                    # through a view. Keep its strides out of this proof.
                    if track_dtype:
                        inherit_dtype(value, _tensor_operands(node, layout_only=False))
        # Only a straight-line assignment establishes a new keyed name.
        if isinstance(statement, (ast.Assign, ast.AnnAssign)):
            # A walrus can also appear in a subscript on the left. Its
            # value does not come from the right-hand side.
            assigned = writes - walrus
            unheld_names.difference_update(assigned)
            rhs = statement.value
            simple = (
                all(isinstance(t, ast.Name) for t in statement.targets)
                if isinstance(statement, ast.Assign)
                else isinstance(statement.target, ast.Name)
            )
            if simple and rhs is not None and (tensor := _tensor(rhs)) is not None:
                tensor_names.update(dict.fromkeys(assigned, tensor))
            if (
                simple
                and isinstance(rhs, ExtendedAST)
                and isinstance(rhs._type_info, (CallableType, TensorAttributeType))
                and _held_callee(rhs, callee_names, torch_names)
            ):
                callee_names.update(assigned)
            else:
                callee_names.difference_update(writes)
            if rhs is not None and _collection(rhs) is not None and held_container(rhs):
                container_names.update(assigned)
            else:
                container_names.difference_update(writes)
            if rhs is not None and _keyed_geometry(
                rhs, known, torch_names, views=True, container=simple
            ):
                known.update(assigned)
                if (
                    not simple
                    and isinstance(statement, ast.Assign)
                    and isinstance(info := _collection(rhs), SequenceType)
                ):
                    for target in statement.targets:
                        known.difference_update(
                            _unpacked_keys(target, info.element_types)
                        )
            else:
                known.difference_update(writes)
        torch_names.difference_update(writes)
    if variable_dtypes:
        # A typed join has its own fake storage. Both arms agreed at bind,
        # but either can inherit a different dtype on reuse. Include joins
        # seen only by a grid as well as intermediate host expressions.
        for tensor in tensors_so_far().union(host.tensor_to_origin):
            if owners := env.tensor_layout_alternatives(tensor):
                inherit_dtype(tensor, owners)
    pending_dtypes = list(variable_dtypes)
    while pending_dtypes:
        for result in dtype_users.pop(pending_dtypes.pop(), ()):
            moved.add(result)
            storage = result.untyped_storage()
            if storage not in variable_dtypes:
                variable_dtypes.add(storage)
                pending_dtypes.append(storage)
    cute_env_state(env).variable_dtype_storages = frozenset(variable_dtypes)
    env.record_host_tensor_placements(views, moved | selected)
    # A fresh base alone cannot prove the traced strides. If a copy
    # reads an unplaced tensor, follow its layout through further copies
    # and views, including chains nested in one expression.
    pending = [t for t in layout_users if not env.tensor_placement_is_known(t)]
    # A leading extent can vary without moving this tensor's rows, but
    # a later allocation can use that extent in any dimension. Follow
    # it through views even when their own strides remained valid.
    cute_env_state(env).variable_extents = frozenset(variable_extents)
    pending.extend(variable_extents)
    if pending:
        for view, base in views.items():
            layout_users.setdefault(base, set()).add(view)
        while pending:
            source = pending.pop()
            for result in layout_users.pop(source, ()):
                if result not in moved:
                    moved.add(result)
                    pending.append(result)
        env.record_host_tensor_placements(views, moved | selected)


def _same_data_pointer(value: torch.Tensor, base: torch.Tensor) -> bool:
    return bool(
        value.dtype == base.dtype
        and value.untyped_storage()._cdata == base.untyped_storage()._cdata
        and type(value.storage_offset()) is int
        and type(base.storage_offset()) is int
        and value.storage_offset() == base.storage_offset()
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
    ``math.*`` scalar calls in ``_PURE_HOST_CALLS``, and padded copies, where
    the loops are plain) or to shift it by a static relative slice offset
    (``ast.Subscript`` without tensor indices)
    are followed; the callers check the alignment of that relative offset
    (``input_view_copy_facts`` requires 16 bytes). An unknown call, an
    earlier host loop, or the absence of a top-level grid leaves the prefix
    unproved. A shape-specialized grid also needs the prefix to read only
    keyed tensor metadata.
    ``x.T`` is followed as ``x.t()`` is, where its placement is known.
    Reading it has no effect, so one that cannot be followed declines
    nothing. ``torch.t(x)`` and
    ``torch.transpose(x, d0, d1)`` are followed as the methods they spell.
    That is the default mode: under ``require_keyed_geometry`` a prefix
    with one of these three spellings is declined (``_keyed_geometry``).
    """
    result: dict[torch.Tensor, torch.Tensor] = {}
    host = HostFunction.current()
    torch_names = _torch_names(host) if require_keyed_geometry else set()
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
                # record_view_placements checked the slice bounds and the
                # path to the base. Here we also need a concrete displacement
                # in the same element type for the copy's alignment check.
                value = node._type_info.proxy()
                base = node.value._type_info.proxy()
                if (
                    not CompileEnvironment.current().tensor_placement_is_known(value)
                    or value.dtype != base.dtype
                    or value.untyped_storage()._cdata != base.untyped_storage()._cdata
                    or type(value.storage_offset()) is not int
                    or type(base.storage_offset()) is not int
                    or value.storage_offset() < base.storage_offset()
                ):
                    continue
                if value is not base:
                    result[value] = base
                continue
            if (
                isinstance(node, ast.Attribute)
                and node.attr == "T"
                and isinstance(node, ExtendedAST)
                and isinstance(node._type_info, TensorType)
                and isinstance(node.value, ExtendedAST)
                and isinstance(node.value._type_info, TensorType)
            ):
                value, base = node._type_info.proxy(), node.value._type_info.proxy()
                if (
                    value is not base
                    and CompileEnvironment.current().tensor_placement_is_known(value)
                    and _same_data_pointer(value, base)
                ):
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
            if isinstance(callee, CallableType) and (
                any(callee.value is fn for fn in _PURE_HOST_CALLS)
                # The copy of an operand with padded rows (``stage_aligned_operands``)
                or callee.value is torch.constant_pad_nd
                and CompileEnvironment.current().config_spec.tcgen05.plain_loops
            ):
                continue
            if isinstance(callee, CallableType):
                operand = node.args[0] if node.args else None
                if (
                    not any(callee.value is view for view in _VIEW_FUNCTIONS)
                    or not isinstance(operand, ExtendedAST)
                    or not isinstance(operand._type_info, TensorType)
                ):
                    return None
                base = operand._type_info.proxy()
            elif isinstance(callee, TensorAttributeType):
                method = callee.attr()
                if method in _METADATA:
                    continue
                if method not in _VIEWS:
                    return None
                base = callee.tensor.proxy()
            else:
                return None
            if not isinstance(node._type_info, TensorType):
                return None
            value = node._type_info.proxy()
            if not CompileEnvironment.current().tensor_placement_is_known(value):
                continue
            if not _same_data_pointer(value, base):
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
