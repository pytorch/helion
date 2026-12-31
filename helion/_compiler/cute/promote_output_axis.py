"""Promote a partitioned device-loop axis into the CuTe launch grid.

The remaining device-loop axes retain their original order. In particular, a
gathered row axis stays serial: this transformation does not assume that its
indices are unique. Every write, and every load from a written allocation, must
use either the promoted tile, or its first element, as one exact subscript
position of a contiguous tensor view (with every later position provably in
range, see ``_partition_position``), or a proved disjoint column residue in
flattened storage; and all of them have it at the same position of an
allocation. The implementation only writes fresh host allocations, so input
aliasing cannot invalidate that partition proof on a later bound-kernel call.
"""

from __future__ import annotations

import ast
import dataclasses
import math
import operator
from typing import TYPE_CHECKING
from typing import cast

import torch

from ...autotuner import config_fragment
from ...autotuner.config_fragment import ConfigSpecFragment
from ...autotuner.config_spec import L2GroupingSpec
from ...autotuner.config_spec import LoopOrderSpec
from ...language import _tracing_ops
from ...language import creation_ops
from ...language import matmul_ops
from ...language import memory_ops
from ...language import tile_ops
from ...language import view_ops
from ...language.barrier import barrier
from ...language.constexpr import ConstExpr
from ...language.constexpr import specialize
from ...language.tunable_ops import register_block_size
from ...language.tunable_ops import register_tunable
from ..ast_extension import ExtendedAST
from ..ast_extension import LoopType
from ..ast_extension import create
from ..compile_environment import CompileEnvironment
from ..device_ir import ForLoopGraphInfo
from ..device_ir import RootGraphInfo
from ..device_ir import control_flow_parent_entries
from ..indexing_strategy import block_scalar_origin
from ..indexing_strategy import is_tile_subscript
from ..indexing_strategy import subscript_tile_info
from ..inductor_lowering import codegen_call_with_graph
from ..tile_dependency import TaskAxis
from ..type_info import CallableType
from ..type_info import ConfigFragmentType
from ..type_info import GridIndexType
from ..type_info import IterType
from ..type_info import LiteralType
from ..type_info import NumericType
from ..type_info import SequenceType
from ..type_info import SymIntType
from ..type_info import TensorAttributeType
from ..type_info import TensorType
from ..type_info import TileIndexType
from ..variable_origin import GlobalOrigin
from ..variable_origin import NameOrigin
from ..variable_origin import TileBeginOrigin
from .flat_index_partition import is_flat_column_partition

if TYPE_CHECKING:
    from collections.abc import Callable
    from collections.abc import Sequence

    from ...autotuner.block_id_sequence import BlockIdSequence
    from ..device_function import DeviceFunction
    from ..device_ir import DeviceIR
    from ..device_ir import GraphInfo
    from ..host_function import HostFunction
    from ..inductor_lowering import CodegenState
    from ..type_info import TypeInfo


_FRESH_FACTORIES = frozenset(
    (
        torch.empty,
        torch.empty_like,
        torch.zeros,
        torch.zeros_like,
        torch.ones,
        torch.ones_like,
        torch.full,
        torch.full_like,
    )
)
# Factories whose result is likewise fresh storage but which the AST consumers
# of ``_FRESH_FACTORIES`` (fan-out and fission allocation statements) do not
# model: ``torch.empty_strided`` names its own layout, and the ``Tensor.new_*``
# methods allocate like the ``torch.*`` factories with the receiver supplying
# only dtype/device defaults (``register_tensor_factory_layout`` records them
# the same way).  Freshness is about storage; the layout proofs read the
# result's strides and storage offset themselves.
# ``torch.constant_pad_nd`` always allocates its padded result (the CuTe
# ``stage_aligned_operands`` pass relays unaligned matmul operands through it).
_FRESH_STRIDED_FACTORIES = frozenset((torch.empty_strided, torch.constant_pad_nd))
_FRESH_TENSOR_METHODS = frozenset({"new_empty", "new_zeros", "new_ones", "new_full"})
_READ_ONLY_HOST_CALLS = _FRESH_FACTORIES | frozenset(
    (
        *_FRESH_STRIDED_FACTORIES,
        torch.as_strided,
        torch.detach,
        torch.flatten,
        torch.permute,
        torch.promote_types,
        torch.reshape,
        torch.squeeze,
        torch.t,
        torch.transpose,
        torch.unsqueeze,
        len,
        slice,
    )
)
_READ_ONLY_TENSOR_METHODS = (
    frozenset(
        {
            "as_strided",
            "detach",
            "dim",
            "element_size",
            "expand",
            "flatten",
            "is_contiguous",
            "ndimension",
            "numel",
            "permute",
            "reshape",
            "size",
            "squeeze",
            "stride",
            "t",
            "transpose",
            "unsqueeze",
            "view",
        }
    )
    | _FRESH_TENSOR_METHODS
)
_PURE_CALLS = frozenset(
    (
        _tracing_ops._host_tensor,
        _tracing_ops._get_symnode,
        _tracing_ops._new_var,
        _tracing_ops._phi,
        _tracing_ops._for_loop,
        _tracing_ops._for_loop_step,
        _tracing_ops._if,
        _tracing_ops._mask_to,
        creation_ops.full,
        view_ops.subscript,
        # A contraction of its operands into a fresh register value: no
        # memory access, no state, deterministic.
        matmul_ops.dot,
        matmul_ops.dot_scaled,
        tile_ops.tile_index,
        tile_ops.tile_begin,
        tile_ops.tile_end,
        tile_ops.tile_id,
        operator.getitem,
        operator.add,
        operator.sub,
        operator.mul,
        operator.floordiv,
        operator.mod,
        operator.eq,
        operator.ne,
        operator.lt,
        operator.le,
        operator.gt,
        operator.ge,
    )
)


def _empty_output(graph: torch.fx.Graph) -> bool:
    output = next(iter(graph.find_nodes(op="output")))
    return output.args[0] is None or output.args[0] == [] or output.args[0] == ()


def _shape_metadata(value: object) -> bool:
    if type(value) in (int, bool, torch.SymInt):
        return True
    if type(value) in (tuple, list, torch.Size):
        return all(
            _shape_metadata(item)
            for item in cast("tuple[object, ...] | list[object]", value)
        )
    return False


def _read_only_host_dsl(call: ast.Call, callee: CallableType) -> bool:
    # These exact DSL APIs wrap or specialize integer metadata or register a
    # tile size; they do not mutate tensor storage. Opaque containers and tensor
    # arguments are outside this proof. Nested calls are checked independently.
    return any(
        callee.value is function
        for function in (ConstExpr, specialize, register_block_size)
    ) and all(
        isinstance(argument, ExtendedAST)
        and (metadata_type := argument._type_info) is not None
        and _shape_metadata(metadata_type.proxy())
        for argument in (*call.args, *(keyword.value for keyword in call.keywords))
    )


def integer_metadata_callables() -> tuple[object, ...]:
    """Host helpers whose integer result is a pure function of their arguments.

    ``hl.register_tunable`` / ``hl.register_block_size`` read the config and
    the ``helion.cdiv`` / power-of-two helpers derive tile extents from it;
    none of them touch tensor storage, so a proof that re-executes the host
    prelude per launch (ordered phases) or ignores it (freshness) may admit
    them. Autotuner fragment constructors are admitted for the tunable's
    fragment argument.
    """
    from ... import cdiv
    from ... import next_power_of_2
    from ..._utils import prev_power_of_2

    return (
        min,
        max,
        abs,
        cdiv,
        next_power_of_2,
        prev_power_of_2,
        register_tunable,
        register_block_size,
    )


_PURE_FRAGMENT_CONSTRUCTORS = tuple(
    value
    for value in vars(config_fragment).values()
    if isinstance(value, type)
    and issubclass(value, ConfigSpecFragment)
    and value.__module__ == config_fragment.__name__
)


def _integer_metadata_sequence(info: TypeInfo | None) -> bool:
    """Exact built-in sequences cannot hide overloaded iteration or values."""
    return (
        isinstance(info, SequenceType)
        and info.python_type in (tuple, list)
        and info.contents_exact
        and all(
            isinstance(item, SymIntType)
            or isinstance(item, LiteralType)
            and type(item.value) in (int, str)
            or _integer_metadata_sequence(item)
            for item in info.element_types
        )
    )


def _integer_metadata_call(call: ast.Call, callee: CallableType) -> bool:

    function = callee.value
    fragment_constructor = any(
        function is constructor for constructor in _PURE_FRAGMENT_CONSTRUCTORS
    )
    if not (
        any(function is candidate for candidate in integer_metadata_callables())
        or fragment_constructor
    ):
        return False
    return (
        not call.keywords
        and bool(call.args)
        and all(
            isinstance(arg, ExtendedAST)
            and (
                isinstance(arg._type_info, (SymIntType, ConfigFragmentType))
                or isinstance(arg._type_info, LiteralType)
                and type(arg._type_info.value) in (int, str)
                or fragment_constructor
                and _integer_metadata_sequence(arg._type_info)
            )
            for arg in call.args
        )
    )


_PURE_SCALAR_BUILTINS = frozenset((float, int, bool, abs, round))
_PURE_SCALAR_MODULE_FUNCTIONS = frozenset(
    value
    for name, value in vars(math).items()
    if callable(value) and not name.startswith("_")
)


def _pure_scalar_call(call: ast.Call, callee: CallableType) -> bool:
    """A numeric builtin or ``math`` function over numeric arguments.

    ``sm_scale = 1.0 / math.sqrt(float(head_dim))`` computes a host scalar
    from shape metadata; neither call can reach tensor storage. Arguments
    must be numbers (literals, symbolic ints/floats): a tensor argument would
    be an implicit ``.item()`` and is outside this proof.
    """
    from ..type_info import LiteralType
    from ..type_info import NumericType

    function = callee.value
    if not (
        any(function is builtin for builtin in _PURE_SCALAR_BUILTINS)
        or any(function is candidate for candidate in _PURE_SCALAR_MODULE_FUNCTIONS)
    ):
        return False
    return all(
        isinstance(argument, ExtendedAST)
        and (
            isinstance(argument._type_info, NumericType)
            or isinstance(argument._type_info, LiteralType)
            and type(argument._type_info.value) in (int, float, bool)
        )
        for argument in (*call.args, *(keyword.value for keyword in call.keywords))
    )


def read_only_host(
    host: HostFunction,
    *,
    integer_metadata_calls: bool = False,
    allow_barrier: bool = False,
) -> list[list[ast.AST]] | None:
    """The expressions of each host-side statement, if every one of them leaves
    all tensors as they are: their elements, their layouts and their storages.
    None where a call or a write may not.

    Check statements between and after grids too: the retained metadata is
    shared with those later operations, and packet lowering uses this proof
    for every device graph. Only verified GRID bodies execute on the device;
    their iterator arguments still run on the host.
    """
    statements: list[list[ast.AST]] = []
    for statement in host.body:
        if isinstance(statement, ast.For):
            if (
                not isinstance(statement, ExtendedAST)
                or statement._loop_type is not LoopType.GRID
                or not isinstance(statement.iter, ast.Call)
            ):
                return None
            # Type propagation proves this outer call is a device-loop API.
            # Its children may still contain arbitrary host calls.
            expressions = list(ast.walk(statement.iter))[1:]
        elif isinstance(
            statement, (ast.Assign, ast.AnnAssign, ast.Expr, ast.Assert, ast.Return)
        ):
            expressions = list(ast.walk(statement))
        else:
            return None
        if any(
            isinstance(node, (ast.Attribute, ast.Subscript))
            and isinstance(node.ctx, (ast.Store, ast.Del))
            or isinstance(node, (ast.NamedExpr, ast.Lambda))
            for node in expressions
        ):
            return None
        for call in expressions:
            if not isinstance(call, ast.Call):
                continue
            if not isinstance(call.func, ExtendedAST) or any(
                keyword.arg in (None, "out") for keyword in call.keywords
            ):
                return None
            callee = call.func._type_info
            if not (
                isinstance(callee, CallableType)
                and (
                    any(callee.value is function for function in _READ_ONLY_HOST_CALLS)
                    or _read_only_host_dsl(call, callee)
                    or _pure_scalar_call(call, callee)
                    or integer_metadata_calls
                    and _integer_metadata_call(call, callee)
                    or allow_barrier
                    and callee.value is barrier
                    and not call.args
                    and not call.keywords
                )
                or isinstance(callee, TensorAttributeType)
                and callee.attr() in _READ_ONLY_TENSOR_METHODS
            ):
                return None
        statements.append(expressions)
    return statements


def _made_tensors(host: HostFunction) -> list[torch.Tensor] | None:
    """The tensors that the wrapper makes, if it has root loops, names for sizes and for
    such tensors and a ``return``, and nothing else, as in ::

        n, m = x.shape
        out = torch.empty([n, m + 1], dtype=x.dtype, device=x.device)
        rows = y[:64].view(8, 8)
        for i in hl.tile(n * m // 2, block_size=hl.register_block_size(8)):
            ...
        return out

    Then every launch has the tensors of its call as they came, and the others with the
    layout and the type of the trace.  This lists what may stand there and not what may
    not, as the trace knows only what its own call did: ``limits.fn(x)`` or
    ``(x.view, x.resize_)[limits.which](shape)`` can change the strides of ``x`` ahead of
    a later launch."""
    static_shapes = CompileEnvironment.current().settings.static_shapes
    # (Any other name is the module's, and each call reads it anew.)
    names = set(host.params.arguments)
    # The names of what ``is_held`` lets through.
    held = set(host.constexpr_args)
    made: list[torch.Tensor] = []

    def is_of_library(node: ast.AST, library: str, *attributes: str) -> bool:
        return (
            isinstance(node, ast.Attribute)
            and node.attr in attributes
            and isinstance(node.value, ast.Name)
            and (module := _type_of(node.value)) is not None
            and isinstance(module.origin, GlobalOrigin)
            and module.origin.name == library
        )

    def is_hl(function: ast.AST, *attributes: str) -> bool:
        return is_of_library(function, "hl", *attributes)

    def is_tensor(node: ast.AST) -> bool:
        if isinstance(node, ast.Name):
            return node.id in names and isinstance(_type_of(node), TensorType)
        return is_view(node)

    def is_view(node: ast.AST | None) -> bool:
        # (With static shapes the key holds the strides that the view gets.)
        if isinstance(node, ast.Subscript):
            return (
                static_shapes
                and is_tensor(node.value)
                and isinstance(node.slice, ast.Slice)
                and is_literal(node.slice)
            )
        return (
            static_shapes
            and isinstance(node, ast.Call)
            and is_of_tensor(node.func, "view")
            and all(map(is_held, _values(node)))
        )

    def is_of_tensor(node: ast.AST, *attributes: str) -> bool:
        return (
            isinstance(node, ast.Attribute)
            and node.attr in attributes
            and is_tensor(node.value)
        )

    def is_fragment(node: ast.AST) -> bool:
        return (
            isinstance(node, ast.Call)
            and isinstance(callee := _type_of(node.func), CallableType)
            and any(callee.value is value for value in _PURE_FRAGMENT_CONSTRUCTORS)
            and all(map(is_size, _values(node)))
        )

    def holds_sizes(info: TypeInfo | None) -> bool:
        if isinstance(info, SequenceType):
            return all(map(holds_sizes, info.element_types))
        return isinstance(info, (NumericType, LiteralType))

    def is_size(node: ast.AST | None) -> bool:
        if isinstance(node, ast.Call):
            # (No launch makes the calls to ``hl``: the generated wrapper has the value of
            # the config or of the trace in their place.)
            if is_hl(node.func, "register_tunable"):
                return all(is_size(v) or is_fragment(v) for v in _values(node))
            return (
                is_hl(node.func, "barrier", "register_block_size", "specialize")
                or is_of_library(node.func, "helion", "cdiv", "next_power_of_2")
                or is_of_tensor(node.func, *_SIZE_METHODS)
            ) and all(map(is_size, _values(node)))
        if isinstance(node, ast.Attribute):
            return is_of_tensor(node, "device", "dtype", "ndim", "shape")
        if isinstance(node, ast.Name):
            return node.id in names and holds_sizes(_type_of(node))
        return isinstance(node, _SIZE_EXPRESSIONS) and all(
            is_size(part)
            for part in ast.iter_child_nodes(node)
            if isinstance(part, ast.expr)
        )

    def is_held(node: ast.AST | None) -> bool:
        """Whether the key of the binding holds a size: literals, constexprs, sizes of
        tensors, and sums, products and quotients of them.  Of a number ``n`` it holds the
        type.  The trace has 64 for ``64 + (n > 64)``, and also for ``n + 48`` once any
        statement has found that ``n == 16``, and a call with ``n = 65`` runs the same
        code.  With dynamic shapes the trace has 64 for these at 64 columns, too, and a
        call with 72 columns has 65::

            63 + helion.next_power_of_2(n=x.size(1) // 36)
            ((65,) * (x.size(1) // 36) + (64,))[1]
        """
        if node is None or not is_size(node):
            return False
        if isinstance(node, ast.Name):
            return node.id in held
        if isinstance(node, ast.Call):
            if is_of_tensor(node.func, "dim", "element_size", "numel", "size"):
                return all(map(is_literal, _values(node)))
            return (
                is_hl(node.func, "specialize")
                or static_shapes
                and is_of_library(node.func, "helion", "cdiv", "next_power_of_2")
            ) and all(map(is_held, _values(node)))
        if isinstance(node, ast.Subscript):
            return is_held(node.value) and is_literal(node.slice)
        parts = [n for n in ast.iter_child_nodes(node) if isinstance(n, ast.expr)]
        if isinstance(node, (ast.BinOp, ast.UnaryOp)):
            return isinstance(node.op, _HELD_OPERATORS) and all(
                is_held(part) and not isinstance(_type_of(part), SequenceType)
                for part in parts
            )
        return isinstance(node, ast.Attribute) or (
            isinstance(node, (ast.Constant, ast.List, ast.Starred, ast.Tuple))
            and all(map(is_held, parts))
        )

    def is_literal(node: ast.AST) -> bool:
        # ``1``, ``-1`` or ``:-1``
        return all(
            isinstance(part, (ast.Constant, ast.Slice, ast.UnaryOp, ast.USub))
            for part in ast.walk(node)
        )

    def is_new_tensor(node: ast.AST | None) -> bool:
        if not isinstance(node, ast.Call):
            return False
        sizes = node.args
        # (The trace of a kernel with dynamic shapes has other strides for
        # ``torch.zeros_like(x)`` than a later call where a dim of ``x`` is expanded.)
        like = ("empty_like", "zeros_like", "ones_like", "full_like")
        if is_of_library(node.func, "torch", *like[: 4 if static_shapes else 1]):
            if not sizes or not is_tensor(sizes[0]):
                return False
            sizes = sizes[1:]
        elif is_of_library(node.func, "torch", "empty", "zeros", "ones", "full"):
            # (Without one it is torch.get_default_dtype(), which the key of code for a
            # standalone file does not hold.)
            if all(keyword.arg != "dtype" for keyword in node.keywords):
                return False
        elif not is_of_tensor(node.func, *_FRESH_TENSOR_METHODS):
            return False
        return all(map(is_held, sizes)) and all(
            is_dtype(keyword.value)
            if keyword.arg == "dtype"
            else is_held(keyword.value)
            for keyword in node.keywords
        )

    def is_dtype(node: ast.AST) -> bool:
        return is_of_tensor(node, "dtype") or (
            isinstance(node, ast.Attribute)
            and is_of_library(node, "torch", node.attr)
            and isinstance(getattr(torch, node.attr, None), torch.dtype)
        )

    for statement in host.body:
        values: Sequence[ast.expr | None] = ()
        named: Sequence[ast.expr] = ()
        if isinstance(statement, ast.For):
            loop = statement.iter
            if not isinstance(loop, ast.Call) or not is_hl(loop.func, "tile", "grid"):
                return None
            values = _values(loop)
        elif isinstance(statement, (ast.Assign, ast.AnnAssign)):
            value = statement.value
            values = value.elts if isinstance(value, ast.Tuple) else [value]
            named = (
                statement.targets
                if isinstance(statement, ast.Assign)
                else [statement.target]
            )
        elif isinstance(statement, ast.Expr):
            values = [statement.value]
        elif isinstance(statement, ast.Assert):
            # (The trace reads the message, too.)
            values = [v for v in (statement.test, statement.msg) if v is not None]
        elif isinstance(statement, ast.Return):
            # (The trace runs it ahead of the proofs, which would read the strides that
            # ``return x.resize_(shape)`` leaves.)
            named = () if statement.value is None else [statement.value]
        else:
            return None
        tensors = [v for v in values if named and (is_new_tensor(v) or is_view(v))]
        parts = [part for node in named for part in ast.walk(node)]
        if not all(value in tensors or is_size(value) for value in values) or not all(
            isinstance(part, (ast.Name, ast.Tuple, ast.Constant, ast.expr_context))
            for part in parts
        ):
            return None
        made.extend(cast("TensorType", _type_of(v)).proxy() for v in tensors if v)
        written = {part.id for part in parts if isinstance(part, ast.Name)}
        names |= written
        if all(value in tensors or is_held(value) for value in values):
            held |= written
        else:
            held -= written
    return made


_SIZE_METHODS = ("dim", "element_size", "is_contiguous", "numel", "size", "stride")
_SIZE_EXPRESSIONS = (
    *(ast.Constant, ast.Tuple, ast.List, ast.Starred, ast.Subscript, ast.Slice),
    *(ast.BinOp, ast.UnaryOp, ast.Compare, ast.BoolOp),
    *(ast.JoinedStr, ast.FormattedValue),
)
_HELD_OPERATORS = (ast.Add, ast.Sub, ast.Mult, ast.FloorDiv, ast.Mod, ast.USub)


def _values(call: ast.Call) -> list[ast.expr]:
    return [*call.args, *(keyword.value for keyword in call.keywords)]


def _type_of(node: ast.AST) -> TypeInfo | None:
    return node._type_info if isinstance(node, ExtendedAST) else None


def traced_tensor_test() -> Callable[[torch.Tensor], bool]:
    """A test of whether every launch has a tensor with the layout and the type of the
    trace: an argument of the wrapper, as it came, or a tensor that the wrapper makes by
    sizes of its arguments.  The key of the binding holds the type of an argument, and as
    much of its strides and of its alignment as the proof of a packet reads.  It holds
    nothing of ``out``, ``rows`` and ``x`` here, where the wrapper reads ``limits`` anew
    at each call and the trace has what it read as literals::

        out = torch.empty(n, dtype=limits.dtype)
        rows = torch.empty((8, max(limits.n, 64)))
        x = pair[limits.which]

    No tensor passes in code of an unversioned AOT bundle, which launches it for inputs
    at any address, nor in the code of a stage of such a bundle's kernel
    (``lane_memory_order.unversioned_aot_holds_the_code``)."""
    from ..host_function import HostFunction
    from .lane_memory_order import unversioned_aot_holds_the_code

    env, host = CompileEnvironment.current(), HostFunction.current()
    made = None if unversioned_aot_holds_the_code(env) else _made_tensors(host)

    def is_traced(tensor: torch.Tensor) -> bool:
        if made is None:
            return False
        if any(tensor is other for other in made):
            return env.traced_strides_hold(tensor)
        # (The launch passes an argument by the name of its origin.)
        origin = host.tensor_to_origin.get(tensor)
        return (
            isinstance(origin, NameOrigin)
            and host.params.arguments.get(origin.name) is tensor
        )

    return is_traced


def launches_traced_tensors(device_function: DeviceFunction) -> bool:
    """Whether each tensor of ``device_function`` passes ``traced_tensor_test``."""
    from ..device_function import TensorArg

    return all(
        map(
            traced_tensor_test(),
            (
                argument.fake_value
                for argument in device_function.arguments
                if isinstance(argument, TensorArg)
            ),
        )
    )


def host_changes_no_tensor_in_place(host: HostFunction) -> bool:
    """Whether the host code is proven to leave every tensor's storage,
    shape and strides as they were when the kernel was bound.

    The trace gives each parameter a tensor of its own, so what host code
    does to one name it does not show on another name of the same tensor
    (``scratch.set_(fresh)`` with ``scratch`` the operand ``a``;
    KNOWN_GAPS.md, static-layout-outlives-an-in-place-change-under-another-
    name). A lowering that addresses an operand by the layout of its
    binding asks this before it takes a kernel it did not take before:
    every host statement is one ``read_only_host`` reads
    through, none of whose calls writes a tensor, in place or otherwise.

    The lists name what torch's own functions and methods do, here as in
    ``_fresh_tensors``: a tensor subclass that overrides a listed method,
    or answers a listed function through ``__torch_function__``, can do
    anything behind the name, and no walk over the statements sees it.
    """
    return read_only_host(host) is not None


def traced_base_test(env: CompileEnvironment) -> Callable[[torch.Tensor], bool]:
    """A test of whether every launch has a tensor at the residue that the trace has it
    at: an argument of the wrapper or an allocation of its own, in a wrapper that does
    no more than read tensors.  Any other wrapper may place its tensors by numbers that
    a trace with static shapes takes from its stand-ins."""
    from ..host_function import HostFunction

    only_reads = read_only_host(
        HostFunction.current(), integer_metadata_calls=True, allow_barrier=True
    )
    return lambda tensor: (
        only_reads is not None
        and (
            env.tensor_input_source(tensor) is not None
            or env.allocation_is_non_overlapping(tensor)
        )
    )


def view_base_test() -> Callable[[torch.Tensor], bool]:
    """A test of whether a tensor starts where an argument of the wrapper or an allocation
    of its own starts, in every launch, asked with the host function current.  The wrapper
    may view them, ``x.view(-1)`` or ``out.t()``, and does no more than that and read them.
    It takes no part of a tensor (``x[3:]``) and places none (``x.as_strided(...)``): a
    trace with static shapes has such a place from its stand-ins."""
    from ..host_function import HostFunction

    env = CompileEnvironment.current()
    host = HostFunction.current()
    statements = read_only_host(host, integer_metadata_calls=True, allow_barrier=True)

    def moves(node: ast.AST) -> bool:
        if isinstance(node, ast.Subscript):
            base = node.value
            return not isinstance(base, ExtendedAST) or isinstance(
                base._type_info, TensorType
            )
        if not isinstance(node, ast.Call):
            return False
        assert isinstance(node.func, ExtendedAST)
        callee = node.func._type_info
        return (
            isinstance(callee, TensorAttributeType)
            and callee.attr() == "as_strided"
            or isinstance(callee, CallableType)
            and callee.value is torch.as_strided
        )

    if statements is None or any(moves(node) for part in statements for node in part):
        return lambda tensor: False
    fresh = _fresh_tensors(host, integer_metadata_calls=True, allow_barrier=True)
    return lambda tensor: (
        tensor in fresh
        or env.tensor_input_source(tensor) is not None
        or env.tensor_alignment_owner(tensor) is not None
    )


def _fresh_tensors(
    host: HostFunction,
    *,
    integer_metadata_calls: bool = False,
    allow_barrier: bool = False,
) -> set[torch.Tensor]:
    """Prove that factory storage survives all host-side operations.

    Fresh storage comes from the ``torch.*`` factories, ``torch.empty_strided``,
    ``torch.constant_pad_nd`` (the operand staging copy) and the
    ``Tensor.new_*`` methods.  Host tracing can mutate the same
    FakeTensor retained by an allocation's type metadata. After
    ``out.set_(input)``, even that allocation node then names input storage.
    Unknown calls or host writes therefore invalidate the entire proof
    (``read_only_host``); a factory's current storage alone cannot establish
    freshness. Known non-mutating views retain the existing storage/partition
    checks.
    """
    result: set[torch.Tensor] = set()
    storages: set[int] = set()
    for expressions in (
        read_only_host(
            host,
            integer_metadata_calls=integer_metadata_calls,
            allow_barrier=allow_barrier,
        )
        or ()
    ):
        for call in expressions:
            if not isinstance(call, ast.Call) or not isinstance(call.func, ExtendedAST):
                continue
            callee = call.func._type_info
            if (
                isinstance(call, ExtendedAST)
                and (
                    isinstance(callee, CallableType)
                    and any(
                        callee.value is factory
                        for factory in (*_FRESH_FACTORIES, *_FRESH_STRIDED_FACTORIES)
                    )
                    or isinstance(callee, TensorAttributeType)
                    and callee.attr() in _FRESH_TENSOR_METHODS
                )
                and isinstance(value_type := call._type_info, TensorType)
            ):
                storages.add(value_type.proxy().untyped_storage()._cdata)
        for expression in expressions:
            if (
                isinstance(expression, ExtendedAST)
                and isinstance(value_type := expression._type_info, TensorType)
                and (tensor := value_type.proxy()).untyped_storage()._cdata in storages
            ):
                result.add(tensor)
    return result


def _ordinary_operation(node: torch.fx.Node) -> bool:
    if node.op in ("placeholder", "output"):
        return True
    if node.op != "call_function":
        return False
    target = node.target
    if target in _PURE_CALLS or target in (memory_ops.load, memory_ops.store):
        return True
    return (
        isinstance(target, torch._ops.OpOverload)
        and not target._schema.is_mutable
        and torch.Tag.nondeterministic_seeded not in target.tags
        and not node.is_impure()
    )


def _access_tensor(node: torch.fx.Node) -> torch.Tensor | None:
    source = node.args[0]
    if isinstance(source, torch.fx.Node):
        value = source.meta.get("val")
        if isinstance(value, torch.Tensor):
            return value
    return None


def _partition_position(
    node: torch.fx.Node,
    tensor: torch.Tensor,
    block_id: int,
    env: CompileEnvironment,
) -> int | None:
    """The subscript position at which the access partitions ``tensor`` by
    the promoted tile, or ``None`` when no position is proved to.

    The proof below is one access's: the tile that an address belongs to is
    read off the address by the position.  Two accesses of one allocation
    with the tile at two positions read two tiles off one address
    (``out[b, row, column]`` and ``out[b, column, row]`` of a square
    ``out``), so ``_partitioned_memory`` asks every access of an allocation
    for one position.  The column residue of flattened 1-D storage is
    position 0: where a 1-D tensor is as long as the tile's extent, the
    residue of an address is the address.
    """
    indices = node.args[1]
    if not isinstance(indices, (list, tuple)) or len(indices) != tensor.ndim:
        return None
    if tensor.ndim == 1 and env.known_equal(tensor.stride(0), 1):
        if is_flat_column_partition(indices[0], block_id, env):
            return 0
    # Exactly one subscript position has the promoted block, and it stays
    # inside the CTA's own tile of a dimension the loop covers whole.  It
    # need not be the final position: ``out[b, h, tile_m, :]`` partitions
    # rows just as ``out[b, tile_n]`` partitions columns.
    positions = [
        position
        for position, index in enumerate(indices)
        if (info := subscript_tile_info(env, index)) is not None
        and info.block_id == block_id
    ]
    if len(positions) != 1:
        return None
    position = positions[0]
    info = subscript_tile_info(env, indices[position])
    assert info is not None
    if (
        not env.known_equal(info.offset, 0)
        or info.block_size is not None
        or not _stays_in_own_tile(indices[position])
    ):
        return None
    extent = env.block_sizes[block_id].size
    if not isinstance(extent, (int, torch.SymInt)) or not env.known_equal(
        tensor.shape[position], extent
    ):
        return None
    # Row-major contiguous layout: the flat address is ``outer * R + t * r +
    # inner`` with ``r`` the product of the sizes after ``position``, ``R``
    # that product times this dimension's size and ``0 <= inner < r`` whenever
    # every index after ``position`` is in range, so ``t = (address mod R) //
    # r`` and two different tile values never share an address, whatever the
    # indices before ``position`` are (even a gather with out-of-range
    # values).  The in-range requirement after ``position`` is proved by the
    # index kind: tile indices are masked to their extent, slices cannot
    # exceed the dimension and scalars are one coordinate for every tile
    # value; an arbitrary gather there is declined rather than assumed in
    # range.  Reject overlapping/strided views rather than infer injectivity.
    # A contiguous allocation writes the stride over an unbacked size as
    # ``Max(1, u)`` (a size-0 dim keeps a stride of one); both spellings are
    # the same layout.
    if not all(_in_range_index(env, index) for index in indices[position + 1 :]):
        return None
    stride: int | torch.SymInt = 1
    clamped_stride: int | torch.SymInt = 1
    for size, actual_stride in reversed(
        tuple(zip(tensor.shape, tensor.stride(), strict=True))
    ):
        if not (
            env.known_equal(actual_stride, stride)
            or env.known_equal(actual_stride, clamped_stride)
        ):
            return None
        stride = stride * size
        clamped_stride = clamped_stride * torch.sym_max(1, size)
    return position


def _stays_in_own_tile(index: object) -> bool:
    """Whether a subscript entry that has the promoted tile's block indexes
    only elements of the tile a CTA owns: the tile itself (the block's size
    symbol, or ``tile.index`` plus an offset, which the caller requires to
    be zero) or its first element, ``tile.begin``.  The other scalars of a
    tile (``block_scalar_origin``: ``tile.end``, ``tile.id``, ``tile.count``,
    its extent) have the block too and name an element of another tile, or
    of none: tile ``t`` reads column ``t`` through ``out[.., tile.id]``,
    which the CTA of tile ``t // block_size`` stores."""
    assert isinstance(index, torch.fx.Node)
    return (
        is_tile_subscript(index)
        or type(block_scalar_origin(index.meta.get("val"))) is TileBeginOrigin
    )


def _in_range_index(env: CompileEnvironment, index: object) -> bool:
    """Whether a subscript entry provably stays inside its dimension: a tile
    index (masked to the tile's extent), a slice, or a scalar (``hl.grid``
    index, ``tile.begin``, constant).  A gather (tensor-valued index) is not
    proved in range."""
    if isinstance(index, (slice, int, torch.SymInt)):
        return True
    if not isinstance(index, torch.fx.Node):
        return False
    if index.target is tile_ops.tile_index:
        return True
    if subscript_tile_info(env, index) is not None:
        return True
    return isinstance(index.meta.get("val"), (int, torch.SymInt))


def _partitioned_memory(
    device_ir: DeviceIR,
    fresh: set[torch.Tensor],
    block_id: int,
    env: CompileEnvironment,
) -> bool:
    accesses: list[tuple[torch.fx.Node, torch.Tensor]] = []
    # The view and the tile's position of a store, by the allocation.
    written: dict[int, tuple[torch.Tensor, int]] = {}
    for graph in device_ir.graphs:
        for node in graph.graph.nodes:
            if not _ordinary_operation(node):
                return False
            if node.target not in (memory_ops.load, memory_ops.store):
                continue
            tensor = _access_tensor(node)
            if tensor is None:
                return False
            accesses.append((node, tensor))
            if node.target is memory_ops.store:
                if tensor not in fresh:
                    return False
                position = _partition_position(node, tensor, block_id, env)
                if position is None:
                    return False
                written[tensor.untyped_storage()._cdata] = (tensor, position)
    if not written:
        return False
    # Every store and every load of a stored allocation goes through that
    # one view with the tile at that one position: the CTA of a tile then
    # touches the elements of its own tile along one dim and no others.
    for node, tensor in accesses:
        stored = written.get(tensor.untyped_storage()._cdata)
        if stored is not None and (
            tensor is not stored[0]
            or _partition_position(node, tensor, block_id, env) != stored[1]
        ):
            return False
    return True


def _indices(loop: ast.For) -> list[TileIndexType | GridIndexType] | None:
    if not isinstance(loop.iter, ExtendedAST) or not isinstance(
        info := loop.iter._type_info, IterType
    ):
        return None
    values = (
        list(info.inner.unpack())
        if isinstance(info.inner, SequenceType)
        else [info.inner]
    )
    if not all(isinstance(value, (TileIndexType, GridIndexType)) for value in values):
        return None
    return cast("list[TileIndexType | GridIndexType]", values)


def _canonical_iterator(loop: ast.For) -> list[ast.expr] | None:
    if not isinstance(loop.iter, ast.Call) or loop.iter.keywords:
        return None
    if (
        len(loop.iter.args) == 2
        and isinstance(loop.iter.args[0], ast.Constant)
        and type(loop.iter.args[0].value) is int
        and loop.iter.args[0].value == 0
    ):
        return [loop.iter.args[1]]
    if len(loop.iter.args) != 1:
        return None
    arg = loop.iter.args[0]
    return list(arg.elts) if isinstance(arg, (ast.List, ast.Tuple)) else [arg]


def _typed_sequence(
    values: list[ast.expr],
    *,
    target: bool = False,
    types: list[TypeInfo] | None = None,
) -> ast.expr:
    infos = types or [cast("ExtendedAST", value)._type_info for value in values]
    assert all(info is not None for info in infos)
    origin = cast("TypeInfo", infos[0]).origin
    return create(
        ast.Tuple if target else ast.List,
        elts=values,
        ctx=ast.Store() if target else ast.Load(),
        _type_info=SequenceType(origin, tuple(cast("list[TypeInfo]", infos))),
    )


def _rewrite_ast(root: ast.For, loop: ast.For) -> None:
    root_indices = _indices(root)
    loop_indices = _indices(loop)
    root_ends = _canonical_iterator(root)
    loop_ends = _canonical_iterator(loop)
    assert root_indices and loop_indices and root_ends and loop_ends
    assert isinstance(root.iter, ExtendedAST)
    assert isinstance(root.iter, ast.Call)
    assert isinstance(loop.iter, ExtendedAST)
    assert isinstance(loop.iter, ast.Call)
    loop_targets = (
        list(loop.target.elts)
        if isinstance(loop.target, (ast.List, ast.Tuple))
        else [loop.target]
    )
    root_targets = (
        list(root.target.elts)
        if isinstance(root.target, (ast.List, ast.Tuple))
        else [root.target]
    )
    with root.iter:
        root.iter.args = [_typed_sequence([*root_ends, loop_ends[-1]])]
        origin = cast("IterType", root.iter._type_info).origin
        root.iter._type_info = IterType(
            origin, SequenceType(origin, tuple([*root_indices, loop_indices[-1]]))
        )
        root.target = _typed_sequence(
            [*root_targets, loop_targets[-1]],
            target=True,
            types=[*root_indices, loop_indices[-1]],
        )
    if len(loop_indices) == 1:
        for parent in ast.walk(root):
            for _name, field in ast.iter_fields(parent):
                if isinstance(field, list):
                    for position, child in enumerate(field):
                        if child is loop:
                            field[position : position + 1] = loop.body
                            return
        raise AssertionError("promoted loop is not under its root")
    with loop.iter:
        loop.iter.args = [_typed_sequence(loop_ends[:-1])]
        origin = cast("IterType", loop.iter._type_info).origin
        loop.iter._type_info = IterType(
            origin, SequenceType(origin, tuple(loop_indices[:-1]))
        )
        loop.target = _typed_sequence(
            loop_targets[:-1], target=True, types=list(loop_indices[:-1])
        )


class _PromotedGridAxisGraphInfo(ForLoopGraphInfo):
    """A fully promoted, output-free loop whose capture scope stays in place."""

    @property
    def name(self) -> str:
        return f"promoted_grid_axis_{self.graph_id}"

    def codegen(self, state: CodegenState) -> list[object]:
        args = state.ast_args[3]
        assert isinstance(args, list)
        return codegen_call_with_graph(state.codegen, self.graph, args)


def _rewrite_config(
    env: CompileEnvironment, root_ids: list[int], loop_ids: list[int]
) -> None:
    spec = env.config_spec
    promoted = loop_ids[-1]
    new_root = [*root_ids, promoted]
    remaining_loop = loop_ids[:-1]
    for sequence in (spec.loop_orders, spec.flatten_loops, spec.l2_groupings):
        for block_id in (*root_ids, *loop_ids):
            sequence.disable_block_id(block_id)
    spec.loop_orders.append(LoopOrderSpec(new_root))
    spec.l2_groupings.append(L2GroupingSpec(new_root))
    if len(remaining_loop) > 1:
        spec.loop_orders.append(LoopOrderSpec(remaining_loop))
    # Range controls are attached to the root's persistent loop as a group,
    # whereas each serial device-loop axis has a separate range slot.
    range_sequences: tuple[BlockIdSequence, ...] = (
        spec.range_unroll_factors,
        spec.range_warp_specialize,
        spec.range_num_stages,
        spec.range_multi_buffers,
        spec.range_flattens,
        spec.static_ranges,
    )
    for sequence in range_sequences:
        sequence.disable_block_id(promoted)
        for index, item in enumerate(sequence):
            if root_ids[0] in item.block_ids:
                item.block_ids = new_root.copy()
                sequence[index] = item
                break
    spec.cute_reflatten_candidates = [
        candidate
        for candidate in spec.cute_reflatten_candidates
        if not set(candidate.block_ids).intersection((*root_ids, *loop_ids))
    ]
    spec.grid_block_ids.append(promoted)


def promote_partitioned_output_axis(
    host: HostFunction, device_ir: DeviceIR, root_nodes: list[ast.For]
) -> bool:
    """Expose one independent trailing tile axis without changing memory order.

    Limit promotion to scalar grid coordinates (including tile axes whose
    maximum block size is one) and a canonical device loop. Other tiled roots
    retain their positional loop-order and flattening configuration schema.
    An ancestor may branch, but may not carry a register value out of the loop
    being distributed. Full-extent tile sizes retain one partition, giving the
    existing autotuner a serial-equivalent choice without a second enable flag.
    """
    if len(root_nodes) != 1:
        return False
    env = CompileEnvironment.current()
    root = root_nodes[0]
    root_indices = _indices(root)
    block_specs = {
        block_id: spec
        for spec in env.config_spec.block_sizes
        for block_id in spec.block_ids
    }
    if (
        not root_indices
        or not all(
            isinstance(index, GridIndexType)
            or (
                (spec := block_specs.get(index.block_id)) is not None
                and spec.max_size == 1
            )
            for index in root_indices
        )
        or _canonical_iterator(root) is None
    ):
        return False
    parents = control_flow_parent_entries(device_ir.graphs)
    fresh = _fresh_tensors(host)
    for loop in ast.walk(root):
        if not isinstance(loop, ast.For) or not isinstance(loop, ExtendedAST):
            continue
        if loop._loop_type is not LoopType.DEVICE:
            continue
        indices = _indices(loop)
        ends = _canonical_iterator(loop)
        if (
            indices is None
            or not indices
            or not all(isinstance(index, TileIndexType) for index in indices)
            or ends is None
            or len(ends) != len(indices)
        ):
            continue
        block_ids = [index.block_id for index in indices]
        promoted = block_ids[-1]
        extent = env.block_sizes[promoted].size
        # A launch-grid extent must be host-known. Reject scalar loads and
        # jagged bounds even if the particular binding gives them a size hint.
        if not isinstance(extent, (int, torch.SymInt)) or promoted in (
            device_ir.noncanonical_task_origin_block_ids
        ):
            continue
        end_type = cast("ExtendedAST", ends[-1])._type_info
        if end_type is None or not end_type.origin.is_host():
            continue
        graph = next(
            (
                graph
                for graph in device_ir.graphs
                if type(graph) is ForLoopGraphInfo and graph.block_ids == block_ids
            ),
            None,
        )
        if graph is None:
            continue
        if any(
            isinstance(other, ForLoopGraphInfo)
            and other is not graph
            and promoted in other.block_ids
            for other in device_ir.graphs
        ):
            continue
        ancestor: GraphInfo = graph
        while ancestor.graph_id in parents and _empty_output(ancestor.graph):
            parent, _ = parents[ancestor.graph_id]
            ancestor = next(
                item for item in device_ir.graphs if item.graph is parent.graph
            )
        if not isinstance(ancestor, RootGraphInfo):
            continue
        if not _partitioned_memory(device_ir, fresh, promoted, env):
            continue
        parent, _ = parents[graph.graph_id]
        if parent.target is not _tracing_ops._for_loop:
            continue
        begins, ends = parent.args[1:3]
        assert isinstance(begins, (list, tuple))
        assert isinstance(ends, (list, tuple))
        # All checks precede mutations: rejected kernels retain identical IR,
        # AST, block IDs, and positional autotuner configuration schemas.
        _rewrite_ast(root, loop)
        root_ids = device_ir.grid_block_ids[0]
        _rewrite_config(env, root_ids, block_ids)
        graph.block_ids = block_ids[:-1]
        if not graph.block_ids:
            device_ir.graphs[graph.graph_id] = _PromotedGridAxisGraphInfo(
                graph_id=graph.graph_id,
                graph=graph.graph,
                node_args=graph.node_args,
                block_ids=[],
            )
        parent.args = (
            parent.args[0],
            begins[:-1],
            ends[:-1],
            *parent.args[3:],
        )
        root_ids.append(promoted)
        family = device_ir.task_families[0]
        device_ir.task_families[0] = dataclasses.replace(
            family,
            axes=(
                *family.axes,
                TaskAxis(promoted, env.block_sizes[promoted].numel, True),
            ),
        )
        return True
    return False
