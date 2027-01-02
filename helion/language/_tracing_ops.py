from __future__ import annotations

import ast
import contextlib
import contextvars
from typing import TYPE_CHECKING
from typing import TypeVar
from typing import cast

import sympy
import torch
from torch.fx import has_side_effect
from torch.fx.experimental.sym_node import SymNode

from .. import exc
from .._compiler.ast_extension import create
from .._compiler.ast_extension import expr_from_string
from .._compiler.ast_extension import statement_from_string
from .._compiler.compile_environment import CompileEnvironment
from .._compiler.host_function import HostFunction
from .._compiler.variable_origin import BlockSizeValueOrigin
from ..exc import NotInsideKernel
from . import _decorators
from .tile_proxy import Tile

if TYPE_CHECKING:
    from collections.abc import Iterator
    from collections.abc import Sequence

    from .._compiler.device_ir import GraphInfo
    from .._compiler.inductor_lowering import CodegenState

    _T = TypeVar("_T", bound=object)

"""
This file contains "fake" ops that cannot appear in user program but
are generated while compiling the user program. These ops are used to
generate code for certain constructs.
"""

_symbolic_types = (torch.Tensor, torch.SymInt, torch.SymFloat, torch.SymBool)


def is_for_loop_target(target: object) -> bool:
    return target in (_for_loop, _for_loop_step)


def _val_to_sympy(val: torch.SymInt | torch.SymFloat | torch.SymBool) -> sympy.Expr:
    """Resolve a sym value to its sympy expression, preferring the cached node expr.

    A ``SymBool`` resolves to a sympy boolean rather than an ``Expr``; that case is
    not expected on the symnode codegen paths below but is accepted by the type.
    """
    sym_expr = getattr(getattr(val, "node", None), "_expr", None)
    if isinstance(sym_expr, sympy.Expr):
        return sym_expr
    # pyrefly: ignore [bad-return]
    return val._sympy_()


@_decorators.api()
def _get_symnode(debug_name: str) -> int:
    """FX requires a torch.SymInt to come from an op. This is a fake op is added lazily to work around this."""
    raise AssertionError("this should never be called")


# The value a ``_get_symnode`` capture prints when its traced value stays for
# a shape (``resolve_reduction_sizes``): the one computed from the extents.
EXTENT_VALUE = "helion_extent_value"
# An integer captured from a parent graph, expressed in the original
# tunables after checking its FX operands before dead code elimination.
TUNABLE_INTEGER = "helion_tunable_integer"
# Present only for a rounded scalar with separate signed and floating
# arguments. True selects the signed one for this capture.
INTEGER_SCALAR_READ = "helion_integer_scalar_read"


def symnode_value(node: torch.fx.Node) -> object:
    """The value a ``_get_symnode`` capture's code prints (``EXTENT_VALUE``)."""
    return node.meta.get(EXTENT_VALUE, node.meta["val"])


@_decorators.codegen(_get_symnode, "common")
def _(state: CodegenState) -> ast.AST:
    # pyrefly: ignore [bad-argument-type]
    val = symnode_value(state.fx_node)

    # A constant: an integer from the config (reduction_loops), or a value
    # computed from a reduction dim's extent (``resolve_reduction_sizes``).
    if isinstance(val, (int, float, bool)):
        return expr_from_string(state.device_function.literal_expr(val))

    assert isinstance(val, (torch.SymInt, torch.SymFloat, torch.SymBool)), val
    sym_expr = _val_to_sympy(val)
    host = HostFunction.current()
    origins = host.expr_to_origin
    origin_info = origins.get(sym_expr)
    if state.fx_node is not None and INTEGER_SCALAR_READ in state.fx_node.meta:
        # An enclosing scope can already name this symbol with the other
        # argument type. Select the argument and its check at this read.
        assert origin_info is not None
        return expr_from_string(
            state.device_function.lift_scalar_arg(
                sym_expr,
                origin_info.origin,
                floating_read=not state.fx_node.meta[INTEGER_SCALAR_READ],
            )
        )
    # A nested graph can import a scalar registered in an outer device loop.
    # It has config provenance, but no replayable host origin. Preserve its
    # selected value and Python type instead of inventing a runtime argument.
    if origin_info is None:
        if (
            state.fx_node is not None
            and TUNABLE_INTEGER in state.fx_node.meta
            and val is state.fake_value
        ):
            from .._compiler.inductor_lowering import config_scalar_value

            number = config_scalar_value(
                state.fx_node, state.config, state.device_function.graph_infos()
            )
            if isinstance(number, int):
                # Rebuilding the rounding for a float consumer could read
                # the tunable in fp32 or name a dead copy in the parent.
                literal = create(ast.Constant, value=number)
                state.device_function.replayed_roundings.add(literal)
                return literal
        resolved = host.resolve_tunable_expr(sym_expr, state.config)
        if isinstance(resolved, (int, float, bool)):
            return expr_from_string(
                CompileEnvironment.current().backend.scalar_literal_expr(resolved)
            )
        if resolved != sym_expr:
            sym_expr = resolved
            if not sym_expr.free_symbols:
                # An integral zero can cancel the remaining runtime symbols.
                # Retain the original expression's scalar type in that case.
                selected = val.node.pytype(sym_expr)
                return expr_from_string(
                    CompileEnvironment.current().backend.scalar_literal_expr(selected)
                )
            origin_info = origins.get(sym_expr)

    if origin_info is not None and isinstance(origin_info.origin, BlockSizeValueOrigin):
        block_size_var = state.device_function.block_size_var(
            origin_info.origin.block_id
        )
        if block_size_var is None:
            return expr_from_string("1")
        return expr_from_string(block_size_var)
    return state.codegen.lift_symnode(
        expr_from_string(state.sympy_expr(sym_expr)),
        sym_expr,
        dce=True,
        prefix="symnode",
    )


@_decorators.api()
def _host_tensor(debug_name: str) -> torch.Tensor:
    """Source of a tensor that was allocated on the host and must be passed to the kernel as an arg."""
    raise AssertionError("this should never be called")


@_decorators.codegen(_host_tensor, "common")
def _(state: CodegenState) -> ast.AST:
    # Device code has no value for the tensor: a memory operation addresses it
    # through the host's name, and any other use prints this placeholder, which
    # nothing defines (``host_tensor_placeholders``).
    node = state.fx_node
    assert node is not None
    # The tracer gives the node the host's expression for the tensor; a graph
    # built without one (an analysis's or a test's) has the node's name.
    host_name = cast("str", node.args[0]) if node.args else node.name
    return expr_from_string(
        state.codegen.unloaded_host_tensor_placeholder(
            host_name,
            unloaded_host_tensor_operation(node, state.codegen.codegen_graphs),
        )
    )


def unloaded_host_tensor_operation(
    node: torch.fx.Node, graphs: Sequence[GraphInfo]
) -> str | None:
    """A use of the host tensor of ``node``, for the record of its
    placeholder: the operation of its first use that takes its value, past
    the copies and joins that device code made of it (``v = y``); where every
    use addresses the tensor, its first use (for a copy, the copy's first
    consumer), since a lowering may still print the placeholder there (a
    dropped prefetch leaves the copy's statement).  None only for a node
    without uses.  Each operand is judged by its place (``_takes_value``),
    with every copy and join known first, so that a use that holds the
    tensor under a later copy's name is judged with it; a value stored into
    the tensor itself counts.  A copy that leaves a branch or a loop body as
    its result is used by that branch or loop, where its code is (the
    graph's kind, of ``graphs``, the graphs that the code is generated
    from).  "First" is the order of the walk, not of the program: breadth
    first from ``node``, its own users before those reached through a copy.
    So `a = y; hl.store(out, [tile], a); hl.atomic_add(out, [tile], y)`
    names `atomic_add`, and an arm whose copy `a` is also its result names
    the branch before a store of `b = a`."""
    aliases = {node}
    pending = [node]
    while pending:
        for user in pending.pop().users:
            if user.target in (_new_var, _phi) and user not in aliases:
                aliases.add(user)
                pending.append(user)
    uses: list[torch.fx.Node] = []
    queue = list(node.users)
    seen: set[torch.fx.Node] = set()
    while queue:
        user = queue.pop(0)
        if user in seen:
            continue
        seen.add(user)
        if user in aliases:
            queue.extend(user.users)
        else:
            uses.append(user)
    for user in uses:
        if _takes_value(user, aliases):
            return _operation_name(user, graphs)
    if uses:
        return _operation_name(uses[0], graphs)
    # Only copies of the tensor, without a consumer.
    return "assignment" if len(aliases) > 1 else None


def _operation_name(user: torch.fx.Node, graphs: Sequence[GraphInfo]) -> str:
    if user.op == "output":
        # The graph whose result a copy of the tensor is, by the words of the
        # error; a graph that `graphs` does not hold, or of another kind, is
        # named by its result alone.
        from .._compiler.device_ir import ElseGraphInfo
        from .._compiler.device_ir import ForLoopGraphInfo
        from .._compiler.device_ir import HelperFunctionGraphInfo
        from .._compiler.device_ir import IfGraphInfo
        from .._compiler.device_ir import WhileConditionGraphInfo
        from .._compiler.device_ir import WhileLoopGraphInfo

        graph = next((info for info in graphs if info.graph is user.graph), None)
        if isinstance(graph, (IfGraphInfo, ElseGraphInfo)):
            return "branch"
        if isinstance(
            graph, (ForLoopGraphInfo, WhileConditionGraphInfo, WhileLoopGraphInfo)
        ):
            return "inner loop"
        if isinstance(graph, HelperFunctionGraphInfo):
            return "device helper"
        return "result"
    name = getattr(user.target, "__name__", str(user.target))
    return _CONTROL_FLOW_OPERATIONS.get(name, name)


# The control flow that takes a tensor as an operand of its body or arms, by
# the words of the error (``HostTensorDirectUsage``).
_CONTROL_FLOW_OPERATIONS = {
    "_for_loop": "inner loop",
    "_for_loop_step": "inner loop",
    "_while_loop": "inner loop",
    "_if": "branch",
}

# Of an operation that allows host tensors: the positions that its lowering
# prints by the host's name for a tensor (the address), and the positions of
# its index lists whose rank-0 entries the index printer loads.  A memory
# operation addresses its first argument and indexes by its second; any other
# position takes the value (a remote copy's indices too: its lowerings print
# them into the pointer as they are).
_HOST_OPERAND_POSITIONS: dict[str, tuple[tuple[int, ...], tuple[int, ...]]] = {
    "inline_triton": ((1,), ()),
    "triton_kernel": ((1,), ()),
    "make_async_remote_copy": ((0, 3), ()),
    "remote_barrier": ((), ()),
}


def _takes_value(user: torch.fx.Node, aliases: set[torch.fx.Node]) -> bool:
    """Whether ``user`` takes the value of the tensor that ``aliases`` name in
    an operand that its lowering prints, rather than addressing it by the
    host's name (``_HOST_OPERAND_POSITIONS``): a member of a stack tensor
    at an addressed position addresses it too, and so does a rank-0 entry of
    an index list, which the index printer loads."""
    if not getattr(user.target, "_allow_host_tensor", False):
        return True
    addressed, indexes = _HOST_OPERAND_POSITIONS.get(
        getattr(user.target, "__name__", ""), ((0,), (1,))
    )
    for position, operand in enumerate(user.args):
        if position in addressed:
            continue
        if position in indexes and isinstance(operand, (list, tuple)):
            if any(
                entry in aliases and cast("torch.Tensor", entry.meta["val"]).ndim != 0
                for entry in operand
                if isinstance(entry, torch.fx.Node)
            ):
                return True
            continue
        if _holds(operand, aliases):
            return True
    return any(_holds(operand, aliases) for operand in user.kwargs.values())


def _holds(operand: object, aliases: set[torch.fx.Node]) -> bool:
    if isinstance(operand, dict):
        return any(_holds(item, aliases) for item in operand.values())
    if isinstance(operand, (list, tuple)):
        return any(_holds(item, aliases) for item in operand)
    return isinstance(operand, torch.fx.Node) and operand in aliases


@_decorators.api()
def _constant_tensor(value: float, dtype: torch.dtype) -> torch.Tensor:
    """
    Source of a constant scalar tensor created inside a kernel.
    This is generated when torch.tensor(val) is called inside a kernel.
    """
    raise AssertionError("this should never be called")


@_decorators.codegen(_constant_tensor, "common")
def _(state: CodegenState) -> ast.AST:
    value = state.proxy_arg(0)
    dtype = state.proxy_arg(1)
    assert isinstance(value, (int, float, bool))
    assert isinstance(dtype, torch.dtype)
    assert state.fx_node is not None
    shape = ["1"] * state.fx_node.meta["val"].ndim
    backend = CompileEnvironment.current().backend
    return expr_from_string(
        backend.full_expr(shape, backend.scalar_literal_expr(value), dtype)
    )


@has_side_effect
@_decorators.api()
def _for_loop(
    graph_id: int,
    begin: list[int],
    end: list[int],
    args: list[object],
) -> list[object]:
    """`for` loops are mapped to this op since FX does not support control flow."""
    raise AssertionError("this should never be called")


@_decorators.codegen(_for_loop, "common")
def _(state: CodegenState) -> None:
    # pyrefly: ignore[bad-return]
    return state.get_graph(state.proxy_arg(0)).codegen(state)


@has_side_effect
@_decorators.api()
def _for_loop_step(
    graph_id: int,
    begin: list[int],
    end: list[int],
    args: list[object],
    step: list[int | None],
) -> list[object]:
    """Stepped ``for`` loops mapped into FX."""
    raise AssertionError("this should never be called")


@_decorators.codegen(_for_loop_step, "common")
def _(state: CodegenState) -> None:
    # pyrefly: ignore[bad-return]
    return state.get_graph(state.proxy_arg(0)).codegen(state)


@_decorators.api()
def _pre_broadcast_tile(tensor: torch.Tensor, target_size: int) -> torch.Tensor:
    """Tile a pre-broadcast tensor along its last dim to match target_size."""
    raise AssertionError("this should never be called")


@_decorators.register_fake(_pre_broadcast_tile)
def _(tensor: torch.Tensor, target_size: int) -> torch.Tensor:
    new_shape = [*tensor.shape[:-1], target_size]
    return tensor.new_empty(new_shape)


@has_side_effect
@_decorators.api()
def _while_loop(
    cond_graph_id: int,
    body_graph_id: int,
    args: list[object],
    orelse_graph_id: int | None = None,
) -> list[object]:
    """Represent a while loop in FX since FX lacks native control flow."""
    raise AssertionError("this should never be called")


@_decorators.codegen(_while_loop, "common")
def _(state: CodegenState) -> None:
    # pyrefly: ignore[bad-return]
    return state.get_graph(state.proxy_arg(1)).codegen(state)


@has_side_effect
@_decorators.api()
def _if(
    test: object,
    if_graph_id: int,
    else_graph_id: int,
    if_args: list[object],
    else_args: list[object],
) -> list[object]:
    """`for` loops are mapped to this op since FX does not support control flow."""
    raise AssertionError("this should never be called")


@_decorators.codegen(_if, "common")
def _(state: CodegenState) -> list[object]:
    return state.get_graph(state.proxy_arg(1)).codegen(state)


# Note we can't DCE phi nodes because there may be a loop carry dependency not captured in the outer graph
@has_side_effect
@_decorators.api(allow_host_tensor=True)
def _phi(lhs: object, rhs: object) -> object:
    """Combine values from different branches of a control flow."""
    raise AssertionError("this should never be called")


@_decorators.register_fake(_phi)
def _(lhs: object, rhs: object) -> object:
    if isinstance(lhs, Tile):
        assert isinstance(rhs, Tile)
        assert lhs.block_id == rhs.block_id
        return lhs
    if isinstance(lhs, torch.SymFloat) and isinstance(rhs, torch.SymFloat):
        shape_env = CompileEnvironment.current().shape_env
        with shape_env.ignore_fresh_unbacked_symbols():
            return shape_env.create_unbacked_symfloat()
    assert isinstance(lhs, torch.Tensor), lhs
    assert isinstance(rhs, torch.Tensor), rhs
    assert lhs.size() == rhs.size()
    assert lhs.dtype == rhs.dtype
    assert lhs.device == rhs.device
    result = torch.empty_like(lhs)
    HostFunction.current().compiler_state.record_ssa_copy(result, (lhs, rhs))
    return result


@_decorators.codegen(_phi, "common")
def _(state: CodegenState) -> ast.Name:
    lhs = state.ast_arg(0)
    assert isinstance(lhs, ast.Name), lhs
    rhs = state.ast_arg(1)
    assert isinstance(rhs, ast.Name), rhs
    assert state.fx_node is not None
    state.device_function.merge_variable_names(
        lhs.id, rhs.id, state.fx_node.meta.get("val")
    )
    return lhs


@_decorators.get_masked_value(_phi)
def _(node: torch.fx.Node) -> float | bool | None:
    lhs, rhs = node.args
    assert isinstance(lhs, torch.fx.Node)
    assert isinstance(rhs, torch.fx.Node)

    from .._compiler.node_masking import cached_masked_value

    lval = cached_masked_value(lhs)
    if lval is not None:
        rval = cached_masked_value(rhs)
        if lval == rval:
            return lval
    return None


@_decorators.api()
def _inductor_lowering_extra(args: list[object]) -> torch.Tensor:
    """
    When we have an inductor lowering that results in multiple inductor
    buffers, we insert this fake op in the graph to represent intermediate
    values.
    """
    raise AssertionError("this should never be called")


@_decorators.api()
def _and(left: object, right: object) -> object:
    raise NotInsideKernel


@_decorators.codegen(_and, "common")
def _(state: CodegenState) -> None:
    # pyrefly: ignore [bad-return]
    return expr_from_string(
        "{lhs} and {rhs}", lhs=state.ast_arg(0), rhs=state.ast_arg(1)
    )


# Whether the ``and`` / ``or`` being traced is one of which only the truth is
# used (``truth_only``).
_TRUTH_ONLY: contextvars.ContextVar[bool] = contextvars.ContextVar(
    "_TRUTH_ONLY", default=False
)


@contextlib.contextmanager
def truth_only() -> Iterator[None]:
    """Around the trace of a ``left and right`` / ``left or right`` of which
    only the truth is used: the test of an ``if``, the operand of ``not``.

    Beside a concrete, true ``right`` the fakes of ``_and`` / ``_or`` then hand
    back the operand that has the result's truth for every value of ``left``
    (``n and 2`` is true when ``n`` is; ``n or 1`` always).  The value takes a
    select between the two operands (``_operand_by_truth``); its truth does
    not.
    """
    token = _TRUTH_ONLY.set(True)
    try:
        yield
    finally:
        _TRUTH_ONLY.reset(token)


def _operand_by_truth(op: str, left: object, right: object) -> object:
    """The value of ``left and right`` (``op`` "And") or ``left or right``
    ("Or") in device code, for a symbolic ``left`` and a concrete, true
    ``right`` that are not two bools.

    Python hands back one of the operands by the truth of ``left``: ``n or 1``
    is ``n`` unless ``n`` is 0, and ``n and 2`` is 2 unless ``n`` is 0.  The
    fakes hand back an operand while the kernel is compiled, and no backend
    generates a select between the two.  So the answer is one operand for
    every value only when the truth of ``left`` is known here, which it is
    for an expression without symbols (``n - n``).  Any other kernel is
    refused: it computed the same operand for every value of ``left``.
    """
    kind = "value"
    if isinstance(left, (torch.SymInt, torch.SymFloat)):
        # The expression as it stands, with no question to the shape
        # environment: asking would record a guard, and would call a size
        # true because it is declared positive, though it can be 0.  A NaN's
        # ``is_zero`` is None.  (``is_zero`` and not ``== 0``: sympy's
        # ``Float(0.0) == 0`` is False.)
        expr = left._sympy_()
        if expr.is_number and expr.is_zero is not None:
            if expr.is_zero == (op == "And"):
                return left
            return right
        kind = "int" if isinstance(left, torch.SymInt) else "float"
    raise exc.TypeInferenceError(
        f"{op} not supported on a symbolic {kind} and {right!r} in device code: "
        "Python's result depends on the truth of the left operand, which is "
        "not known when the kernel is compiled. If both operands are known "
        "ahead of the loop, evaluate the expression there, where host code "
        "runs it as Python does."
    )


@_decorators.register_fake(_and)
def _(left: object, right: object) -> object:
    if not isinstance(left, _symbolic_types):
        if not left:
            return left
        return right
    if not isinstance(right, _symbolic_types):
        if not right:
            return right
        if _TRUTH_ONLY.get() or (
            isinstance(left, torch.SymBool) and isinstance(right, bool)
        ):
            return left
        return _operand_by_truth("And", left, right)
    env = CompileEnvironment.current()
    if isinstance(left, torch.SymBool) and isinstance(right, torch.SymBool):
        return torch.SymBool(
            SymNode(
                sympy.And(left._sympy_(), right._sympy_()),
                env.shape_env,
                bool,
                hint=None,
            )
        )
    # TODO(jansel): should match the type of the input
    with env.shape_env.ignore_fresh_unbacked_symbols():
        return env.shape_env.create_unbacked_symbool()


@_decorators.api()
def _or(left: object, right: object) -> object:
    raise NotInsideKernel


@_decorators.register_fake(_or)
def _(left: object, right: object) -> object:
    if not isinstance(left, _symbolic_types):
        if left:
            return left
        return right
    if not isinstance(right, _symbolic_types):
        if not right:
            return left
        if _TRUTH_ONLY.get() or (
            isinstance(left, torch.SymBool) and isinstance(right, bool)
        ):
            return right
        return _operand_by_truth("Or", left, right)
    env = CompileEnvironment.current()
    if isinstance(left, torch.SymBool) and isinstance(right, torch.SymBool):
        return torch.SymBool(
            SymNode(
                sympy.Or(left._sympy_(), right._sympy_()),
                env.shape_env,
                bool,
                hint=None,
            )
        )
    with env.shape_env.ignore_fresh_unbacked_symbols():
        return env.shape_env.create_unbacked_symbool()


@_decorators.codegen(_or, "common")
def _(state: CodegenState) -> None:
    # pyrefly: ignore [bad-return]
    return expr_from_string(
        "{lhs} or {rhs}", lhs=state.ast_arg(0), rhs=state.ast_arg(1)
    )


@_decorators.api()
def _not(left: object) -> object:
    raise NotInsideKernel


@_decorators.register_fake(_not)
def _(left: object) -> object:
    if not isinstance(left, _symbolic_types):
        return not left
    env = CompileEnvironment.current()
    if isinstance(left, torch.SymBool):
        return torch.SymBool(
            SymNode(sympy.Not(left._sympy_()), env.shape_env, bool, hint=None)
        )
    with env.shape_env.ignore_fresh_unbacked_symbols():
        return env.shape_env.create_unbacked_symbool()


@_decorators.codegen(_not, "common")
def _(state: CodegenState) -> ast.AST:
    return expr_from_string(
        "not {lhs}",
        lhs=state.ast_arg(0),
    )


@_decorators.api()
def _mask_to(tensor: torch.Tensor, other: float | bool, /) -> torch.Tensor:
    """
    Set the masked out values of a given tile to a specific value.
    This operation is automatically generated by the compiler when doing a
    dot or reduction operation, and should not need to be called directly
    by users.

    Args:
        tensor: The tensor to apply the mask to.
        other: The value to set the masked out elements to.

    Returns:
        torch.Tensor: A tensor with the masked out elements set to `other`.
    """
    raise NotInsideKernel


@_decorators.register_fake(_mask_to)
def _(tensor: torch.Tensor, other: float) -> torch.Tensor:
    return torch.empty_like(tensor)


@_decorators.get_masked_value(_mask_to)
def _(node: torch.fx.Node) -> float | bool:
    value = node.args[1]
    assert isinstance(value, (int, float, bool))
    return value


@_decorators.api()
def _mask_select(
    tensor: torch.Tensor,
    other: torch.Tensor | float | bool,
    block_ids: tuple[int, ...],
    /,
) -> torch.Tensor:
    """
    ``tensor`` with the values outside the tiles of ``block_ids`` taken from
    ``other``, a tensor of the same shape or a scalar: ``_mask_to`` limited to
    some blocks.  The compiler applies it to the operands of a loop carry's
    update that read a partial tile of the loop, or to the whole update
    (``mask_loop_carries``), so that the tile's padded lanes add nothing to
    the carried value.

    Args:
        tensor: The tensor to apply the mask to.
        other: The tensor whose values the masked out elements take, or the
            value they all take.
        block_ids: The canonical block ids whose tile masks apply.

    Returns:
        torch.Tensor: ``tensor`` where those tile masks are true, else ``other``.
    """
    raise NotInsideKernel


@_decorators.register_fake(_mask_select)
def _(
    tensor: torch.Tensor,
    other: torch.Tensor | float | bool,
    block_ids: tuple[int, ...],
) -> torch.Tensor:
    return torch.empty_like(tensor)


@_decorators.get_masked_value(_mask_select)
def _(node: torch.fx.Node) -> float | bool | None:
    from .._compiler.node_masking import cached_masked_value

    # The masked lanes of other blocks keep the tensor's values.
    tensor, other = node.args[:2]
    assert isinstance(tensor, torch.fx.Node)
    value = cached_masked_value(tensor)
    if isinstance(other, torch.fx.Node):
        other = cached_masked_value(other)
    return value if value == other else None


@_decorators.api(allow_host_tensor=True)
def _new_var(value: _T, /) -> _T:
    """
    Create a shallow copy of a value that is assigned a fresh variable in codegen.

    This is used to ensure phi() node handling works properly when a value is renamed
    without mutation in a loop.  We need to copy the inputs to a loop so that phi nodes
    are handled properly.  Phi nodes will merge variable names from outside the loop,
    but the old value of those variables could have usages.
    """
    raise NotInsideKernel


@_decorators.register_fake(_new_var)
def _(value: _T) -> _T:
    if isinstance(value, torch.Tensor):
        result = torch.empty_like(value)
        HostFunction.current().compiler_state.record_ssa_copy(result, (value,))
        # pyrefly: ignore [bad-return]
        return result
    if isinstance(value, torch.SymInt):
        # pyrefly: ignore [bad-return]
        return CompileEnvironment.current().create_unbacked_symint()
    if isinstance(value, torch.SymFloat):
        shape_env = CompileEnvironment.current().shape_env
        with shape_env.ignore_fresh_unbacked_symbols():
            copy = shape_env.create_unbacked_symfloat()
        HostFunction.current().compiler_state.float_copies[copy._sympy_()] = value
        # pyrefly: ignore [bad-return]
        return copy
    if isinstance(value, (int, float, bool)) or value is None:
        # pyrefly: ignore [bad-return]
        return value
    raise NotImplementedError(f"Unsupported type for _new_var: {type(value)}")


@_decorators.codegen(_new_var, "common")
def _(state: CodegenState) -> ast.AST:
    value = state.ast_arg(0)
    assert isinstance(value, ast.AST)
    varname = state.codegen.tmpvar(
        prefix=value.id if isinstance(value, ast.Name) else "new_var"
    )
    # A bare float assigned to a temporary already becomes fp32 in
    # Triton's frontend. Give a widened carry its width on first use.
    if (
        state.fx_node is not None
        and isinstance(scalar := state.fx_node.meta["val"], torch.SymFloat)
        and scalar.node.expr in HostFunction.current().compiler_state.double_joins
    ):
        from .._compiler.inductor_lowering import config_scalar_value
        from .._compiler.inductor_lowering_extra import reads_a_carried_value

        backend = CompileEnvironment.current().backend
        source = state.fx_node.args[0]
        graphs = state.device_function.graph_infos()
        if isinstance(source, torch.fx.Node) and not reads_a_carried_value(
            source, graphs
        ):
            # Even a literal can have been stored in an fp32 temporary
            # earlier (e.g. a unary minus or another branch read it).
            resolved = config_scalar_value(source, state.config, graphs)
            if isinstance(resolved, float):
                value = expr_from_string(backend.scalar_literal_expr(resolved))
        value = expr_from_string(backend.full_expr([], "{x}", torch.float64), x=value)
    state.add_statement(statement_from_string(f"{varname} = {{expr}}", expr=value))
    return create(ast.Name, id=varname, ctx=ast.Load())


@_decorators.get_masked_value(_new_var)
def _(node: torch.fx.Node) -> float | bool | None:
    from .._compiler.node_masking import cached_masked_value

    (arg,) = node.args
    assert isinstance(arg, torch.fx.Node)
    return cached_masked_value(arg)
