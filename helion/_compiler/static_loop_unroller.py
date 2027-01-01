from __future__ import annotations

import ast
from dataclasses import dataclass
from dataclasses import field
from enum import IntEnum
from functools import cached_property
from inspect import getattr_static
import types
from typing import TYPE_CHECKING
from typing import NoReturn
from typing import TypeVar
from typing import cast

import torch

from .ast_extension import ExtendedAST
from .ast_extension import clone_ast
from .ast_extension import create
from .ast_extension import iter_statements
from .ast_read_writes import binding_names
from .ast_read_writes import target_names
from .type_info import CallableType
from .type_info import LiteralType
from .type_info import NestedFunctionType
from .type_info import NumericType
from .type_info import TensorAttributeType
from .type_info import TensorType
from .type_info import _helper_body
from .type_info import _non_out_schemas
from .type_info import _tensor_call_reads
from .type_info import _tensor_updates_only_self
from .type_info import _torch_global

if TYPE_CHECKING:
    from collections.abc import Callable
    from collections.abc import Iterator
    from collections.abc import Sequence

    from .host_function import HostFunction
    from .type_info import TypeInfo


_Node = TypeVar("_Node", bound=ast.AST)


def _copy_step(node: _Node) -> _Node:
    # The iterable is evaluated once. Copying a display of N expressions
    # on every step would make unrolling quadratic.
    if isinstance(node, ast.For) and isinstance(node, ExtendedAST):
        return cast(
            "_Node",
            node.copy(
                target=copy_static_tree(node.target),
                body=[copy_static_tree(stmt) for stmt in node.body],
            ),
        )
    if isinstance(node, (ast.ListComp, ast.GeneratorExp, ast.DictComp)):
        assert isinstance(node, ExtendedAST)
        (generator,) = node.generators
        assert isinstance(generator, ExtendedAST)
        # The source iterable belongs to the comprehension, not to a step.
        step = generator.copy(
            target=copy_static_tree(generator.target),
            ifs=[copy_static_tree(expr) for expr in generator.ifs],
        )
        if isinstance(node, ast.DictComp):
            return cast(
                "_Node",
                node.copy(
                    generators=[step],
                    key=copy_static_tree(node.key),
                    value=copy_static_tree(node.value),
                ),
            )
        return cast(
            "_Node", node.copy(generators=[step], elt=copy_static_tree(node.elt))
        )
    return copy_static_tree(node)


def copy_static_tree(node: _Node) -> _Node:
    result = cast("_Node", clone_ast(node))
    for original, copy in zip(ast.walk(node), ast.walk(result), strict=True):
        if isinstance(copy, ExtendedAST):
            assert isinstance(original, ExtendedAST)
            # A step, helper or declaration replay has fresh bindings.
            # Reusing a cached call type (e.g. enumerate) or merging
            # against an earlier iteration can select the wrong sequence.
            # Only the declaration's identity is shared across copies.
            copy._type_info = None
            copy._static_source = original._static_source or original
    return result


def prepare_static_steps(node: _Node, count: int) -> None:
    """Copy before typing the first step: typing can pad a tensor subscript
    in place, and a later iteration may index a tensor of a different rank.
    Reuse the copies on the fixed-point pass of the enclosing dynamic loop.
    """
    assert isinstance(node, ExtendedAST)
    if node._static_steps is None:
        node._static_steps = []
    steps = node._static_steps
    # The original tree normally types the first step. A multi-element
    # generator uses it to check the common element type instead.
    copies = count if isinstance(node, ast.GeneratorExp) and count > 1 else count - 1
    if len(steps) < copies:
        steps.extend(_copy_step(node) for _ in range(len(steps), copies))


def static_step(node: _Node, index: int) -> _Node:
    assert isinstance(node, ExtendedAST)
    if isinstance(node, ast.GeneratorExp):
        index += 1
    if index and node._static_steps and index <= len(node._static_steps):
        return cast("_Node", node._static_steps[index - 1])
    return node


def prepare_counted_while_steps(node: ast.While, count: int) -> None:
    """Give each nested while its own trip count and initial bindings.

    Other statements still join their types across trips. In particular,
    conditionals on the induction variable can reserve config positions
    even for an arm no individual trip takes.
    """
    if count < 2 or not isinstance(node, ExtendedAST):
        return
    steps = node._static_steps
    if steps is not None and len(steps) >= count - 1:
        return
    counters = {
        loop.test.left.id
        for loop in iter_statements(node.body)
        if isinstance(loop, ast.While)
        and isinstance(loop.test, ast.Compare)
        and isinstance(loop.test.left, ast.Name)
    }
    if not counters:
        return
    # The loop itself always binds its induction variable. Include
    # straight-line assignments feeding it through another name.
    private = set()
    for stmt in reversed(list(iter_statements(node.body))):
        if counters.intersection(binding_names(stmt)):
            private.add(stmt)
            if isinstance(stmt, ast.Assign) and isinstance(stmt.value, ast.Name):
                counters.add(stmt.value.id)

    def copy_statement(stmt: ast.stmt) -> ast.stmt:
        if stmt not in private:
            return stmt
        if isinstance(stmt, (ast.While, ast.If)) and isinstance(stmt, ExtendedAST):
            # Preserve the shared reads of other names inside the loop as
            # well, including the common index check on stored generators.
            step = stmt.copy(
                body=[copy_statement(child) for child in stmt.body],
                orelse=[copy_statement(child) for child in stmt.orelse],
            )
            step._static_source = stmt._static_source or stmt
            return cast("ast.stmt", step)
        return copy_static_tree(stmt)

    if steps is None:
        steps = node._static_steps = []
    for _ in range(len(steps), count - 1):
        body = [copy_statement(stmt) for stmt in node.body]
        steps.append(cast("ast.While", node.copy(body=body)))


class CannotUnrollLoop(Exception):
    pass


@dataclass
class _TensorCounter:
    # Names share this record until a functional update rebinds one of
    # them. Keep earlier aliases live in the trace even if the name that
    # mutated the counter has been rebound by the time we reach the loop.
    initializer: ast.expr
    value: int = 0
    escaped: bool = False
    alias_sources: set[ast.expr] = field(default_factory=set)


_Counters = dict[str, int | _TensorCounter]


class _Operand(IntEnum):
    # For native arithmetic a tensor dominates a number. Any unknown
    # operand can dispatch to a Python overload with an arbitrary result.
    NUMBER = 0
    TENSOR = 1
    UNKNOWN = 2

    @staticmethod
    def from_type(info: TypeInfo | None) -> _Operand:
        if isinstance(info, TensorType):
            return _Operand.TENSOR
        if isinstance(info, NumericType) or (
            isinstance(info, LiteralType) and type(info.value) in (int, bool, float)
        ):
            return _Operand.NUMBER
        return _Operand.UNKNOWN


class _HelperResult(IntEnum):
    """Taking the maximum keeps the least precise result across branches."""

    FRESH = 0
    ALIAS = 1
    UNKNOWN = 2  # The helper could write or expose an input.


def _call_target(callee: object) -> object:
    if isinstance(callee, CallableType):
        return callee.value
    if isinstance(callee, TensorAttributeType):
        return getattr_static(torch.Tensor, callee.attr(), None)
    return callee


def _escapes(
    node: ast.AST,
    name: str,
    call_reads: Callable[[ast.Call, bool], bool | ast.expr],
) -> bool:
    # Arithmetic and comparisons read a value. Other uses can hand the
    # tensor itself to a call or save an alias (even in a container).
    def visit(node: ast.AST, read: bool = False) -> bool:
        if isinstance(node, ast.Name):
            return not read and node.id == name and isinstance(node.ctx, ast.Load)
        # Each typed step may call a different function.
        if (
            isinstance(node, ExtendedAST)
            and node._static_steps
            and any(visit(step, read) for step in node._static_steps)
        ):
            return True
        if isinstance(node, ast.Subscript):
            # The index is read. The result can be a view of the base.
            indices = (
                node.slice.elts if isinstance(node.slice, ast.Tuple) else [node.slice]
            )
            return visit(node.value, read and isinstance(node.ctx, ast.Load)) or any(
                visit(index, True) for index in indices
            )
        if isinstance(node, ast.Call) and all(
            kw.arg not in (None, "out") for kw in node.keywords
        ):
            func = node.func
            access = call_reads(node, read)
            if access:
                # True reads every operand. A native in-place operation
                # reads all but its receiver. Visit that expression as a
                # possible escape for each live name of the counter.
                receiver = func.value if isinstance(func, ast.Attribute) else func
                if visit(receiver, receiver is not access):
                    return True
                arg_read = True
            elif isinstance(func, ast.Attribute) and _tensor_call_reads(
                getattr_static(torch.Tensor, func.attr, None), result_read=read
            ):
                if visit(func.value, True):
                    return True
                # Only the counter itself is known to be a Tensor.
                # A method on another object could write its arguments.
                arg_read = isinstance(func.value, ast.Name) and func.value.id == name
            else:
                return any(visit(child) for child in ast.iter_child_nodes(node))
            return any(
                visit(arg, arg_read and arg is not access) for arg in node.args
            ) or any(visit(kw.value, arg_read) for kw in node.keywords)
        if isinstance(node, ast.UnaryOp):
            # Unary plus can return the tensor itself.
            return visit(node.operand, read or not isinstance(node.op, ast.UAdd))
        arithmetic = isinstance(node, (ast.BinOp, ast.Compare, ast.AugAssign))
        return any(visit(child, arithmetic) for child in ast.iter_child_nodes(node))

    return visit(node)


class StaticLoopUnroller(ast.NodeTransformer):
    """
    A compiler optimization pass that unrolls static for loops.

    TODO(oulgen): This pass is primitive, does not handle for.orelse, break, continue etc
    """

    def __init__(self, func: HostFunction | None = None) -> None:
        self.func = func
        self._reserved: set[str] | None = None
        self._next = 0
        self._nested = False

    @cached_property
    def _local_names(self) -> set[str]:
        assert self.func is not None
        names = set(self.func.fn.__code__.co_varnames)
        for scope in self.func.definition.function_locals.values():
            names.update(scope)
        return names

    def _call_reads(self, node: ast.Call, read: bool) -> bool | ast.expr:
        if self.func is None:
            return False
        callee = _torch_global(self.func.fn, self._local_names, node.func)
        return self._reads(callee, node, read)

    def _typed_call_reads(self, node: ast.Call, read: bool) -> bool | ast.expr:
        # Use the binding at this call. A later assignment may have
        # replaced a mutator with a read-only function, or vice versa.
        assert isinstance(node.func, ExtendedAST)
        info = node.func._type_info
        if info is None:
            return self._call_reads(node, read)
        return self._reads(info, node, read, typed=True)

    def _reads(
        self,
        callee: object,
        node: ast.Call,
        read: bool,
        *,
        typed: bool = False,
        lookup: Callable[[str], TypeInfo | None] | None = None,
        bound_method: bool = False,
        operand: Callable[[ast.expr], _Operand] | None = None,
    ) -> bool | ast.expr:
        """Return whether every operand is read, or the sole written operand."""
        if _tensor_updates_only_self(_call_target(callee)):
            if bound_method or isinstance(callee, TensorAttributeType):
                return (
                    node.func.value
                    if isinstance(node.func, ast.Attribute)
                    else node.func
                )
            if node.args:
                return node.args[0]
        result = self._helper_result(
            callee, node, typed, lookup, frozenset(), operand=operand
        )
        return result == _HelperResult.FRESH or (read and result == _HelperResult.ALIAS)

    def _helper_result(
        self,
        callee: object,
        node: ast.Call,
        typed: bool,
        lookup: Callable[[str], TypeInfo | None] | None,
        active: frozenset[int],
        arguments: list[_HelperResult] | None = None,
        *,
        operand: Callable[[ast.expr], _Operand] | None = None,
    ) -> _HelperResult:
        """Check each helper body once for both effects and result aliases."""
        callee = _call_target(callee)
        if _tensor_call_reads(callee, result_read=False):
            return _HelperResult.FRESH
        if _tensor_call_reads(callee, result_read=True):
            return _HelperResult.ALIAS

        # For a Python helper even an addition can invoke arbitrary code
        # on another operand. Check that all arguments are tensors or
        # numbers. Recursive calls below have already checked their inputs.
        fresh, alias, unknown = _HelperResult

        def classify(arg: ast.expr) -> _HelperResult:
            if operand is not None:
                # Consult the bindings at this statement, including
                # numbers and tensors computed earlier in this trip.
                kind = operand(arg)
            elif isinstance(arg, ast.Constant) and type(arg.value) in (
                int,
                bool,
                float,
            ):
                return fresh
            elif typed and isinstance(arg, ExtendedAST):
                kind = _Operand.from_type(arg._type_info)
            else:
                # Before typing, a single bare argument containing the
                # counter must be the counter itself.
                if (
                    isinstance(arg, ast.Name)
                    and len(node.args) + len(node.keywords) == 1
                ):
                    return alias
                return unknown
            if kind == _Operand.TENSOR:
                return alias
            if kind == _Operand.NUMBER:
                return fresh
            return unknown

        if arguments is None:
            arguments = [classify(arg) for arg in node.args]
            arguments.extend(classify(kw.value) for kw in node.keywords)
        if unknown in arguments:
            return unknown

        # Use the actual function parameters. Calling inspect.signature
        # could follow a wrapper's __signature__ or __wrapped__.
        values: dict[str, _HelperResult] = {}
        if type(callee) is types.FunctionType:
            fn = callee
            code = fn.__code__
            if type(fn.__globals__) is not dict or type(fn.__builtins__) is not dict:
                return _HelperResult.UNKNOWN
            positional = code.co_varnames[: code.co_argcount]
            keyword_only = code.co_varnames[
                code.co_argcount : code.co_argcount + code.co_kwonlyargcount
            ]
            keywords = positional[code.co_posonlyargcount :] + keyword_only
            defaults = fn.__defaults__
            if type(defaults) is tuple:
                for key_name, default in zip(
                    reversed(positional), reversed(defaults), strict=False
                ):
                    if type(default) in (int, bool, float):
                        values[key_name] = fresh
            kwdefaults = fn.__kwdefaults__
            if type(kwdefaults) is dict:
                for key_name, default in kwdefaults.items():
                    if (
                        type(key_name) is str
                        and key_name in keyword_only
                        and type(default) in (int, bool, float)
                    ):
                        values[key_name] = fresh
            local = {*code.co_varnames, *code.co_freevars}
            body = _helper_body(code)
            key = id(code)
            typed = False
            lookup = None
        elif isinstance(callee, NestedFunctionType):
            assert self.func is not None
            fn = self.func.fn
            positional = tuple(arg.arg for arg in callee.func_node.args.args)
            keywords = ()  # Nested functions support positional calls only.
            local = self._local_names
            body = callee.func_node.body
            key = id(callee.func_node)
        else:
            return _HelperResult.UNKNOWN
        if key in active or not body or len(node.args) > len(positional):
            return unknown
        active = active | {key}
        # Carry the caller's alias information into the helper. An
        # explicit argument takes precedence over a numeric default.
        count = len(node.args)
        values.update(zip(positional[:count], arguments[:count], strict=True))
        for kw, value in zip(node.keywords, arguments[count:], strict=True):
            if kw.arg is None or kw.arg not in keywords:
                return unknown
            values[kw.arg] = value

        # Saving a method captures its receiver even if the receiver
        # name is subsequently rebound.
        methods: dict[str, tuple[object, _HelperResult | None]] = {}

        def resolve(func: ast.expr) -> tuple[object, _HelperResult | None]:
            target = _torch_global(fn, local, func)
            if isinstance(func, ast.Attribute) and target is None:
                receiver = expression(func.value)
                if receiver != unknown:
                    return getattr_static(torch.Tensor, func.attr, None), receiver
            elif isinstance(func, ast.Name):
                if func.id in methods:
                    return methods[func.id]
                if (
                    typed
                    and isinstance(func, ExtendedAST)
                    and func._type_info is not None
                ):
                    target = func._type_info
                elif lookup is not None and func.id not in values:
                    target = lookup(func.id) or target
            if isinstance(target, TensorAttributeType):
                # Captured outside the helper. Its receiver is not a
                # private allocation proven by this helper's body.
                return _call_target(target), alias
            return _call_target(target), None

        def expression(expr: ast.expr) -> _HelperResult:
            if isinstance(expr, ast.Name):
                return values.get(expr.id, unknown)
            if isinstance(expr, ast.Constant) and type(expr.value) in (
                int,
                bool,
                float,
            ):
                return fresh
            if isinstance(expr, (ast.List, ast.Tuple)):
                return (
                    fresh
                    if all(expression(item) == fresh for item in expr.elts)
                    else unknown
                )
            if isinstance(expr, ast.BinOp):
                return (
                    fresh
                    if unknown not in (expression(expr.left), expression(expr.right))
                    else unknown
                )
            if isinstance(expr, ast.Compare):
                operands = (expr.left, *expr.comparators)
                return (
                    fresh
                    if all(expression(arg) != unknown for arg in operands)
                    else unknown
                )
            if isinstance(expr, ast.UnaryOp):
                operand = expression(expr.operand)
                return (
                    operand
                    if isinstance(expr.op, ast.UAdd) or operand == unknown
                    else fresh
                )
            if isinstance(expr, ast.Subscript) and expression(expr.slice) != unknown:
                # Basic indexing can retain the receiver's storage.
                return expression(expr.value)
            if isinstance(expr, ast.IfExp) and expression(expr.test) != unknown:
                return max(expression(expr.body), expression(expr.orelse))
            if not isinstance(expr, ast.Call) or any(
                kw.arg in (None, "out") for kw in expr.keywords
            ):
                return unknown
            args = [expression(arg) for arg in expr.args]
            args.extend(expression(kw.value) for kw in expr.keywords)
            if unknown in args:
                return unknown
            target, receiver = resolve(expr.func)
            if _tensor_updates_only_self(target):
                # Tensor.add_(copy, counter) has an explicit receiver.
                if receiver is None and expr.args:
                    receiver = args[0]
                return fresh if receiver == fresh else unknown
            result = self._helper_result(target, expr, typed, lookup, active, args)
            if result == alias and receiver in (None, fresh) and alias not in args:
                # A view of a private copy is still private.
                return fresh
            return result

        def statements(stmts: Sequence[ast.AST]) -> _HelperResult:
            nonlocal values, methods
            result = fresh
            for stmt in stmts:
                if isinstance(stmt, ast.Return):
                    return (
                        result
                        if stmt.value is None
                        else max(result, expression(stmt.value))
                    )
                if (
                    isinstance(stmt, (ast.Assign, ast.AnnAssign))
                    and stmt.value is not None
                ):
                    method = None
                    if isinstance(stmt.value, ast.Attribute):
                        candidate = resolve(stmt.value)
                        if _tensor_updates_only_self(
                            candidate[0]
                        ) or _tensor_call_reads(candidate[0], result_read=True):
                            method = candidate
                    value = expression(stmt.value) if method is None else unknown
                    if value == unknown and method is None:
                        return unknown
                    for target in (
                        stmt.targets if isinstance(stmt, ast.Assign) else [stmt.target]
                    ):
                        if not isinstance(target, ast.Name):
                            return unknown
                        values[target.id] = value
                        if method is None:
                            methods.pop(target.id, None)
                        else:
                            methods[target.id] = method
                elif isinstance(stmt, ast.AugAssign) and isinstance(
                    stmt.target, ast.Name
                ):
                    if (
                        values.get(stmt.target.id) != fresh
                        or expression(stmt.value) == unknown
                    ):
                        return unknown
                elif isinstance(stmt, ast.If) and expression(stmt.test) != unknown:
                    before = values.copy()
                    saved = methods.copy()
                    result = max(result, statements(stmt.body))
                    left, values = values, before
                    left_methods, methods = methods, saved
                    result = max(result, statements(stmt.orelse))
                    methods = {
                        k: v for k, v in methods.items() if left_methods.get(k) is v
                    }
                    # Keep only facts that hold on both paths.
                    values = {
                        k: max(left[k], values[k]) for k in left.keys() & values.keys()
                    }
                elif isinstance(stmt, ast.Expr) and (
                    isinstance(stmt.value, ast.Constant)
                    or expression(stmt.value) != unknown
                ):
                    continue
                else:
                    return unknown
            return result

        return statements(body)

    def typed_counter_start(
        self, node: ast.While, lookup: Callable[[str], TypeInfo | None]
    ) -> int | None:
        """Retry a body whose local callees were unknown before typing."""
        assert isinstance(node, ExtendedAST)
        if node._counter_start is None:
            return None
        start, aliases = node._counter_start
        if not aliases:
            return start
        bound = binding_names(node)

        def stable(name: str) -> TypeInfo | None:
            return None if name in bound and name not in aliases else lookup(name)

        kinds: dict[str, _Operand] = {}
        methods: dict[str, tuple[object, bool]] = {}
        number, tensor, unknown = _Operand

        def operand(expr: ast.expr) -> _Operand:
            if isinstance(expr, ast.Name):
                if expr.id in kinds:
                    return kinds[expr.id]
                return _Operand.from_type(stable(expr.id))
            if isinstance(expr, ast.Constant) and type(expr.value) in (
                int,
                bool,
                float,
            ):
                return number
            if isinstance(expr, ast.UnaryOp):
                return number if isinstance(expr.op, ast.Not) else operand(expr.operand)
            if isinstance(expr, ast.BinOp):
                return max(operand(expr.left), operand(expr.right))
            if isinstance(expr, ast.Compare):
                return max(operand(item) for item in (expr.left, *expr.comparators))
            if isinstance(expr, ast.IfExp):
                left = operand(expr.body)
                return left if left == operand(expr.orelse) else unknown
            if not isinstance(expr, ast.Call) or self.func is None:
                return unknown
            func = expr.func
            if isinstance(func, ast.Attribute) and operand(func.value) == tensor:
                target = getattr_static(torch.Tensor, func.attr, None)
            elif isinstance(func, ast.Name) and func.id in methods:
                target = methods[func.id][0]
            elif isinstance(func, ast.Name) and (info := stable(func.id)) is not None:
                target = _call_target(info)
            else:
                target = _torch_global(self.func.fn, self._local_names, func)
            if target is int or target is float or target is bool:
                return number
            if not isinstance(
                target, (types.BuiltinFunctionType, types.MethodDescriptorType)
            ):
                return unknown
            if not (
                _tensor_call_reads(target, result_read=True)
                or _tensor_updates_only_self(target)
            ):
                return unknown
            schemas = _non_out_schemas(target.__name__)
            if isinstance(target, types.MethodDescriptorType) or (
                expr.args and operand(expr.args[0]) == tensor
            ):
                # aten::add also describes scalar and list operators. They
                # cannot be selected for a known tensor receiver.
                schemas = tuple(
                    s
                    for s in schemas
                    if s.arguments and s.arguments[0].type.kind() == "TensorType"
                )
            if schemas and all(
                len(schema.returns) == 1
                and schema.returns[0].type.kind() == "TensorType"
                for schema in schemas
            ):
                return tensor
            return unknown

        def reads(call: ast.Call, read: bool) -> bool | ast.expr:
            func = call.func
            bound_method = False
            if isinstance(func, ast.Name) and func.id in methods:
                target, bound_method = methods[func.id]
            elif isinstance(func, ast.Attribute) and operand(func.value) == tensor:
                target = getattr_static(torch.Tensor, func.attr, None)
                bound_method = True
            elif isinstance(func, ast.Name) and (info := lookup(func.id)) is not None:
                if func.id in bound:
                    return False
                target = info
            elif self.func is not None:
                target = _torch_global(self.func.fn, self._local_names, func)
            else:
                return False
            return self._reads(
                target,
                call,
                read,
                lookup=stable,
                bound_method=bound_method,
                operand=operand,
            )

        def forget(names: set[str]) -> None:
            for key in names:
                kinds.pop(key, None)
                methods.pop(key, None)

        def advance(stmt: ast.stmt) -> bool:
            # For a plain assignment the RHS sees the old bindings, even
            # when the target is also the receiver or a saved method. For
            # control flow or a nested write, trust neither binding.
            target = None
            if isinstance(stmt, ast.Assign) and len(stmt.targets) == 1:
                target = stmt.targets[0]
            elif isinstance(stmt, (ast.AnnAssign, ast.AugAssign)):
                target = stmt.target
            written = binding_names(stmt)
            if (
                not isinstance(stmt, (ast.Assign, ast.AnnAssign, ast.AugAssign))
                or not isinstance(target, ast.Name)
                or stmt.value is None
                or binding_names(stmt.value)
            ):
                forget(written)
                return not any(_escapes(stmt, key, reads) for key in aliases)
            if any(_escapes(stmt, key, reads) for key in aliases):
                return False
            name = target.id
            source = stmt.value
            method = None
            kind = operand(source)
            if isinstance(stmt, ast.AugAssign):
                kind = max(operand(target), kind)
            elif isinstance(source, ast.Attribute):
                if operand(source.value) == tensor:
                    method = getattr_static(torch.Tensor, source.attr, None), True
                elif self.func is not None:
                    method = (
                        _torch_global(self.func.fn, self._local_names, source),
                        False,
                    )
            elif isinstance(source, ast.Name):
                method = methods.get(source.id)
            forget(written)
            if kind != unknown:
                kinds[name] = kind
            elif method is not None:
                methods[name] = method
            return True

        # A receiver known on entry can be rebound during the loop.
        # Keep the fact only if it holds on the next trip too. This set
        # only shrinks. No helper or config declaration is executed here.
        entry = {
            name: kind
            for name in bound
            if (kind := _Operand.from_type(lookup(name))) != unknown
        }
        while True:
            kinds = entry.copy()
            methods.clear()
            if not all(advance(stmt) for stmt in node.body):
                return None
            retained = {
                name: kind for name, kind in entry.items() if kinds.get(name) == kind
            }
            if retained == entry:
                return start
            entry = retained

    def typed_statements(self, body: list[ast.stmt]) -> Iterator[ast.stmt]:
        """Retry scalar analysis as typing reaches each while.

        Each preceding statement now has its own callee types, including
        in a copy of a helper or static iteration. Only inspect the typed
        AST here. Re-executing calls could register config slots twice.
        """
        env: _Counters = {}
        start = 0
        for index, stmt in enumerate(body):
            if isinstance(stmt, ast.While) and isinstance(stmt, ExtendedAST):
                for previous in body[start:index]:
                    self._update_known_scalars(env, previous, typed=True)
                start = index
                # An unresolved body records its own pending check. A
                # proven count (including zero trips) needs no further checks.
                loop = self._extract_counted_while(stmt, env)
                if loop is not None and isinstance(env[loop[0]], _TensorCounter):
                    stmt._counter_start = loop[1], frozenset()
            yield stmt

    def _temporary(self) -> str:
        if self._reserved is None:
            assert self.func is not None
            self._reserved = {
                node.id
                for stmt in self.func.body
                for node in ast.walk(stmt)
                if isinstance(node, ast.Name)
            }
            self._reserved.update(self.func.params.arguments)
            for names in self.func.definition.function_locals.values():
                self._reserved.update(names)
        while True:
            name = f"_helion_iterable_{self._next}"
            self._next += 1
            if name not in self._reserved:
                return name

    # visit_For, visit_While and visit_If visit each nested statement once,
    # through ``_visit_statements``.

    def visit_For(self, node: ast.For) -> ast.AST | list[ast.AST]:
        static_values = self._extract_static_values(node.iter)
        nested = self._nested
        self._nested |= not static_values
        try:
            node.body = self._visit_statements(node.body)
            node.orelse = self._visit_statements(node.orelse)
        finally:
            self._nested = nested

        if static_values:
            # Inside a potential device loop let the typed sequence walker
            # hold the actual objects. Keep the assignment lowering for a
            # subscript target (which also accepts numbers and list items).
            # Keep literal displays too so that declaration order and
            # generator checks see the source loop in either spelling.
            if nested and not isinstance(node.target, ast.Subscript):
                return node
            return self._unroll_loop(node, static_values)

        return node

    def visit_Break(self, node: ast.Break) -> NoReturn:
        raise CannotUnrollLoop

    def visit_Continue(self, node: ast.Continue) -> NoReturn:
        raise CannotUnrollLoop

    def visit_While(self, node: ast.While) -> ast.AST | list[ast.AST]:
        node.body = self._visit_statements(node.body)
        node.orelse = self._visit_statements(node.orelse)
        return node

    def visit_If(self, node: ast.If) -> ast.AST | list[ast.AST]:
        node.body = self._visit_statements(node.body)
        node.orelse = self._visit_statements(node.orelse)
        return node

    def _visit_statements(self, statements: list[ast.stmt]) -> list[ast.stmt]:
        """Visit a nested statement list and unroll its counted whiles.

        Unlike ``unroll_counted_whiles``, a ``break`` or ``continue`` inside
        propagates ``CannotUnrollLoop``, so the enclosing loop stays rolled.
        """
        return self.unroll_counted_whiles(statements, propagate=True)

    def _extract_static_values(self, iter_node: ast.expr) -> list[ast.expr] | None:
        """
        Check if iterator is static, and if so extract those values
        """
        if isinstance(iter_node, (ast.List, ast.Tuple)):
            return iter_node.elts
        return None

    def _unroll_loop(
        self, loop_node: ast.For, static_values: Sequence[ast.AST]
    ) -> ast.AST | list[ast.AST]:
        if loop_node.orelse:
            raise CannotUnrollLoop
        unrolled_statements: list[ast.AST] = []
        # Evaluate the entire display before assigning even the first
        # target. A literal-only display has no reads or effects to save.
        if not all(isinstance(value, ast.Constant) for value in static_values):
            if any(isinstance(value, ast.Starred) for value in static_values):
                raise CannotUnrollLoop
            name = self._temporary()
            unrolled_statements.append(
                create(
                    ast.Assign,
                    targets=[create(ast.Name, id=name, ctx=create(ast.Store))],
                    value=loop_node.iter,
                )
            )
            static_values = [
                create(
                    ast.Subscript,
                    value=create(ast.Name, id=name, ctx=create(ast.Load)),
                    slice=create(ast.Constant, value=i),
                    ctx=create(ast.Load),
                )
                for i in range(len(static_values))
            ]
        for index, value in enumerate(static_values):
            step = _copy_step(loop_node) if index else loop_node
            unrolled_statements.append(
                create(ast.Assign, targets=[step.target], value=value)
            )
            unrolled_statements.extend(step.body)
        return unrolled_statements

    def unroll_counted_whiles(
        self,
        statements: list[ast.stmt],
        known_scalars: _Counters | None = None,
        *,
        propagate: bool = False,
    ) -> list[ast.stmt]:
        env = {} if known_scalars is None else known_scalars
        track = known_scalars is not None or any(
            isinstance(stmt, ast.While) for stmt in statements
        )
        result: list[ast.stmt] = []
        for stmt in statements:
            try:
                transformed = self.visit(stmt)
            except CannotUnrollLoop:
                if propagate:
                    raise
                transformed = stmt
            stmt_list = transformed if isinstance(transformed, list) else [transformed]
            for item in stmt_list:
                if isinstance(item, ast.While):
                    unrolled = self._unroll_counted_while(item, env)
                    if unrolled is not None:
                        result.extend(unrolled)
                        continue
                result.append(item)
                if track:
                    self._update_known_scalars(env, item)
        return result

    def _unroll_counted_while(
        self, node: ast.While, env: _Counters
    ) -> list[ast.stmt] | None:
        trip_count = self.counted_while_trips(node, env)
        if trip_count is None:
            return None
        unrolled: list[ast.stmt] = []
        prepare_counted_while_steps(node, trip_count)
        for index in range(trip_count):
            step = static_step(node, index) if isinstance(node, ExtendedAST) else node
            unrolled.extend(self.unroll_counted_whiles(step.body, env))
        return unrolled

    def counted_while_trips(self, node: ast.While, env: _Counters) -> int | None:
        if node.orelse:
            return None
        loop_info = self._extract_counted_while(node, env)
        if loop_info is None:
            return None
        _, probe, limit, delta = loop_info
        assert isinstance(node.test, ast.Compare)
        trip_count = 0
        while self._compare_counted_while(probe, node.test.ops[0], limit):
            probe += delta
            trip_count += 1
            if trip_count > 10000:
                return None
        return trip_count

    def _extract_counted_while(
        self, node: ast.While, env: _Counters
    ) -> tuple[str, int, int, int] | None:
        test = node.test
        if (
            not isinstance(test, ast.Compare)
            or len(test.ops) != 1
            or not isinstance(
                test.ops[0], (ast.Lt, ast.LtE, ast.Gt, ast.GtE, ast.Eq, ast.NotEq)
            )
            or len(test.comparators) != 1
            or not isinstance(test.left, ast.Name)
            or test.left.id not in env
        ):
            return None
        limit = self._literal_int(test.comparators[0])
        if limit is None:
            return None
        update = self._extract_induction_delta(node.body, test.left.id)
        if update is None or not update[0]:
            return None
        name = test.left.id
        counter = env[name]
        if isinstance(counter, _TensorCounter):
            aliases = {key for key, value in env.items() if value is counter}
            # A write in the body cannot affect the initial test. Keep a
            # proven zero-trip loop out of runtime control flow entirely.
            if isinstance(node, ExtendedAST):
                node._counter_start = None
            uncertain = counter.escaped or any(
                self._captured_counter(key) for key in aliases
            )
            if not uncertain and self._compare_counted_while(
                counter.value, test.ops[0], limit
            ):
                if (aliases - {name}) & binding_names(node):
                    uncertain = True
                elif any(_escapes(node, key, self._call_reads) for key in aliases):
                    if isinstance(node, ExtendedAST):
                        node._counter_start = counter.value, frozenset(aliases)
                    uncertain = True
            if uncertain:
                counter.alias_sources.add(counter.initializer)
            for initializer in counter.alias_sources:
                if isinstance(initializer, ExtendedAST):
                    initializer._aliased_counter = True
            if uncertain:
                return None
            counter = counter.value
        return name, counter, limit, update[0]

    def _captured_counter(self, name: str) -> bool:
        # A device helper can pass a captured name to a method without
        # mentioning the counter at the call site.
        if self.func is None:
            return False
        for fn in self.func.body:
            if isinstance(fn, ast.FunctionDef) and isinstance(fn, ExtendedAST):
                local = self.func.definition.function_locals.get(
                    (fn.name, fn._location.lineno or 0), frozenset()
                )
                if name not in local and _escapes(fn, name, self._call_reads):
                    return True
        return False

    def _extract_induction_delta(
        self, body: list[ast.stmt], var_name: str
    ) -> tuple[int, ast.Assign | ast.AugAssign] | None:
        """Return the unique increment and its binding (rebinding or in-place)."""
        update = None
        for stmt in body:
            if any(isinstance(n, (ast.Break, ast.Continue)) for n in ast.walk(stmt)):
                return None
            if var_name not in binding_names(stmt):
                continue
            if (
                isinstance(stmt, ast.Assign)
                and len(stmt.targets) == 1
                and isinstance(stmt.targets[0], ast.Name)
                and stmt.targets[0].id == var_name
                and isinstance(stmt.value, ast.BinOp)
                and isinstance(stmt.value.left, ast.Name)
                and stmt.value.left.id == var_name
            ):
                op, value = stmt.value.op, stmt.value.right
            elif (
                isinstance(stmt, ast.AugAssign)
                and isinstance(stmt.target, ast.Name)
                and stmt.target.id == var_name
            ):
                op, value = stmt.op, stmt.value
            else:
                return None
            step = self._literal_int(value)
            if (
                step is None
                or update is not None
                or not isinstance(op, (ast.Add, ast.Sub))
            ):
                return None
            update = (step if isinstance(op, ast.Add) else -step, stmt)
        return update

    def _compare_counted_while(self, current: int, op: ast.cmpop, limit: int) -> bool:
        if isinstance(op, ast.Lt):
            return current < limit
        if isinstance(op, ast.LtE):
            return current <= limit
        if isinstance(op, ast.Gt):
            return current > limit
        if isinstance(op, ast.GtE):
            return current >= limit
        if isinstance(op, ast.Eq):
            return current == limit
        assert isinstance(op, ast.NotEq)
        return current != limit

    def _literal_int(self, node: ast.AST) -> int | None:
        if isinstance(node, ast.Constant) and isinstance(node.value, int):
            return node.value
        if isinstance(node, ast.Call):
            if (
                isinstance(node.func, ast.Attribute)
                and isinstance(node.func.value, ast.Name)
                and node.func.value.id == "torch"
                and node.func.attr == "zeros"
                and node.args
                and isinstance(node.args[0], ast.List)
                and len(node.args[0].elts) == 0
            ):
                return 0
        return None

    def _update_known_scalars(
        self, env: _Counters, stmt: ast.stmt, *, typed: bool = False
    ) -> None:
        if (
            typed
            and isinstance(stmt, ast.While)
            and isinstance(stmt, ExtendedAST)
            and stmt._counted_while_trips is not None
        ):
            # A later loop can start where this one finished.
            for index in range(stmt._counted_while_trips):
                for child in static_step(stmt, index).body:
                    self._update_known_scalars(env, child, typed=True)
            return
        source = stmt.value if isinstance(stmt, ast.Assign) else None
        if (
            typed
            and isinstance(source, ast.Attribute)
            and isinstance(source, ExtendedAST)
            and isinstance(source._type_info, TensorAttributeType)
            and _tensor_call_reads(
                getattr_static(torch.Tensor, source.attr, None), result_read=True
            )
        ):
            # A saved read-only method still holds its receiver. Check
            # every use, including passing the method to another helper.
            source = source.value
        if (
            isinstance(stmt, ast.Assign)
            and len(stmt.targets) == 1
            and isinstance(stmt.targets[0], ast.Name)
            and isinstance(source, ast.Name)
            and isinstance(other := env.get(source.id), _TensorCounter)
        ):
            other.alias_sources.add(other.initializer)
            env[stmt.targets[0].id] = other
            return
        if (
            env
            and isinstance(stmt, ast.Assign)
            and len(stmt.targets) == 1
            and isinstance(target := stmt.targets[0], ast.Tuple)
            and isinstance(stmt.value, (ast.Tuple, ast.List))
            and len(target.elts) == len(stmt.value.elts)
            and all(isinstance(t, ast.Name) for t in target.elts)
            and all(isinstance(v, (ast.Name, ast.Constant)) for v in stmt.value.elts)
        ):
            # Unpacking names just hands on their references. Evaluate
            # every RHS first so a swap keeps both original counters.
            held = [
                env.get(v.id) if isinstance(v, ast.Name) else None
                for v in stmt.value.elts
            ]
            for item, value in zip(target.elts, held, strict=True):
                assert isinstance(item, ast.Name)
                if isinstance(value, _TensorCounter):
                    value.alias_sources.add(value.initializer)
                    env[item.id] = value
                else:
                    env.pop(item.id, None)
            return
        reads = self._typed_call_reads if typed else self._call_reads
        for name, counter in env.items():
            if isinstance(counter, _TensorCounter) and not counter.escaped:
                counter.escaped = _escapes(stmt, name, reads)
                if counter.escaped:
                    counter.alias_sources.add(counter.initializer)
        if (
            isinstance(stmt, ast.Assign)
            and len(stmt.targets) == 1
            and isinstance(stmt.targets[0], ast.Name)
            and (value := self._literal_int(stmt.value)) is not None
        ):
            env[stmt.targets[0].id] = (
                _TensorCounter(stmt.value)
                if isinstance(stmt.value, ast.Call)
                else value
            )
            return
        if not env:
            return
        written = env.keys() & binding_names(stmt)
        for name in written:
            # A retained display still executes its body once per element.
            # Preserve a proven increment (also for scalar tensor counters),
            # but never use a value from before an unknown write.
            if (
                isinstance(stmt, ast.For)
                and isinstance(stmt.iter, (ast.Tuple, ast.List))
                and not stmt.orelse
                and name not in target_names(stmt.target)
                and name not in binding_names(stmt.iter)
                and not any(isinstance(v, ast.Starred) for v in stmt.iter.elts)
            ):
                update = self._extract_induction_delta(stmt.body, name)
                count = len(stmt.iter.elts)
            else:
                update = self._extract_induction_delta([stmt], name)
                count = 1
            counter = env[name]
            if update is None:
                if isinstance(counter, _TensorCounter):
                    counter.escaped = True
                env.pop(name)
                continue
            if count == 0:
                continue
            delta, assignment = update
            delta *= count
            if isinstance(counter, _TensorCounter):
                # Applying one total per name loses the order in which a
                # display rebinds one alias and mutates another.
                if any(key != name and env.get(key) is counter for key in written):
                    counter.escaped = True
                if isinstance(assignment, ast.Assign):
                    env[name] = _TensorCounter(
                        assignment.value,
                        counter.value + delta,
                        counter.escaped,
                        counter.alias_sources,
                    )
                else:
                    counter.value += delta
            else:
                env[name] = counter + delta


def unroll_static_loops(func: HostFunction) -> None:
    unroller = StaticLoopUnroller(func)
    new_body = []
    for stmt in func.body:
        try:
            unrolled_stmts = unroller.visit(stmt)
        except CannotUnrollLoop:
            new_body.append(stmt)
        else:
            if isinstance(unrolled_stmts, list):
                new_body.extend(unrolled_stmts)
            else:
                new_body.append(unrolled_stmts)
    func.body = unroller.unroll_counted_whiles(new_body)
