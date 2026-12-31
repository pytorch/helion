from __future__ import annotations

import ast
import contextlib
import dis
import inspect
import math
import operator
import types
from typing import TYPE_CHECKING
from typing import cast
from unittest.mock import patch

import torch
from torch._subclasses.fake_tensor import FakeTensor
from torch._subclasses.fake_tensor import FakeTensorMode

from .. import language as language_module
from .ast_extension import ExtendedAST
from .ast_extension import create
from .ast_extension import expr_from_string

if TYPE_CHECKING:
    from collections.abc import Callable
    from collections.abc import Iterator
    from collections.abc import Mapping
    from collections.abc import Sequence

    from torch._ops import OpOverload

    from .host_function import HostFunction


def materialize_host_reads(
    func: HostFunction, reads: dict[ast.AST, tuple[str, int | None]], reserved: set[str]
) -> None:
    """Evaluate each metadata expression once at its original host read."""

    # An observed value must be available to the launch in the outer
    # function. A nested local never is. Python also forbids assignment
    # expressions in the iterable part of a comprehension.
    for statement in func.body:
        for scope in ast.walk(statement):
            if not isinstance(
                scope,
                (
                    ast.DictComp,
                    ast.ListComp,
                    ast.GeneratorExp,
                    ast.FunctionDef,
                    ast.Lambda,
                ),
            ):
                continue
            # The iterable forbids a walrus. In a filter or element
            # it would bind only the last iteration's value, including
            # scalar reads. Only the materialized collection escapes.
            func.compiler_state.nested_reads.update(
                reads[child][0] for child in ast.walk(scope) if child in reads
            )

    class Materialize(ast.NodeTransformer):
        def visit(self, node: ast.AST) -> ast.AST:
            result = super().visit(node)
            assert isinstance(result, ast.AST)
            if node in reads:
                assert isinstance(node, ExtendedAST) and isinstance(result, ast.expr)
                with node:
                    name, rank = reads[node]
                    if rank is not None:
                        check = func.compiler_state.rank_check
                        if check is None:
                            check = "_helion_check_rank"
                            while check in reserved:
                                check += "_"
                            reserved.add(check)
                            func.compiler_state.rank_check = check
                        from .type_info import SequenceType

                        if name in func.compiler_state.selected_results:
                            # A different arm can return a non-tensor
                            # passed straight back to the caller.
                            source = ", 'selection'"
                        elif isinstance(node._type_info, SequenceType):
                            source = ", 'grid shape'"
                        else:
                            source = (
                                ", 'allocation'" if isinstance(node, ast.Call) else ""
                            )
                        result = expr_from_string(
                            f"{check}({{result}}, {rank}{source})",
                            result=result,
                        )
                    if name in func.compiler_state.nested_reads:
                        # A pure host use needs no observation. Check for
                        # actual reads of the temporary when emitting the
                        # launch, after the layout arguments are known.
                        return result
                    return create(
                        ast.NamedExpr,
                        target=create(
                            ast.Name,
                            id=name,
                            ctx=create(ast.Store),
                            _type_info=node._type_info,
                        ),
                        value=result,
                        _type_info=node._type_info,
                    )
            return result

    transform = Materialize()
    lines: list[ast.stmt] = []
    counter = 0
    for stmt in func.body:
        if isinstance(stmt, ast.For) and isinstance(stmt.iter, ast.Call):
            root = stmt.iter

            def capture_header(arg: ast.expr) -> ast.expr:
                nonlocal counter
                if not any(n in reads for n in ast.walk(arg)):
                    return arg
                assert isinstance(arg, ExtendedAST)
                with arg:
                    value = transform.visit(arg)
                    assert isinstance(value, ast.expr)
                    if isinstance(value, ast.NamedExpr) and isinstance(
                        value.target, ast.Name
                    ):
                        name = value.target.id
                        target = value.target
                        value = value.value
                    else:
                        name = f"_helion_range_header_{counter}"
                        counter += 1
                        while name in reserved:
                            name += "_"
                        reserved.add(name)
                        target = create(
                            ast.Name,
                            id=name,
                            ctx=create(ast.Store),
                            _type_info=arg._type_info,
                        )
                    lines.append(
                        create(
                            ast.Assign,
                            targets=[target],
                            value=value,
                            _compiler_inserted=True,
                        )
                    )
                    return create(
                        ast.Name,
                        id=name,
                        ctx=create(ast.Load),
                        _type_info=arg._type_info,
                    )

            root.args = [capture_header(arg) for arg in root.args]
            for keyword in root.keywords:
                keyword.value = capture_header(keyword.value)
            lines.append(stmt)
        else:
            updated = transform.visit(stmt)
            assert isinstance(updated, ast.stmt)
            lines.append(updated)
    func.body = lines


def range_scalar_needs_observation(value: object) -> bool:
    return (
        type(value) is int
        and abs(value) >= 2**52
        or type(value) is float
        and (abs(value) >= 2**52 or not value.is_integer())
    )


def _has_exact_type(value: object, *allowed: type) -> bool:
    return any(type(value) is cls for cls in allowed)


def _may_forward_range(fn: object) -> bool:
    if type(fn) is not types.FunctionType:
        return False
    names = fn.__code__.co_names
    return "arange" in names or any(
        dict.get(fn.__globals__, n) is torch.arange for n in names
    )


def _declared_range_keyword_defaults(
    fn: types.FunctionType,
) -> tuple[tuple[str, object], ...] | None:
    code = fn.__code__
    if code.co_kwonlyargcount == 0 or fn.__kwdefaults__ is None:
        return ()
    defaults = fn.__kwdefaults__
    if type(defaults) is not dict or any(type(key) is not str for key in defaults):
        return None
    names = code.co_varnames[
        code.co_argcount : code.co_argcount + code.co_kwonlyargcount
    ]
    return tuple((name, value) for name, value in defaults.items() if name in names)


def _range_wrapper_result(fn: object) -> str | None:
    """Recognize an actual native range in callee position, with a scalar or tensor return."""
    if type(fn) is not types.FunctionType or fn.__closure__ is not None:
        return None
    if (
        type(torch.arange) is not types.BuiltinFunctionType
        or torch.arange.__module__ != "torch"
        or operator.index.__module__ != "_operator"
    ):
        return None

    def lookup(name: str) -> object:
        return dict.get(fn.__globals__, name)

    if not _may_forward_range(fn):
        return None
    ins = [
        op
        for op in dis.get_instructions(fn)
        if op.opname not in ("RESUME", "NOP", "PRECALL")
    ]
    calls = ("CALL", "CALL_KW", "CALL_FUNCTION", "CALL_FUNCTION_KW", "CALL_METHOD")

    def callee(i: int) -> tuple[object, int]:
        if i < len(ins) and ins[i].opname == "PUSH_NULL":
            i += 1
        if i >= len(ins) or ins[i].opname != "LOAD_GLOBAL":
            return None, i
        value = lookup(ins[i].argval)
        i += 1
        if value is torch or value is operator:
            if i >= len(ins) or ins[i].opname not in ("LOAD_METHOD", "LOAD_ATTR"):
                return None, i
            value = vars(value).get(ins[i].argval)
            i += 1
        # CPython 3.13+ can place its call marker after the module attribute.
        if i < len(ins) and ins[i].opname == "PUSH_NULL":
            i += 1
        return value, i

    fn_value, i = callee(0)
    # The legacy shape retry may first check one input's Python index.
    if fn_value is operator.index:
        if (
            i + 2 >= len(ins)
            or ins[i].opname not in ("LOAD_FAST", "LOAD_FAST_BORROW")
            or ins[i + 1].opname not in calls
            or ins[i + 1].arg != 1
            or ins[i + 2].opname != "POP_TOP"
        ):
            return None
        fn_value, i = callee(i + 3)
    if fn_value is not torch.arange:
        return None
    keyword_defaults = _declared_range_keyword_defaults(fn)
    if keyword_defaults is None or (
        fn.__defaults__ is not None and type(fn.__defaults__) is not tuple
    ):
        return None
    if any(
        not _has_exact_type(
            v, int, float, bool, str, type(None), torch.dtype, torch.device
        )
        for v in (*(fn.__defaults__ or ()), *(v for _, v in keyword_defaults))
    ):
        return None

    if any(
        type(v) is tuple and any(type(k) is str and k == "out" for k in v)
        for v in fn.__code__.co_consts
    ):
        return None
    while i < len(ins) and ins[i].opname not in calls:
        op = ins[i]
        i += 1
        if op.opname == "LOAD_GLOBAL":
            # A second call target cannot be pushed among the factory operands.
            if dis.stack_effect(op.opcode, op.arg) > 1:
                return None
            value = lookup(op.argval)
            if value is torch:
                if (
                    i >= len(ins)
                    or ins[i].opname != "LOAD_ATTR"
                    or type(vars(torch).get(ins[i].argval)) is not torch.dtype
                ):
                    return None
                i += 1
            elif not _has_exact_type(
                value, int, float, bool, torch.device, torch.dtype
            ):
                return None
        elif op.opname not in (
            "LOAD_FAST",
            "LOAD_FAST_BORROW",
            "LOAD_FAST_LOAD_FAST",
            "LOAD_FAST_BORROW_LOAD_FAST_BORROW",
            "LOAD_SMALL_INT",
            "LOAD_CONST",
            "KW_NAMES",
        ):
            return None
    if i >= len(ins):
        return None
    tail = ins[i + 1 :]
    if len(tail) == 1 and tail[0].opname == "RETURN_VALUE":
        return "tensor"
    if (
        len(tail) == 3
        and tail[0].opname in ("LOAD_METHOD", "LOAD_ATTR")
        and tail[0].argval == "numel"
        and tail[1].opname in calls
        and tail[1].arg == 0
        and tail[2].opname == "RETURN_VALUE"
    ):
        return "scalar"
    return None


def _range_operands_need_observation(
    fn: types.FunctionType, positional: int, keywords: set[str | None]
) -> bool:
    if any(range_scalar_needs_observation(v) for v in fn.__code__.co_consts) or any(
        op.opname == "LOAD_GLOBAL"
        and range_scalar_needs_observation(dict.get(fn.__globals__, op.argval))
        for op in dis.get_instructions(fn)
    ):
        return True
    params = fn.__code__.co_varnames[: fn.__code__.co_argcount]
    defaults = fn.__defaults__ or ()
    first = len(params) - len(defaults)
    return any(
        i >= positional
        and params[i] not in keywords
        and range_scalar_needs_observation(value)
        for i, value in enumerate(defaults, first)
    ) or any(
        name not in keywords and range_scalar_needs_observation(value)
        for name, value in _declared_range_keyword_defaults(fn) or ()
    )


def shape_only_range_calls(
    func: HostFunction, observed: set[ast.AST]
) -> dict[ast.AST, str]:
    """Find fresh ranges in host shape computations that can use runtime extents.

    The host expressions consume only metadata and compile-time inputs.
    New tensor geometry enters device code through indexed reads/writes.
    An opaque host use or a register shape derived from the range keeps the
    installed FakeTensor behavior for that binding.
    """
    globals_ = func.fn.__globals__
    if (
        type(torch.arange) is not types.BuiltinFunctionType
        or torch.arange.__module__ != "torch"
    ):
        return {}
    if "arange" not in func.fn.__code__.co_names and not any(
        (v := dict.get(globals_, name)) is torch.arange
        or type(v) is type
        or _may_forward_range(v)
        for name in func.fn.__code__.co_names
    ):
        return {}
    sites: dict[ast.AST, str] = {}
    named_sites: set[ast.AST] = set()

    def target(expr: ast.expr) -> object:
        if isinstance(expr, ast.Name):
            if dict.__contains__(globals_, expr.id):
                return dict.get(globals_, expr.id)
            namespace = func.fn.__builtins__
            return dict.get(namespace, expr.id) if type(namespace) is dict else None
        if isinstance(expr, ast.Attribute) and isinstance(expr.value, ast.Name):
            owner = dict.get(globals_, expr.value.id)
            if owner is torch or owner is language_module:
                return vars(owner).get(expr.attr)
        return None

    # Input shapes and placement properties can change on a cached call.
    env = {}
    for name, value in func.params.arguments.items():
        if _has_exact_type(value, torch.Tensor, FakeTensor):
            env[name] = "input"
        elif _has_exact_type(value, tuple, list) and all(
            _has_exact_type(t, torch.Tensor, FakeTensor) for t in value
        ):
            env[name] = "inputs"
        elif name in func.constexpr_args and _has_exact_type(
            value,
            int,
            bool,
            float,
            str,
            type(None),
            torch.device,
            torch.dtype,
        ):
            env[name] = (
                "constant" if _has_exact_type(value, int, float, bool) else "literal"
            )
        else:
            return {}

    def kind(node: ast.AST, names: dict[str, str]) -> str | None:
        if isinstance(node, ast.Constant):
            return (
                "constant"
                if _has_exact_type(node.value, int, float, bool)
                else "literal"
            )
        if isinstance(node, ast.Name):
            tag = names.get(node.id)
            return None if tag == "unknown" else tag
        if isinstance(node, (ast.List, ast.Tuple)):
            values = [kind(item, names) for item in node.elts]
            if all(v == "constant" for v in values):
                return "fixed_shape"
            return (
                "shape"
                if all(v in ("constant", "extent", "input_extent") for v in values)
                else None
            )
        if isinstance(node, (ast.BinOp, ast.UnaryOp, ast.Compare, ast.BoolOp)):
            values = [
                kind(part, names)
                for part in ast.iter_child_nodes(node)
                if isinstance(part, ast.expr)
            ]
            if values and all(v == "constant" for v in values):
                return "constant"
            if isinstance(node, ast.Compare) and all(
                v in ("constant", "literal") for v in values
            ):
                return "constant"
            if (
                (
                    isinstance(node, ast.BinOp)
                    and isinstance(
                        node.op, (ast.Add, ast.Sub, ast.Mult, ast.FloorDiv, ast.Mod)
                    )
                )
                or (
                    isinstance(node, ast.UnaryOp)
                    and isinstance(node.op, (ast.UAdd, ast.USub))
                )
            ) and all(v in ("constant", "extent", "input_extent") for v in values):
                return "extent"
            return None
        if isinstance(node, ast.IfExp):
            if kind(node.test, names) != "constant":
                return None
            left, right = kind(node.body, names), kind(node.orelse, names)
            if left == right:
                return left
            if {left, right} <= {"constant", "literal", "metadata"}:
                return "metadata"
            return None
        if isinstance(node, ast.Subscript):
            container = kind(node.value, names)
            if kind(node.slice, names) == "constant":
                if container == "fixed_shape":
                    return "constant"
                if container in ("shape", "range_shape"):
                    return "extent"
                if container == "inputs":
                    return "input"
            return None
        if isinstance(node, ast.Attribute):
            if (
                isinstance(node.value, ast.Name)
                and type(owner := dict.get(globals_, node.value.id)) is type
            ):
                descriptor = inspect.getattr_static(owner, node.attr, None)
                method = inspect.getattr_static(type(descriptor), "__get__", None)
                if _range_wrapper_result(method) == "tensor":
                    sites[node] = "tensor"
                    if _range_operands_need_observation(method, 3, set()):
                        observed.add(node)
                    return "range"
            if type(target(node)) is torch.dtype:
                return "metadata"
            owner_kind = kind(node.value, names)
            if owner_kind in ("input", "tensor", "range", "range_output"):
                if node.attr in ("dtype", "device"):
                    return "metadata"
                if node.attr == "shape":
                    return (
                        "range_shape"
                        if owner_kind in ("range", "range_output")
                        else "shape"
                    )
            return None
        if (
            not isinstance(node, ast.Call)
            or any(isinstance(val, ast.Starred) for val in node.args)
            or any(k.arg is None or k.arg == "out" for k in node.keywords)
        ):
            return None
        fn = target(node.func)
        args = [kind(arg, names) for arg in node.args]
        kw = {item.arg: kind(item.value, names) for item in node.keywords}
        wrapper = "tensor" if fn is torch.arange else _range_wrapper_result(fn)
        if wrapper is not None:
            allowed = (
                ("constant", "literal", "metadata", "input_extent")
                if wrapper == "scalar"
                else ("constant", "literal", "metadata")
            )
            if not all(x in allowed for x in (*args, *kw.values())):
                return None
            sites[node] = wrapper
            if type(fn) is types.FunctionType and _range_operands_need_observation(
                fn, len(node.args), set(kw)
            ):
                observed.add(node)
            return "range" if wrapper == "tensor" else "extent"
        if (fn is float or fn is int) and args == ["constant"] and not kw:
            return "constant"
        if fn is torch.device:
            return (
                "metadata"
                if all(x in ("constant", "literal") for x in (*args, *kw.values()))
                else None
            )
        if any(fn is f for f in (torch.empty, torch.full, torch.ones, torch.zeros)):
            if not set(kw) <= {
                "dtype",
                "device",
                "size",
                "fill_value",
                "requires_grad",
            }:
                return None
            if any(
                k not in ("size", "fill_value")
                and v not in ("constant", "literal", "metadata")
                for k, v in kw.items()
            ):
                return None
            shape_kinds = (
                "extent",
                "input_extent",
                "shape",
                "range_shape",
                "fixed_shape",
                "constant",
            )
            if fn is torch.full:
                if len(args) > 2 or ("size" in kw and args):
                    return None
                if (
                    kw.get("size", args[0] if args else None) not in shape_kinds
                    or kw.get("fill_value", args[1] if len(args) > 1 else None)
                    != "constant"
                ):
                    return None
            elif "size" in kw:
                if args or kw["size"] not in shape_kinds:
                    return None
            elif not args or not all(arg in shape_kinds for arg in args):
                return None
            if "range_shape" in args or kw.get("size") == "range_shape":
                return "range_output"
            return "tensor"
        if isinstance(node.func, ast.Attribute) and kind(node.func.value, names) in (
            "input",
            "tensor",
            "range",
            "range_output",
        ):
            if (
                node.func.attr == "size"
                and not kw
                and len(args) <= 1
                and all(v == "constant" for v in args)
            ):
                return (
                    (
                        "input_extent"
                        if kind(node.func.value, names) == "input"
                        else "extent"
                    )
                    if args
                    else (
                        "range_shape"
                        if kind(node.func.value, names) in ("range", "range_output")
                        else "shape"
                    )
                )
            if node.func.attr == "numel" and not args and not kw:
                return "extent"
        return None

    def statements(body: list[ast.stmt], names: dict[str, str]) -> bool:
        for stmt in body:
            if (
                isinstance(stmt, ast.Expr)
                and isinstance(stmt.value, ast.Constant)
                and type(stmt.value.value) is str
            ):
                continue
            if isinstance(stmt, (ast.Assign, ast.AnnAssign)):
                targets = (
                    stmt.targets if isinstance(stmt, ast.Assign) else [stmt.target]
                )
                if stmt.value is None:
                    continue
                value = kind(stmt.value, names)
                if (
                    value == "inputs"
                    and len(targets) == 1
                    and isinstance(targets[0], (ast.Tuple, ast.List))
                ):
                    for item in targets[0].elts:
                        if not isinstance(item, ast.Name):
                            return False
                        names[item.id] = "input"
                    continue
                if value is None or not all(isinstance(t, ast.Name) for t in targets):
                    return False
                if stmt.value in sites:
                    named_sites.add(stmt.value)
                elif (
                    isinstance(stmt.value, ast.Call)
                    and isinstance(stmt.value.func, ast.Attribute)
                    and stmt.value.func.attr in ("size", "numel")
                    and stmt.value.func.value in sites
                ):
                    named_sites.add(stmt.value.func.value)
                for t in targets:
                    assert isinstance(t, ast.Name)
                    names[t.id] = value
            elif isinstance(stmt, ast.If):
                if kind(stmt.test, names) != "constant":
                    return False
                left, right = dict(names), dict(names)
                if not statements(stmt.body, left) or not statements(
                    stmt.orelse, right
                ):
                    return False
                names.clear()
                for name in left.keys() | right.keys():
                    lhs, rhs = left.get(name), right.get(name)
                    if lhs is not None and lhs == rhs:
                        names[name] = lhs
                    elif {lhs, rhs} <= {"input", "tensor", "range", "range_output"}:
                        names[name] = (
                            "range_output"
                            if lhs in ("range", "range_output")
                            or rhs in ("range", "range_output")
                            else "tensor"
                        )
                    elif {lhs, rhs} <= {"shape", "fixed_shape", "range_shape"}:
                        names[name] = (
                            "range_shape" if "range_shape" in (lhs, rhs) else "shape"
                        )
                    elif {lhs, rhs} <= {"constant", "input_extent", "extent"}:
                        names[name] = "extent"
                    else:
                        # A missing or incompatible local must never become an unrestricted name.
                        names[name] = "unknown"
            elif isinstance(stmt, ast.For):
                it = stmt.iter
                if not isinstance(it, ast.Call) or not (
                    target(it.func) is language_module.tile
                    or target(it.func) is language_module.grid
                ):
                    return False
                if not all(
                    kind(arg, names)
                    in ("constant", "extent", "input_extent", "shape", "fixed_shape")
                    or pos == 1
                    and isinstance(arg, ast.Constant)
                    and arg.value is None
                    for pos, arg in enumerate(it.args[:2])
                ):
                    return False
                if not all(
                    kind(arg, names) in ("constant", "fixed_shape")
                    or isinstance(arg, ast.Constant)
                    and arg.value is None
                    for arg in it.args[2:]
                ):
                    return False
                if not all(
                    k.arg in ("block_size", "step")
                    and (
                        kind(k.value, names) in ("constant", "fixed_shape")
                        or isinstance(k.value, ast.Constant)
                        and k.value.value is None
                    )
                    for k in it.keywords
                ):
                    return False
                # An argument to a local device operation can determine a
                # static allocation. Only tensor pointers, dtype, and device
                # may escape the host shape computation into the loop body.
                tile_reads: set[ast.Name] = set()
                for loop in ast.walk(stmt):
                    if not isinstance(loop, ast.For):
                        continue
                    bound = {
                        n.id
                        for n in ast.walk(loop.target)
                        if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Store)
                    }
                    for part in loop.body:
                        tile_reads.update(
                            n
                            for n in ast.walk(part)
                            if isinstance(n, ast.Name)
                            and isinstance(n.ctx, ast.Load)
                            and n.id in bound
                        )
                for child in stmt.body:
                    parents = {
                        x: n for n in ast.walk(child) for x in ast.iter_child_nodes(n)
                    }
                    for val in ast.walk(child):
                        if (
                            not isinstance(val, ast.Name)
                            or val in tile_reads
                            or not isinstance(val.ctx, ast.Load)
                        ):
                            continue
                        tag = names.get(val.id)
                        if tag == "unknown":
                            return False
                        # Device indexing fixes the rank. A whole range shape can
                        # acquire another rank when a cached host call is overridden.
                        if tag in ("range", "range_output"):
                            parent = parents.get(val)
                            if not (
                                isinstance(parent, ast.Attribute)
                                and parent.value is val
                                and parent.attr in ("dtype", "device")
                            ):
                                return False
                        if tag in ("extent", "shape", "range_shape"):
                            item: ast.AST = val
                            parent = parents.get(item)
                            while (
                                isinstance(parent, ast.BinOp)
                                and isinstance(
                                    parent.op,
                                    (ast.Add, ast.Sub, ast.Mult, ast.FloorDiv, ast.Mod),
                                )
                                or isinstance(parent, ast.UnaryOp)
                                and isinstance(parent.op, (ast.UAdd, ast.USub))
                            ):
                                item, parent = parent, parents.get(parent)
                            if tag != "extent" or not (
                                isinstance(parent, ast.Assign)
                                and parent.value is item
                                and all(
                                    isinstance(t, ast.Subscript) for t in parent.targets
                                )
                            ):
                                return False
                        if tag == "tensor":
                            parent = parents.get(val)
                            if not (
                                isinstance(parent, ast.Subscript)
                                and parent.value is val
                                or isinstance(parent, ast.Attribute)
                                and parent.value is val
                                and parent.attr in ("dtype", "device")
                            ):
                                return False
            elif isinstance(stmt, ast.Return):
                if stmt.value is not None and any(
                    isinstance(n, ast.Name) and names.get(n.id) == "unknown"
                    for n in ast.walk(stmt.value)
                ):
                    return False
                if stmt.value is not None and not all(
                    isinstance(
                        n, (ast.Name, ast.Load, ast.Tuple, ast.List, ast.Constant)
                    )
                    for n in ast.walk(stmt.value)
                ):
                    return False
            else:
                return False
        return True

    return sites if statements(func.body, env) and set(sites) == named_sites else {}


_FRESH_ARANGE = (
    torch.ops.aten.arange.default,
    torch.ops.aten.arange.start,
    torch.ops.aten.arange.start_step,
)
_MUTATING_ARANGE = (torch.ops.aten.arange.out, torch.ops.aten.arange.start_out)
_ARANGE_INTEGERS = (torch.uint8, torch.int8, torch.int16, torch.int32)
_ARANGE_DTYPES = (
    *_ARANGE_INTEGERS,
    torch.int64,
    torch.float16,
    torch.bfloat16,
    torch.float32,
    torch.float64,
)


def _native_arange_operand_fits_int64(start: bool | float) -> bool:
    if type(start) is float and start == float(2**63):
        # Some installed C10 builds allow the rounded double upper bound.
        with torch._C._DisableTorchDispatch(), torch._C.DisableTorchFunction():
            try:
                torch.ops.aten.scalar_tensor.default(
                    start, dtype=torch.int64, device=torch.device("cpu")
                )
            except RuntimeError:
                return False
        return True
    return -(2**63) <= start <= 2**63 - 1


def _arange_size_requires_a_large_allocation(count: float) -> bool:
    # ATen checks its double size against zero and double(INT64_MAX).
    return 4096 < float(count) <= float(2**63 - 1)


def _small_native_size(
    func: OpOverload, args: Sequence[object], dtype: torch.dtype
) -> int | None:
    """Ask ATen about an otherwise rejected range only when the output is small.

    Bound the floating count and both the signed-width and mathematical integer
    numerators. ATen rejects out-of-range sizes before it allocates.
    """
    start, end, step = (
        (0, args[0], 1)
        if len(args) == 1
        else (args[0], args[1], args[2] if len(args) == 3 else 1)
    )
    operands = cast(
        "tuple[int | bool | float, int | bool | float, int | bool | float]",
        (start, end, step),
    )
    first, last, stride = map(float, operands)
    distance = last - first
    if not stride or not all(map(math.isfinite, (distance, stride))):
        return None
    ratio = distance / stride
    if not math.isfinite(ratio) or _arange_size_requires_a_large_allocation(
        math.ceil(ratio)
    ):
        return None
    # Floating and narrow integral output sizes use binary64. Only int64
    # can use a signed integral accumulator on the supported Torch builds.
    if dtype == torch.int64:
        if not all(_native_arange_operand_fits_int64(v) for v in operands):
            return None
        integers = tuple(map(int, operands))
        # On builds accepting double(INT64_MAX), all occurrences undergo the
        # same signed conversion. Check each possible native convention.
        upper_bounds = (-(2**63), 2**63 - 1) if 2**63 in integers else (2**63 - 1,)
        for upper in upper_bounds:
            integer_start, integer_end, integer_step = (
                upper if v == 2**63 else v for v in integers
            )
            if integer_step:
                wide = (
                    integer_end
                    - integer_start
                    + integer_step
                    - (1 if integer_step > 0 else -1)
                )
                word = (wide + 2**63) % (2**64) - 2**63
                for numerator in (wide, word):
                    if (numerator < 0) == (integer_step < 0):
                        count = abs(numerator) // abs(integer_step)
                        if _arange_size_requires_a_large_allocation(count):
                            return None
    with torch._C._DisableTorchDispatch(), torch._C.DisableTorchFunction():
        try:
            return cast(
                "torch.Tensor", func(*args, dtype=dtype, device=torch.device("cpu"))
            ).numel()
        except (RuntimeError, ValueError, OverflowError):
            return None


@contextlib.contextmanager
def observe_shape_only_arange(
    mode: FakeTensorMode,
    on_host: Callable[[], bool],
    observe_extent: Callable[[int], None],
) -> Iterator[None]:
    """Identify fresh host ranges whose executed and Meta extents can differ."""
    dispatch = mode.dispatch

    def observe(
        func: OpOverload,
        types: Sequence[type],
        args: Sequence[object],
        kwargs: Mapping[str, object],
    ) -> object:
        if func in _MUTATING_ARANGE:
            # The installed out= decomposition can itself invoke a fresh range.
            with patch.object(mode, "dispatch", dispatch):
                return dispatch(func, types, args, kwargs)
        if func not in _FRESH_ARANGE or not on_host():
            return dispatch(func, types, args, kwargs)
        dtype = kwargs.get("dtype")
        if dtype is None:
            dtype = (
                torch.get_default_dtype()
                if any(type(value) is float for value in args)
                else torch.int64
            )
        device = kwargs.get("device")
        if (
            dtype not in _ARANGE_DTYPES
            or isinstance(device, torch.device)
            and device.type not in ("cpu", "cuda", "meta")
            or not all(type(value) in (int, float, bool) for value in args)
        ):
            # At these integral magnitudes the signed numerator fits and the
            # binary64 division cannot round a noninteger quotient to an integer.
            return dispatch(func, types, args, kwargs)
        concrete = cast("Sequence[int | float]", args)
        if all(
            abs(value) <= 2**20
            and (isinstance(value, int) or float(value).is_integer())
            for value in concrete
        ):
            return dispatch(func, types, args, kwargs)
        dtype = cast("torch.dtype", dtype)
        with patch.object(mode, "dispatch", dispatch):
            real_mode = mode.propagate_real_tensors
            with patch.object(mode, "propagate_real_tensors", False):
                try:
                    installed = cast("FakeTensor", dispatch(func, types, args, kwargs))
                except RuntimeError as original:
                    if isinstance(device, torch.device) and device.type == "meta":
                        raise
                    reason = str(original)
                    zero_step = "step must be nonzero" in reason
                    packed_operand = any(
                        f"prims::iota() Expected a value of type 'int' for argument '{arg}'"
                        in reason
                        for arg in ("start", "step")
                    )
                    if not (zero_step or packed_operand) and not any(
                        message in reason
                        for message in (
                            "invalid size",
                            "inconsistent with step sign",
                            "cannot be converted to type int64_t without overflow",
                        )
                    ):
                        raise
                    count = None
                    if (
                        (zero_step or packed_operand)
                        and dtype in _ARANGE_INTEGERS
                        and len(concrete) >= 2
                    ):
                        start, end = concrete[:2]
                        step = concrete[2] if len(concrete) == 3 else 1
                        if (
                            step
                            and (
                                packed_operand or type(step) is float and abs(step) < 1
                            )
                            and all(math.isfinite(float(v)) for v in concrete)
                            and _native_arange_operand_fits_int64(start)
                            and _native_arange_operand_fits_int64(step)
                        ):
                            quotient = (float(end) - float(start)) / step
                            if math.isfinite(quotient) and 0 <= quotient <= 2**63 - 1:
                                count = math.ceil(quotient)
                    if count is None:
                        count = _small_native_size(func, args, dtype)
                    if count is None:
                        raise
                    installed = cast(
                        "FakeTensor",
                        dispatch(
                            torch.ops.aten.empty.memory_format,
                            types,
                            ([count],),
                            {**kwargs, "dtype": dtype},
                        ),
                    )
            # Keep the installed fake for ordinary Python computation. The
            # caller gives its actual emitted extent an origin at the shape use.
            observe_extent(installed.numel())
            if not real_mode:
                return installed
            # Debug propagation must retain values and physical pin/storage.
            real = installed.real_tensor
            if real is None:
                real = cast("torch.Tensor", func(*args, **kwargs))
            result = mode.fake_tensor_converter.from_meta_and_device(
                mode, torch.empty_like(real, device="meta"), real.device
            )
            result.real_tensor = real
            return result

    with patch.object(mode, "dispatch", observe):
        yield
