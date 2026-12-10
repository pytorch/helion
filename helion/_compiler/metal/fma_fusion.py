"""Fuse a floating multiply into the add that consumes it, as ``metal::fma``.

PyTorch and MLX compile shaders in safe math mode, where Metal keeps every
``a * b + c`` a multiply and an add; Triton and nvcc contract them by default.
``#pragma clang fp contract(fast)`` would too, but Metal then also fuses
across an explicit narrowing (``float(half(a * b)) + c`` becomes one fma),
dropping a rounding the kernel asked for.  So the fusion happens here, on the
generated statements: a product of names or literals, used once, by an add in
the same block, with neither operand reassigned in between, and all three
operands inferred one type, ``float`` or ``half`` (index math, bfloat and
mixed types keep their operators).  A half fma rounds once where the
multiply and add round twice, as Triton's and nvcc's contraction of half
arithmetic does.
"""

from __future__ import annotations

import ast
from collections import Counter
from typing import TYPE_CHECKING

from .lane_fold import tl_load
from .msl_expr import PHILOX_UNIFORM

if TYPE_CHECKING:
    from collections.abc import Mapping

FLOAT = "float"
#: The types whose multiply-adds fuse: the three operands share one of them.
FUSED_TYPES = frozenset({FLOAT, "half"})
_SCALAR_TYPES = frozenset(
    {"float", "half", "bfloat", "int", "uint", "short", "long", "bool"}
)

#: Calls whose result has their first argument's type.
_SAME_TYPE_CALLS = frozenset(
    {
        "exp",
        "exp2",
        "log",
        "log2",
        "sqrt",
        "rsqrt",
        "abs",
        "fabs",
        "tanh",
        "sin",
        "cos",
        "max",
        "min",
        "fmax",
        "fmin",
        "floor",
        "ceil",
        "fma",
    }
)


def fuse_multiply_adds(
    stmts: list[ast.stmt], types: Mapping[str, str]
) -> list[ast.stmt]:
    """Rewrite ``t = a * b; ...; u = t + c`` (or ``c + t``) to
    ``u = metal::fma(a, b, c)`` throughout *stmts*, dropping ``t``.  *types*
    maps each buffer and scalar parameter to its MSL element type."""
    uses = Counter(
        node.id
        for stmt in stmts
        for node in ast.walk(stmt)
        if isinstance(node, ast.Name) and isinstance(node.ctx, ast.Load)
    )
    assigned = Counter(
        node.id
        for stmt in stmts
        for node in ast.walk(stmt)
        if isinstance(node, ast.Name) and isinstance(node.ctx, ast.Store)
    )
    return _fuse_block(stmts, uses, assigned, dict(types))


def _fuse_block(
    stmts: list[ast.stmt],
    uses: Counter[str],
    assigned: Counter[str],
    env: dict[str, str],
) -> list[ast.stmt]:
    # Each fusable product's statement, value and type.
    products: dict[str, tuple[int, ast.BinOp, str]] = {}
    dropped: set[int] = set()
    for i, stmt in enumerate(stmts):
        new_product: tuple[str, ast.BinOp, str] | None = None
        if isinstance(stmt, (ast.For, ast.If)):
            stmt.body = _fuse_block(stmt.body, uses, assigned, env)
            stmt.orelse = _fuse_block(stmt.orelse, uses, assigned, env)
        if isinstance(stmt, ast.Assign) and len(stmt.targets) == 1:
            target, value = stmt.targets[0], stmt.value
            if isinstance(value, ast.BinOp) and isinstance(value.op, ast.Add):
                for product, other in (
                    (value.left, value.right),
                    (value.right, value.left),
                ):
                    if (
                        isinstance(product, ast.Name)
                        and product.id in products
                        and _type(other, env) == products[product.id][2]
                    ):
                        j, mul, _ = products.pop(product.id)
                        stmt.value = ast.Call(
                            func=ast.Attribute(
                                value=ast.Name(id="metal", ctx=ast.Load()),
                                attr="fma",
                                ctx=ast.Load(),
                            ),
                            args=[mul.left, mul.right, other],
                            keywords=[],
                        )
                        dropped.add(j)
                        break
            if isinstance(target, ast.Name):
                # MSL fixes a name's type where ``auto`` declares it; one
                # assigned values of two types has no one type here.  A lane
                # array's declaration names its element type.
                typed = _lane_array_type(stmt.value) or _type(stmt.value, env) or ""
                env[target.id] = typed if env.get(target.id, typed) == typed else ""
                if (
                    isinstance(value, ast.BinOp)
                    and isinstance(value.op, ast.Mult)
                    and all(
                        isinstance(x, (ast.Name, ast.Constant))
                        for x in (value.left, value.right)
                    )
                    and (kind := _type(value.left, env)) is not None
                    and kind in FUSED_TYPES
                    and _type(value.right, env) == kind
                    and uses[target.id] == 1
                    and assigned[target.id] == 1
                ):
                    new_product = target.id, value, kind
        # A product whose operands this statement reassigns, or which it
        # reads or writes itself, can no longer move.
        written = _assigned_names(stmt)
        loaded = _loaded_names(stmt)
        for name, (_, mul, _) in list(products.items()):
            if written & _loaded_names(mul) or name in loaded | written:
                del products[name]
        if new_product is not None:
            name, value, kind = new_product
            products[name] = (i, value, kind)
    return [stmt for i, stmt in enumerate(stmts) if i not in dropped]


def _type(node: ast.expr, env: Mapping[str, str]) -> str | None:
    """The MSL scalar type *node* evaluates to, where it is evident."""
    if isinstance(node, ast.Name):
        return env.get(node.id) or None
    if isinstance(node, ast.Constant):
        if isinstance(node.value, float):
            return FLOAT  # a float literal beside a float stays float
        return None
    if isinstance(node, ast.Subscript) and isinstance(node.value, ast.Name):
        return env.get(node.value.id) or None
    if isinstance(node, ast.IfExp):
        body, orelse = _type(node.body, env), _type(node.orelse, env)
        if _is_lane_get(node.body) and _is_int_literal(node.orelse):
            # A loads-first lane's element or its load's fill
            # (``mpp_matmul._loads_first``): the literal converts to the
            # element's type.
            return body
        return body if body == orelse else None
    if isinstance(node, ast.BinOp) and isinstance(
        node.op, (ast.Add, ast.Sub, ast.Mult, ast.Div)
    ):
        left, right = _type(node.left, env), _type(node.right, env)
        return left if left == right else None
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.USub):
        return _type(node.operand, env)
    if (load := tl_load(node)) is not None:
        # tl.load(buf + offset, ...): an element of buf, or the fill of a
        # masked-off one, converted to it.
        ptr = load.args[0]
        if isinstance(ptr, ast.BinOp) and isinstance(ptr.left, ast.Name):
            return env.get(ptr.left.id) or None
        return None
    if isinstance(node, ast.Call) and node.args:
        func = node.func
        if (
            isinstance(func, ast.Attribute)
            and isinstance(func.value, ast.Attribute)
            and func.value.attr in ("precise", "fast")
            and isinstance(func.value.value, ast.Name)
            and func.value.value.id == "metal"
        ):
            # metal::precise and metal::fast declare float overloads only: a
            # half argument converts to float and the result is float, which
            # a half multiply-add must not take as one of its operands.
            return FLOAT
        name = func.attr if isinstance(func, ast.Attribute) else None
        if isinstance(func, ast.Name):
            name = func.id
        first = node.args[0]
        if name == LANE_GET and isinstance(first, ast.Name):
            # An element of a lane array (``_metal_lane_array``), whose type
            # the array's declaration recorded.
            return env.get(first.id) or None
        if name in ("static_cast", "as_type") and isinstance(first, ast.Name):
            return first.id
        if name == PHILOX_UNIFORM:  # the uniform draw returns a float
            return FLOAT
        if isinstance(func, ast.Name) and name in _SCALAR_TYPES:  # float(0.0)
            return name
        if name in _SAME_TYPE_CALLS:
            return _type(first, env)
    return None


#: A lane array's declaration and element read (``lane_fold``).
LANE_ARRAY = "_metal_lane_array"
LANE_GET = "_metal_lane_get"


def _lane_array_type(value: ast.expr) -> str | None:
    """The element type of a ``_metal_lane_array('half', n)`` declaration."""
    if (
        isinstance(value, ast.Call)
        and isinstance(value.func, ast.Name)
        and value.func.id == LANE_ARRAY
        and value.args
        and isinstance(value.args[0], ast.Constant)
        and isinstance(value.args[0].value, str)
    ):
        return value.args[0].value
    return None


def _is_lane_get(node: ast.expr) -> bool:
    return (
        isinstance(node, ast.Call)
        and isinstance(node.func, ast.Name)
        and node.func.id == LANE_GET
    )


def _is_int_literal(node: ast.expr) -> bool:
    return isinstance(node, ast.Constant) and type(node.value) is int


def _assigned_names(stmt: ast.stmt) -> set[str]:
    return {
        n.id
        for n in ast.walk(stmt)
        if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Store)
    }


def _loaded_names(node: ast.AST) -> set[str]:
    return {
        n.id
        for n in ast.walk(node)
        if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Load)
    }
