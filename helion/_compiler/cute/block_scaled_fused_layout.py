"""Exact equivalence checks for compiler-proved, overflow-safe packed addresses."""

from __future__ import annotations

import ast
from functools import lru_cache
from typing import TYPE_CHECKING
from typing import cast

import sympy

from ...runtime.cute.strided_reads import read_prefix
from .mxfp8_prepare import blocked_scale_position

if TYPE_CHECKING:
    from collections.abc import Callable

    import torch

_ROW, _GROUP = sympy.symbols("row group", integer=True, nonnegative=True)


@lru_cache(maxsize=256)
def _recipe(expression: str) -> sympy.Expr | None:
    """An exact form for the overflow-checked addresses from _prepare_operand.

    Do not infer an identity from sampled rows or K groups. Keep only affine
    sums, integer scaling, and floor/modulo by a positive integer. This
    fragment covers the physical data pitches and scale swizzle. A different
    or unrecognized expression uses the ordinary preparation kernel.
    """

    def visit(node: ast.AST) -> sympy.Expr | None:
        if isinstance(node, ast.Name):
            return {"row": _ROW, "group": _GROUP}.get(node.id)
        if isinstance(node, ast.Constant) and type(node.value) is int:
            return sympy.Integer(node.value)
        if (
            isinstance(node, ast.Call)
            and len(node.args) == 1
            and not node.keywords
            and isinstance(node.func, ast.Attribute)
            and node.func.attr in ("Int32", "Int64")
            and isinstance(node.func.value, ast.Name)
            and node.func.value.id == "cutlass"
        ):
            # render_integer_recipe already proved every intermediate within
            # the represented width, including explicit narrowing casts.
            return visit(node.args[0])
        if not isinstance(node, ast.BinOp):
            return None
        left, right = visit(node.left), visit(node.right)
        if left is None or right is None:
            return None
        if isinstance(node.op, ast.Add):
            return sympy.Add(left, right)
        if isinstance(node.op, ast.Sub):
            return sympy.Add(left, sympy.Mul(-1, right))
        if isinstance(node.op, ast.Mult) and (
            isinstance(left, sympy.Integer) or isinstance(right, sympy.Integer)
        ):
            return sympy.expand_mul(sympy.Mul(left, right))
        if isinstance(right, sympy.Integer) and right > 0:
            if isinstance(node.op, ast.FloorDiv):
                # The two common bit-field spellings are equal for integer
                # x: (x % (q*d)) // d == (x // d) % q. Canonicalize only
                # with an exact positive integer quotient; never sample.
                if isinstance(left, sympy.Mod):
                    x, modulus = left.args
                    if (
                        isinstance(modulus, sympy.Integer)
                        and modulus > 0
                        and modulus % right == 0
                    ):
                        return cast(
                            "sympy.Expr",
                            sympy.Mod(
                                sympy.floor(
                                    sympy.Mul(x, sympy.Rational(1, int(right)))
                                ),
                                int(modulus) // int(right),
                            ),
                        )
                return cast(
                    "sympy.Expr",
                    sympy.floor(sympy.Mul(left, sympy.Rational(1, int(right)))),
                )
            if isinstance(node.op, ast.Mod):
                return cast("sympy.Expr", sympy.Mod(left, right))
        return None

    return visit(ast.parse(expression, mode="eval").body)


def direct_or_transposed_mode(
    byte_addresses: tuple[str, ...], rows: int, groups: int
) -> tuple[str, int] | None:
    """Prove all eight addresses have one aligned direct or transposed pitch."""
    if len(byte_addresses) != 8:
        return None
    addresses = [_recipe(address) for address in byte_addresses]
    if any(address is None for address in addresses):
        return None
    actual = [address for address in addresses if address is not None]
    row = sympy.Integer(0) if rows == 1 else _ROW
    group = sympy.Integer(0) if groups == 1 else _GROUP
    if rows == 1 or groups == 1:
        actual = [addr.xreplace({_ROW: row, _GROUP: group}) for addr in actual]
    row_stride = (
        actual[0].coeff(_ROW)
        if rows > 1
        else sympy.Integer((groups * 8 + 15) // 16 * 16)
    )
    if (
        isinstance(row_stride, sympy.Integer)
        and 0 < row_stride < 1 << 40
        and row_stride % 16 == 0
        and all(
            expr == sympy.Add(sympy.Mul(row, row_stride), sympy.Mul(group, 8), b)
            for b, expr in enumerate(actual)
        )
    ):
        return "direct", int(row_stride)
    kbyte_stride = actual[1].subs({_ROW: 0, _GROUP: 0})
    if (
        isinstance(kbyte_stride, sympy.Integer)
        and 0 < kbyte_stride < 1 << 40
        and kbyte_stride % 16 == 0
        and all(
            expr
            == sympy.Add(
                sympy.Mul(group, 8, kbyte_stride), sympy.Mul(b, kbyte_stride), row
            )
            for b, expr in enumerate(actual)
        )
    ):
        return "transpose", int(kbyte_stride)
    return None


def contiguous_scale_prefix(
    tensor: torch.Tensor, resolve: Callable[[object], int | None]
) -> int:
    """Consecutive elements starting at the first element of this scale view.

    Each sorted stride can extend the covered interval only when it begins
    inside or immediately after it. A larger stride leaves a real hole; no
    later (larger) stride can fill that hole. This covers dense permutations,
    expanded read-only scales, a complete first slab of a gapped view, and
    singleton axes. An unknown extent is not a proof.
    """
    axes = []
    for size, stride in zip(tensor.shape, tensor.stride(), strict=True):
        dim, step = resolve(size), resolve(stride)
        if dim is None or step is None or dim <= 0 or step < 0:
            return 0
        if dim > 1:
            axes.append((step, dim))
    span, _ = read_prefix(axes)
    return span


def has_blocked_scales(
    scale_address: str, scale_span: int, padded_rows: int, padded_groups: int
) -> bool:
    if scale_span < padded_rows * padded_groups:
        return False
    expected = _recipe(blocked_scale_position(0, "row", "group", padded_groups))
    return expected is not None and _recipe(scale_address) == expected
