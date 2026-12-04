"""Integer index forms over the lanes of one V-aligned chunk.

An unrolled masked persistent row (``CutePersistentReductionEmitter.
_plan_unrolled_masked_row``) walks each thread's chunks of V consecutive
indices, each starting at a multiple of V.  An access of the row is one
packet when its flat index steps by one over a chunk's lanes from a multiple
of V, which a de-linearized NCHW index such as ``784 * c + 100352 * (r //
784) + r % 784`` does when V divides 784: no lane crosses a multiple of 784.
A comparison of such an index with a multiple of V holds for every lane of
the chunk exactly when it holds at the first.

``chunk_lane_form`` classifies an expression as ``u + step * e`` over the
chunk's lane offsets ``e``, with ``u`` one value for the chunk and its
residue modulo V where known.  Every rule is an integer identity, of any
sign: floor division (the DSL's ``//``) and the Python remainder
(``_cute_python_mod``) by a positive multiple of V of a unit-step operand
starting at a multiple of V are the chunk's quotient and the chunk's
remainder plus ``e``.  CuTe's own ``%`` truncates and is no such form.
"""

from __future__ import annotations

import ast
from typing import TYPE_CHECKING

from ..ast_read_writes import ReadWrites

if TYPE_CHECKING:
    from collections.abc import Mapping

# Deeper definition chains are not followed.
_MAX_DEPTH = 64
_INTEGER_CASTS = ("cutlass.Int32", "cutlass.Int64")


def chunk_lane_form(
    node: ast.AST,
    index_name: str,
    vec_width: int,
    definitions: Mapping[str, ast.expr],
    depth: int = 0,
) -> tuple[int, int | None] | None:
    """``(step, residue)`` of an integer index expression over the lanes of
    one chunk of ``vec_width`` indices starting at a multiple of the width:
    ``index_name`` names the lane's index ``b + e`` (``b`` the chunk's first
    index, ``e`` below the width), and the expression is ``u + step * e``
    where ``u`` is one value for the whole chunk and ``u % vec_width ==
    residue`` (None: unknown).  None when the expression is no such form.
    Other names are read through ``definitions``; a name without one is one
    value for the chunk."""
    # A cycle of definitions (``a = b + i``, ``b = a``) is cut off.
    if depth > _MAX_DEPTH:
        return None
    if isinstance(node, ast.Name):
        if node.id == index_name:
            return 1, 0
        definition = definitions.get(node.id)
        if definition is None:
            return 0, None
        form = chunk_lane_form(
            definition, index_name, vec_width, definitions, depth + 1
        )
        if form is None and not reads_name(
            definition, index_name, definitions, depth + 1
        ):
            # A definition beyond these rules that does not read the index
            # is one value for the chunk.
            return 0, None
        return form
    if isinstance(node, ast.Constant) and type(node.value) is int:
        return 0, node.value % vec_width
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.USub):
        form = chunk_lane_form(
            node.operand, index_name, vec_width, definitions, depth + 1
        )
        if form is None:
            return None
        return -form[0], None if form[1] is None else -form[1] % vec_width
    if isinstance(node, ast.Call) and not node.keywords:
        func = ast.unparse(node.func)
        if func in _INTEGER_CASTS and len(node.args) == 1:
            return chunk_lane_form(
                node.args[0], index_name, vec_width, definitions, depth + 1
            )
        if func == "_cute_python_mod" and len(node.args) == 2:
            return _remainder_form(
                node.args[0], node.args[1], index_name, vec_width, definitions, depth
            )
    # Any other call (``abs(i)``) is no form.  CuTe's ``%`` (``arith.remsi``)
    # takes the dividend's sign: only the Python remainder the index lowering
    # emits is a floor remainder.
    if not isinstance(node, ast.BinOp) or isinstance(node.op, ast.Mod):
        return None
    left = chunk_lane_form(node.left, index_name, vec_width, definitions, depth + 1)
    right = chunk_lane_form(node.right, index_name, vec_width, definitions, depth + 1)
    if left is None or right is None:
        return None
    if isinstance(node.op, (ast.Add, ast.Sub)):
        sign = 1 if isinstance(node.op, ast.Add) else -1
        residue = (
            None
            if left[1] is None or right[1] is None
            else (left[1] + sign * right[1]) % vec_width
        )
        return left[0] + sign * right[0], residue
    if isinstance(node.op, ast.Mult):
        if left[0] or right[0]:
            # The other factor must be a constant (``i * 8``): of two
            # lane-dependent factors (``i * i``, the other has a step too) or
            # an unknown one (``i * n``) the product is no form.
            scale = chunk_constant(
                node.right if left[0] else node.left, definitions, depth
            )
            if scale is None:
                return None
            step, residue = left if left[0] else right
            return (
                step * scale,
                None if residue is None else residue * scale % vec_width,
            )
        if left[1] == 0 or right[1] == 0:
            return 0, 0
        if left[1] is None or right[1] is None:
            return 0, None
        return 0, left[1] * right[1] % vec_width
    if isinstance(node.op, ast.FloorDiv):
        divisor = chunk_constant(node.right, definitions, depth)
        if right[0] or divisor is None or divisor <= 0:
            return None
        # ``i // 16`` is one value per chunk of 8 lanes; ``i // 12`` and
        # ``(2 * i) // 16`` vary within one.
        if left[0] == 0 or (left == (1, 0) and divisor % vec_width == 0):
            return 0, None
    return None


def _remainder_form(
    dividend: ast.AST,
    divisor_node: ast.AST,
    index_name: str,
    vec_width: int,
    definitions: Mapping[str, ast.expr],
    depth: int,
) -> tuple[int, int | None] | None:
    """``chunk_lane_form`` of the floor remainder ``dividend % divisor``."""
    divisor = chunk_constant(divisor_node, definitions, depth)
    form = chunk_lane_form(dividend, index_name, vec_width, definitions, depth + 1)
    if form is None or divisor is None or divisor <= 0:
        return None
    # A chunk value's remainder keeps its residue by a multiple of the width
    # (``_cute_python_mod(24, 16)``) and loses it by another divisor.
    if form[0] == 0:
        return 0, form[1] if divisor % vec_width == 0 else None
    if form == (1, 0) and divisor % vec_width == 0:
        return 1, 0
    return None


def chunk_constant(
    node: ast.AST, definitions: Mapping[str, ast.expr], depth: int = 0
) -> int | None:
    """The integer constant ``node`` spells, through integer casts and
    ``definitions``."""
    while depth <= _MAX_DEPTH:
        if isinstance(node, ast.Constant) and type(node.value) is int:
            return node.value
        if isinstance(node, ast.Name) and node.id in definitions:
            node = definitions[node.id]
        elif (
            isinstance(node, ast.Call)
            and not node.keywords
            and len(node.args) == 1
            and ast.unparse(node.func) in _INTEGER_CASTS
        ):
            node = node.args[0]
        else:
            return None
        depth += 1
    return None


def reads_name(
    node: ast.AST, name: str, definitions: Mapping[str, ast.expr], depth: int = 0
) -> bool:
    """Whether ``node`` reads ``name``, through ``definitions``."""
    # Through a cycle of definitions the name may be read: the safe answer.
    if depth > _MAX_DEPTH:
        return True
    for read in ReadWrites.from_ast(node).reads:
        if read == name or (
            read in definitions
            and reads_name(definitions[read], name, definitions, depth + 1)
        ):
            return True
    return False


def chunk_uniform_compare(node: ast.Compare, index_name: str, vec_width: int) -> bool:
    """Whether the comparison ``node`` holds for every lane of a chunk exactly
    when it holds at its first lane: ``x < bound`` or ``x >= bound`` (either
    way round) where ``x`` steps by one over the chunk from a multiple of
    the width and ``bound`` is one value for the chunk, a multiple of the
    width: no lane reaches the next multiple."""
    # A chained compare (``i < 16 < 32``) is no one bound.
    if len(node.ops) != 1 or len(node.comparators) != 1:
        return False
    op = node.ops[0]
    left = chunk_lane_form(node.left, index_name, vec_width, {})
    right = chunk_lane_form(node.comparators[0], index_name, vec_width, {})
    if left is None or right is None:
        return False
    # ``x < bound`` / ``x >= bound`` with the index on the left, or
    # ``bound > x`` / ``bound <= x`` with it on the right.
    if isinstance(op, (ast.Lt, ast.GtE)):
        varying, bound = left, right
    elif isinstance(op, (ast.Gt, ast.LtE)):
        varying, bound = right, left
    else:
        # ``i == 16`` holds in one lane of the chunk at most.
        return False
    return varying == (1, 0) and bound == (0, 0)
