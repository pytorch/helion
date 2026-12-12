"""Integer constants retain the eager scalar conversion before comparison."""

from __future__ import annotations

import ast
import operator

import cutlass
import pytest
import torch
from torch._inductor.codegen.cutedsl.cutedsl_op_overrides import CuteDSLOpOverrides

import helion
from helion._testing import cpu_render_target
from helion._testing.cute_codegen import cpu_bind
from helion._testing.cute_integer_literals import integer_literal_comparisons
from helion._testing.cute_integer_literals import integer_literal_inputs

pytestmark = pytest.mark.cpu_only


def test_out_of_range_int32_constants_match_eager_comparisons() -> None:
    # Six comparisons over neighboring limits and multiple wraps exercise the
    # scalar conversion, without compiling a kernel for every combination.
    literals = (2**31, -(2**31) - 1, 2**32 - 1, 2**32, 2**32 + 1, -(2**32) - 1)
    comparisons = (
        operator.lt,
        operator.le,
        operator.eq,
        operator.ne,
        operator.ge,
        operator.gt,
    )
    values = integer_literal_inputs(torch.device("cpu"))
    with cpu_render_target():
        bound = cpu_bind(integer_literal_comparisons, (values,))
        overrides = bound.env.backend.inductor_op_overrides()
        for literal in literals:
            expression = overrides.constant(literal, torch.int32)
            scalar = eval(expression, {"cutlass": cutlass})
            for compare in comparisons:
                actual = torch.tensor(
                    [bool(compare(cutlass.Int32(int(x)), scalar).value) for x in values]
                )
                expected = compare(values, literal)
                torch.testing.assert_close(actual, expected)
                reverse = torch.tensor(
                    [bool(compare(scalar, cutlass.Int32(int(x))).value) for x in values]
                )
                torch.testing.assert_close(reverse, compare(literal, values))


@pytest.mark.parametrize("dtype", [torch.uint16, torch.uint32], ids=str)
def test_unsigned_constants_match_eager(dtype: torch.dtype) -> None:
    """Eager converts a literal to the tensor's dtype before ``==``, ``!=``
    and ``*``: one outside the dtype wraps (``x_uint32 == 2**32`` is true at
    zero).  The DSL types a literal outside Int32 as Int64 and a uint16
    one as Int32, so it compared the values and widened the product.  Eager
    has no ordering comparison for these dtypes."""
    info = torch.iinfo(dtype)
    cute_type = cutlass.Uint16 if dtype == torch.uint16 else cutlass.Uint32
    half = info.max // 2 + 1
    values = torch.tensor(
        [0, 1, 5, half - 1, half, half + 1, info.max - 1, info.max], dtype=dtype
    )
    outside = (-1, -half, info.max + 1, info.max + 6, 2**40, 2**40 + 5)
    inside = (0, 1, 3, half - 1, half, info.max)
    with cpu_render_target():
        bound = cpu_bind(
            integer_literal_comparisons, (torch.empty(37, dtype=torch.int32),)
        )
        overrides = bound.env.backend.inductor_op_overrides()
        for literal in (*outside, *inside):
            with bound.env:
                text = overrides.constant(literal, dtype)
            scalar = eval(text, {"cutlass": cutlass})
            for compare in (operator.eq, operator.ne):
                actual = torch.tensor(
                    [bool(compare(cute_type(int(x)), scalar).value) for x in values]
                )
                torch.testing.assert_close(actual, compare(values, literal))
            products = torch.tensor(
                [bool((cute_type(int(x)) * scalar == 1).value) for x in values]
            )
            torch.testing.assert_close(products, values * literal == 1)


def test_int64_large_scalar_domain_already_matches_eager() -> None:
    values = torch.tensor([-(2**63), -1, 0, 1, 2**63 - 1], dtype=torch.int64)
    with cpu_render_target():
        bound = cpu_bind(integer_literal_comparisons, (values,))
        overrides = bound.env.backend.inductor_op_overrides()
        for literal in (-(2**63), 2**63 - 1, 2**63, 2**64 - 1):
            expression = overrides.constant(literal, torch.int64)
            assert expression == CuteDSLOpOverrides.constant(literal, torch.int64)
            scalar = eval(expression, {"cutlass": cutlass})
            for compare in (
                operator.lt,
                operator.le,
                operator.eq,
                operator.ne,
                operator.ge,
                operator.gt,
            ):
                actual = torch.tensor(
                    [bool(compare(cutlass.Int64(int(x)), scalar).value) for x in values]
                )
                torch.testing.assert_close(actual, compare(values, literal))


@pytest.mark.parametrize("dtype", [torch.int32, torch.uint32], ids=str)
def test_literals_that_int32_holds_keep_their_expression(dtype: torch.dtype) -> None:
    with cpu_render_target():
        bound = cpu_bind(
            integer_literal_comparisons, (torch.empty(37, dtype=torch.int32),)
        )
        overrides = bound.env.backend.inductor_op_overrides()
        for literal in (-(2**31), -1, 0, 1, 2**31 - 1):
            before = CuteDSLOpOverrides.constant(literal, dtype)
            with bound.env:
                after = overrides.constant(literal, dtype)
            assert ast.dump(ast.parse(after, mode="eval")) == ast.dump(
                ast.parse(before, mode="eval")
            )


def test_generic_render_has_no_out_of_range_int32_constants() -> None:
    with cpu_render_target():
        bound = cpu_bind(
            integer_literal_comparisons, (torch.empty(37, dtype=torch.int32),)
        )
        source = bound.to_code(helion.Config(block_sizes=[32]))
    tree = ast.parse(source)
    parents = {
        child: node for node in ast.walk(tree) for child in ast.iter_child_nodes(node)
    }
    constants = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Constant) and type(node.value) is int:
            parent = parents.get(node)
            constants.add(
                -node.value
                if isinstance(parent, ast.UnaryOp) and isinstance(parent.op, ast.USub)
                else node.value
            )
    assert all(-(2**31) <= value < 2**31 for value in constants)
