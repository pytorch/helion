"""The float widenings of bfloat conversions of small integers
(``metal/exact_int_bf16.py``): on the AST the lane passes leave, and in
int4_gemm's 1-row scalar contraction."""

from __future__ import annotations

import ast

import pytest
import torch

import helion
from helion._compiler.metal.exact_int_bf16 import integer_buffer_ranges
from helion._compiler.metal.exact_int_bf16 import widen_exact_int_bf16
from helion._testing import import_example
from helion._testing import skipUnlessBackends
from helion._testing.metal import bf16_conversions_unread
from helion._testing.metal import render_msl

pytestmark = [pytest.mark.cpu_only, skipUnlessBackends(["metal"])]

#: int4_gemm's decode of a byte's two codes, as the scalar contraction
#: leaves it (``b`` holds int8 elements).
_DECODE = """
b_tile = tl.load(b + j, None)
v_0 = 15
v_1 = b_tile & v_0
v_2 = static_cast(int, v_1)
v_4 = v_2 >= 8
v_6 = v_2 - 16
b_lo = v_6 if v_4 else v_2
v_8 = b_tile >> 4
v_9 = static_cast(int, v_8)
"""


def _values(stmts: list[ast.stmt]) -> dict[str, str]:
    """Each assigned name's value, as source."""
    return {
        ast.unparse(stmt.targets[0]): ast.unparse(stmt.value)
        for stmt in stmts
        if isinstance(stmt, ast.Assign)
    }


def _widen(source: str, **buffers: torch.dtype) -> dict[str, str]:
    stmts = ast.parse(source).body
    return _values(widen_exact_int_bf16(stmts, integer_buffer_ranges(buffers)))


def test_widens_the_codes_of_a_byte() -> None:
    # Both conversions to bfloat, the scalar contraction's and a lane copy's:
    # each widening reads the code's float, the conversions stay for any
    # other reader.
    got = _widen(
        _DECODE
        + """
lo = static_cast(bfloat, static_cast(float, b_lo))
hi = helion_bf16_cast(static_cast(float, v_9))
dot = static_cast(float, a) * static_cast(float, lo) + static_cast(float, hi)
""",
        b=torch.int8,
    )
    assert got["dot"] == (
        "static_cast(float, a) * static_cast(float, b_lo) + static_cast(float, v_9)"
    )
    assert got["lo"] == "static_cast(bfloat, static_cast(float, b_lo))"


def test_ranges_follow_the_kernels_arithmetic() -> None:
    # Ranges inside 256 widen: a masked int8 load with an integer masked-off
    # value, a product, a negation, a cast of a float to char, a uint8
    # element, a test.  Past 256 or unknown they convert as before: a mask of
    # 511 over a negative value, an int32 element, a shift by a value that is
    # no constant, a float masked-off value, a float, and unsigned 32-bit
    # arithmetic, which wraps (a uint32 element's and a uint cast's).
    inside = ["m * 2", "-m", "static_cast(char, x)", "u", "m > 0"]
    outside = [
        "m & 511",
        "w",
        "m >> w",
        "f",
        "x",
        "(z & 1) - 200",
        "static_cast(uint, 0) - 256",
    ]
    lines = [
        "m = _helion_masked(tl.load(b + j), mask, 0)",
        "f = _helion_masked(tl.load(b + j), mask, 0.5)",
        "w = tl.load(c + j, None)",
        "u = tl.load(d + j, None)",
        "z = tl.load(g + j, None)",
        "x = static_cast(float, tl.load(e + j, None))",
    ]
    for i, case in enumerate(inside + outside):
        lines += [
            f"i_{i} = {case}",
            f"v_{i} = static_cast(bfloat, static_cast(float, i_{i}))",
            f"r_{i} = static_cast(float, v_{i})",
        ]
    got = _widen(
        "\n".join(lines),
        b=torch.int8,
        c=torch.int32,
        d=torch.uint8,
        e=torch.float32,
        g=torch.uint32,
    )
    for i, case in enumerate(inside + outside):
        read = f"i_{i}" if i < len(inside) else f"v_{i}"
        assert got[f"r_{i}"] == f"static_cast(float, {read})", case


def test_widens_only_names() -> None:
    # An integer the conversion computes in place reads a lane array's
    # element, which is written again before the widening: reading it there
    # would give 9, where the conversion converted 7.  It stays.
    got = _widen(
        """
a = _metal_lane_array("char", 1)
_metal_lane_put(a, 0, 7)
v = static_cast(bfloat, static_cast(float, static_cast(char, _metal_lane_get(a, 0))))
_metal_lane_put(a, 0, 9)
r = static_cast(float, v)
""",
    )
    assert got["r"] == "static_cast(float, v)"


def test_keeps_widenings_narrowed_again() -> None:
    # A staged tile's store of the bfloat code computes nothing in float.
    got = _widen(
        _DECODE
        + """
lo = static_cast(bfloat, static_cast(float, b_lo))
tile = static_cast(bfloat, static_cast(float, lo))
""",
        b=torch.int8,
    )
    assert got["tile"] == "static_cast(bfloat, static_cast(float, lo))"


def test_keeps_names_assigned_twice() -> None:
    # A loop's carry may hold another value where the widening reads it.
    got = _widen(
        """
k = 1
k = 2
v = static_cast(bfloat, static_cast(float, k))
r = static_cast(float, v)
""",
    )
    assert got["r"] == "static_cast(float, v)"


def test_int4_gemm_one_row() -> None:
    # The 1-row scalar contraction and its 4-column lane copies multiply
    # each code's float.
    kernel = helion.kernel(
        import_example("int4_gemm").matmul_bf16_int4.fn,
        backend="metal",
        static_shapes=True,
    )
    a = torch.randn(1, 256, dtype=torch.bfloat16)
    b = torch.randint(-128, 127, (128, 64), dtype=torch.int8)
    for config, lane in (
        (helion.Config(block_sizes=[8, 16, 16], metal_matmul="scalar"), ""),
        (
            helion.Config(
                block_sizes=[8, 16, 64],
                metal_matmul="scalar",
                num_threads=[8, 1, 16],
                num_warps=4,
            ),
            "__lane0",
        ),
    ):
        msl = render_msl(kernel, (a, b), config)
        # The products read the code's float, not its bfloat conversion's.
        assert f"* static_cast<float>(b_lo{lane}))" in msl, msl
        assert bf16_conversions_unread(msl, f"b_lo{lane}"), msl
