from __future__ import annotations

import math
from types import SimpleNamespace
from unittest.mock import Mock
from unittest.mock import patch

import pytest
import sympy
import torch
from torch.utils._sympy.functions import CeilToInt
from torch.utils._sympy.functions import FloatPow
from torch.utils._sympy.functions import FloatTrueDiv
from torch.utils._sympy.functions import FloorDiv
from torch.utils._sympy.functions import FloorToInt
from torch.utils._sympy.functions import OpaqueUnaryFn_exp
from torch.utils._sympy.functions import OpaqueUnaryFn_sin
from torch.utils._sympy.functions import OpaqueUnaryFn_sqrt
from torch.utils._sympy.functions import PythonMod
from torch.utils._sympy.functions import RoundDecimal
from torch.utils._sympy.functions import RoundToInt
from torch.utils._sympy.functions import ToFloat
from torch.utils._sympy.functions import TruncToFloat
from torch.utils._sympy.functions import TruncToInt

import helion
from helion import exc
from helion._compiler.compile_environment import CompileEnvironment
from helion._compiler.cute.printer import HelionCutePrinter
from helion._compiler.cute.printer import cute_texpr
from helion._compiler.device_function import DeviceFunction
from helion._compiler.host_function import FloatSymbol
from helion._compiler.triton.printer import HelionTritonPrinter
from helion._testing import TestCase
from helion._testing import onlyBackends
from helion._testing.cute_codegen import cpu_bind
from helion._testing.host_scalars import REFUSED_ROUNDINGS
import helion.language as hl

pytestmark = pytest.mark.cpu_only


@onlyBackends(["triton"])
class TestHelionTritonPrinter(TestCase):
    """Tests for the HelionTritonPrinter class."""

    def test_print_ToFloat(self):
        """Test that ToFloat expressions are printed correctly."""
        printer = HelionTritonPrinter()

        # A symbolic integer becomes a floating expression.
        x = sympy.Symbol("x", integer=True)
        value = eval(printer.doprint(ToFloat(x)), {"x": 7})
        self.assertEqual(value, 7.0)
        self.assertIs(type(value), float)

        # Complex expression
        y = sympy.Symbol("y", integer=True)
        result = printer.doprint(ToFloat(x + y))
        self.assertNotIn("ToFloat", result)
        self.assertIn("0.0", result)

        # Concrete integer: ToFloat(5) simplifies to 5.0
        result = printer.doprint(ToFloat(sympy.Integer(5)))
        self.assertNotIn("ToFloat", result)
        self.assertEqual(float(result), 5.0)

    def test_print_Float(self):
        """Test that Float expressions are printed as raw literals."""
        printer = HelionTritonPrinter()

        # Non-symbolic floats should print as raw numeric literals (not tl.full)
        for val in [math.pi, 0.0, -2.5]:
            result = printer.doprint(sympy.Float(val))
            self.assertNotIn("tl.full", result)
            self.assertAlmostEqual(float(result), val)

    def test_print_FloorDiv_constexpr(self):
        """Test that FloorDiv with constexpr LHS prints as // operator.

        This is required for TMA tensor descriptors which need compile-time
        constant block shapes. When the LHS is a constexpr argument (like a
        block size), we must emit `lhs // rhs` instead of
        `triton_helpers.div_floor_integer(lhs, rhs)` so Triton can evaluate
        the expression at compile time.
        """
        printer = HelionTritonPrinter()

        # LHS is constexpr -> use //
        mock_df = Mock(_constexpr_args={"_BLOCK_SIZE_0": None})
        with patch.object(DeviceFunction, "current", return_value=mock_df):
            block_size = sympy.Symbol("_BLOCK_SIZE_0", integer=True)
            expr = FloorDiv(block_size, 2)
            result = printer.doprint(expr)
            self.assertEqual(result, "_BLOCK_SIZE_0 // 2")

        # LHS is NOT constexpr -> fallback to triton_helpers
        mock_df = Mock(_constexpr_args={})
        with patch.object(DeviceFunction, "current", return_value=mock_df):
            x = sympy.Symbol("x", integer=True)
            expr = FloorDiv(x, 2)
            result = printer.doprint(expr)
            self.assertIn("div_floor_integer", result)


@onlyBackends(["triton"])
@pytest.mark.parametrize("printer_type", [HelionTritonPrinter, HelionCutePrinter])
def test_float_conversion_remains_grouped_in_parent_arithmetic(printer_type):
    x, y = sympy.symbols("x y", integer=True)
    expressions = (
        FloatTrueDiv(ToFloat(x), ToFloat(y)),
        ToFloat(x + y) / 2,
        3 - ToFloat(x + y),
        ToFloat(x + y) ** 2,
    )
    # Both scalar printers share ToFloat; division, subtraction and power put
    # the conversion in different precedence contexts. Test emitted semantics.
    for expression in expressions:
        code = printer_type().doprint(expression)
        actual = eval(code, {"x": 7, "y": 2})
        expected = float(expression.subs({x: 7, y: 2}))
        assert actual == expected, (expression, code, actual, expected)


# What a CuTe module calls, as Python: a scalar's conversions and
# ``cute.math``'s roundings.
_CUTE_NAMES = {
    "cutlass": SimpleNamespace(Int64=int, Float64=float),
    "cute": SimpleNamespace(
        math=SimpleNamespace(floor=math.floor, ceil=math.ceil, trunc=math.trunc)
    ),
}


@onlyBackends(["cute"])
def test_the_cute_printer_rounds_a_float_scalar_with_cute_math():
    # ``math.floor(s)`` of a float argument ``s`` was ``s``: SymPy dropped
    # the rounding while the symbol was named an integer.
    s = FloatSymbol("s")
    for function, python in (
        (FloorToInt, math.floor),
        (sympy.floor, math.floor),
        (CeilToInt, math.ceil),
        (sympy.ceiling, math.ceil),
        (TruncToInt, math.trunc),
    ):
        code = HelionCutePrinter().doprint(function(s))
        assert code.startswith("cutlass.Int64(cute.math."), code
        for value in (7.2, -7.2, 2.5, -2.5, 125.0, 0.0):
            rounded = eval(code, {**_CUTE_NAMES, "s": value})
            assert rounded == python(value), (code, value)
            assert type(rounded) is int
    # A rounding that Inductor's Triton printer wrote
    # (``triton_helpers.rounding_to_int(s / 0.1, tl.int64, 'floor')``, names
    # that a CuTe module does not have) stays an error, by name: of a
    # quotient, of an integer's float, and ``round`` of anything.
    n = sympy.Symbol("n", integer=True)
    for expression in (
        FloorToInt(FloatTrueDiv(s, sympy.Float(0.1))),
        TruncToInt(FloatTrueDiv(s, FloatSymbol("r"))),
        CeilToInt(FloatTrueDiv(s, sympy.Float(0.1)) + 1),
        FloorToInt(ToFloat(n) * s),
        FloorToInt(sympy.Abs(s)),
        RoundToInt(s),
    ):
        with pytest.raises(exc.BackendUnsupported, match="scalar expression"):
            HelionCutePrinter().doprint(expression)
    # ``abs(s)`` was ``tl_math.abs(s)``.
    assert HelionCutePrinter().doprint(sympy.Abs(s)) == "abs(s)"


@onlyBackends(["cute"])
def test_the_cute_printer_refuses_what_it_would_print_as_triton_text():
    # A function with no CuTe form is Inductor's Triton text, which failed
    # only when the kernel was compiled, with a NameError.
    s, r = sympy.symbols("s r", real=True)
    for expression in (
        # The parent prints these with ``tl``, ``libdevice`` and
        # ``triton_helpers`` names.
        OpaqueUnaryFn_sqrt(s),
        OpaqueUnaryFn_sin(s),
        RoundDecimal(s, 2),
        # The parent refuses the power itself, for the backend of a compile
        # environment: it is refused ahead of it.
        FloatPow(s, r),
        # No printer has a form for this one: sympy prints its class name.
        OpaqueUnaryFn_exp(s),
    ):
        with pytest.raises(exc.BackendUnsupported, match="scalar expression"):
            HelionCutePrinter().doprint(expression)
    # Inside a larger expression too.
    with pytest.raises(exc.BackendUnsupported, match="scalar expression"):
        HelionCutePrinter().doprint(1 + 2 * OpaqueUnaryFn_sqrt(s))
    # Where a kernel is compiled too, for a form that the parent prints with
    # the compile environment's float type: ``TruncToFloat`` is Inductor's
    # ``triton_helpers.trunc_to_float(s, <float type>)``.
    with (
        CompileEnvironment(torch.device("cpu"), helion.Settings(backend="cute")),
        pytest.raises(
            exc.BackendUnsupported, match=r"scalar expression TruncToFloat\(s\)"
        ),
    ):
        cute_texpr(TruncToFloat(s))
    # Whichever of a Triton kernel's modules the text names.
    for module in ("tl", "tl_math", "triton_helpers", "helion_triton_helpers"):
        with (
            patch.object(
                HelionCutePrinter,
                "_print_Abs",
                lambda self, expr, m=module: f"{m}.f(s)",
            ),
            pytest.raises(exc.BackendUnsupported, match="scalar expression"),
        ):
            HelionCutePrinter().doprint(sympy.Abs(s))


def _remainder_of_floats(x: torch.Tensor, s: float, r: float) -> torch.Tensor:
    out = torch.empty_like(x)
    for tile in hl.tile(x.size(0)):
        out[tile] = x[tile] + s % r
    return out


def _remainder_of_a_rounding(x: torch.Tensor, s: float, r: float) -> torch.Tensor:
    out = torch.empty_like(x)
    for tile in hl.tile(x.size(0)):
        out[tile] = x[tile] + math.floor(s) % 3
    return out


@onlyBackends(["cute"])
def test_the_remainder_of_float_scalars_is_refused():
    # The CuTe forms of a remainder are those of integers.  The DSL failed
    # on ``s % r`` of float scalars when it traced the kernel ("integer
    # modulo requires integer operands"): it is refused when it is printed.
    s, r = FloatSymbol("s"), FloatSymbol("r")
    n = sympy.Symbol("n", integer=True)
    for expression in (
        PythonMod(s, r),
        PythonMod(s, sympy.Integer(3)),
        FloorToInt(PythonMod(s, r)),
    ):
        with pytest.raises(exc.BackendUnsupported, match="scalar expression"):
            HelionCutePrinter().doprint(expression)
    # The remainder of integers is printed, that of a rounding too.
    remainder = HelionCutePrinter().doprint(PythonMod(n, sympy.Integer(3)))
    assert remainder == "_cute_python_mod(n, 3)"
    assert "cute.math.floor" in HelionCutePrinter().doprint(
        PythonMod(FloorToInt(s), sympy.Integer(3))
    )
    args = (torch.ones(8), 7.5, 2.0)
    with pytest.raises(exc.BackendUnsupported, match="scalar expression"):
        bound = cpu_bind(helion.kernel(_remainder_of_floats, static_shapes=True), args)
        bound.to_code(bound.config_spec.default_config())
    bound = cpu_bind(helion.kernel(_remainder_of_a_rounding, static_shapes=True), args)
    assert "cute.math.floor" in bound.to_code(bound.config_spec.default_config())


@onlyBackends(["cute"])
def test_a_rounding_that_was_triton_text_stays_refused():
    # Each of these kernels ended in a NameError for a Triton helper when
    # the DSL compiled it.  What the roundings would compute reads a float32
    # argument or divides in float32 (KNOWN_GAPS.md,
    # float-arguments-read-as-fp32): they are refused when the kernel's code
    # is made.
    for fn, scalars, expression in REFUSED_ROUNDINGS:
        with pytest.raises(
            exc.BackendUnsupported, match=rf"'cute'.*scalar expression {expression}\("
        ):
            bound = cpu_bind(
                helion.kernel(fn, static_shapes=True), (torch.ones(8), *scalars)
            )
            bound.to_code(bound.config_spec.default_config())


def _rounded_argument(x: torch.Tensor, s: float) -> torch.Tensor:
    out = torch.empty([3, x.size(0)], dtype=x.dtype, device=x.device)
    for tile in hl.tile(x.size(0)):
        out[0, tile] = x[tile] + abs(math.floor(s))
        out[1, tile] = x[tile] + (math.ceil(s) + 1)
        out[2, tile] = x[tile] + math.trunc(s * 2.0)
    return out


@onlyBackends(["cute"])
def test_a_rounding_of_the_argument_itself_is_in_the_kernel():
    # Without a CuTe form, ``math.floor(s)`` of a float argument is the
    # argument on a backend that does not run Triton's compiler, which was
    # right for a whole float only.  With the forms each rounding of the
    # argument is in the code: ``abs(math.floor(s))`` is not ``abs(s)``.
    bound = cpu_bind(
        helion.kernel(_rounded_argument, static_shapes=True), (torch.ones(8), -0.72)
    )
    code = bound.to_code(bound.config_spec.default_config())
    floor = "cutlass.Int64(cute.math.floor(cutlass.Float64(s)))"
    assert f"abs({floor})" in code
    assert "abs(s)" not in code
    assert "cutlass.Int64(cute.math.ceil(cutlass.Float64(s)))" in code
    # ``s * 2.0`` is a float that the host computes: the third row rounds
    # that argument.
    assert "cutlass.Int64(cute.math.trunc(cutlass.Float64(host_float)))" in code
    # No name of a Triton kernel's modules is left.
    for module in ("tl", "tl_math", "triton_helpers", "libdevice"):
        assert f"{module}." not in code.replace("cutlass.", "")


def _rounding_taken_by_floats(x: torch.Tensor, s: float) -> torch.Tensor:
    out = torch.zeros([3, x.size(0)], dtype=x.dtype, device=x.device)
    for tile in hl.tile(x.size(0)):
        out[0, tile] = x[tile] + math.floor(s)
        out[1, tile] = math.ceil(s)
        hl.atomic_add(out, [2, tile], math.trunc(s))
    return out


@onlyBackends(["cute"])
def test_a_float_takes_the_float_rounding():
    # A whole float from 2**63 is itself, and no Int64 holds it: an operand
    # of a float operation, a value stored to a float tensor and the value
    # of an atomic on one take the rounding as a float.  ``+ 0.0`` makes its
    # zero the +0.0 of Python's integer (``math.ceil(-0.25)``).
    bound = cpu_bind(
        helion.kernel(_rounding_taken_by_floats, static_shapes=True),
        (torch.ones(8), 1.5),
    )
    code = bound.to_code(bound.config_spec.default_config())
    assert "cutlass.Float32(cute.math.floor(cutlass.Float64(s)) + 0.0)" in code
    assert ".store(cutlass.Float32(cute.math.ceil(cutlass.Float64(s)) + 0.0))" in code
    assert "val=cutlass.Float32(cute.math.trunc(cutlass.Float64(s)) + 0.0)" in code
    # Integer arithmetic over a rounding stays the Int64 of it (KNOWN_GAPS.md,
    # float-rounded-past-int64).
    bound = cpu_bind(
        helion.kernel(_rounded_argument, static_shapes=True), (torch.ones(8), 1.5)
    )
    code = bound.to_code(bound.config_spec.default_config())
    assert "abs(cutlass.Int64(cute.math.floor(cutlass.Float64(s))))" in code


def _floor_division_by_a_literal(
    x: torch.Tensor, s: float, r: float, n: int
) -> torch.Tensor:
    out = torch.empty_like(x)
    for tile in hl.tile(x.size(0)):
        out[tile] = x[tile] + s // 0.1
    return out


def _floor_division_by_an_argument(
    x: torch.Tensor, s: float, r: float, n: int
) -> torch.Tensor:
    out = torch.empty_like(x)
    for tile in hl.tile(x.size(0)):
        out[tile] = x[tile] + s // r
    return out


def _floor_division_of_an_int(
    x: torch.Tensor, s: float, r: float, n: int
) -> torch.Tensor:
    out = torch.empty_like(x)
    for tile in hl.tile(x.size(0)):
        out[tile] = x[tile] + n // 0.1
    return out


def _floor_used_as_a_float(x: torch.Tensor, s: float, r: float, n: int) -> torch.Tensor:
    out = torch.empty_like(x)
    for tile in hl.tile(x.size(0)):
        out[tile] = x[tile] + math.floor(s / r) * 0.5
    return out


def _floor_of_a_floor_division(
    x: torch.Tensor, s: float, r: float, n: int
) -> torch.Tensor:
    out = torch.empty_like(x)
    for tile in hl.tile(x.size(0)):
        out[tile] = x[tile] + math.floor(s // r)
    return out


def _floor_of_a_quotient(x: torch.Tensor, s: float, r: float, n: int) -> torch.Tensor:
    out = torch.empty_like(x)
    for tile in hl.tile(x.size(0)):
        out[tile] = x[tile] + math.floor(s / r)
    return out


@onlyBackends(["cute"])
def test_the_floor_division_of_float_scalars_stays_refused():
    # ``s // r`` of float scalars is ``float(math.floor(s / r))`` to PyTorch:
    # the floor of the rounded quotient, 10.0 for ``1.0 // 0.1`` where Python
    # has 9.0.  Its kernel raised a NameError when the DSL compiled it, while
    # the floor printed Triton text.  The floor of a quotient has no CuTe
    # text either, so the form is refused when the kernel's code is made.
    s, r = FloatSymbol("s"), FloatSymbol("r")
    n = sympy.Symbol("n", integer=True)
    quotient = FloatTrueDiv(s, r)
    refused = r"scalar expression FloorToInt\(FloatTrueDiv"
    for expression in (
        ToFloat(FloorToInt(quotient)),
        ToFloat(sympy.floor(quotient)),
        2.0 * ToFloat(FloorToInt(FloatTrueDiv(ToFloat(n), sympy.Float(0.1)))),
    ):
        with pytest.raises(exc.BackendUnsupported, match="scalar expression"):
            HelionCutePrinter().doprint(expression)
    # The float of any other integer is printed: an integer argument's, and
    # the floor of a float scalar itself.
    assert HelionCutePrinter().doprint(ToFloat(n)) == "((n) + 0.0)"
    assert "cute.math.floor" in HelionCutePrinter().doprint(ToFloat(FloorToInt(s)))
    args = (torch.ones(8), 1.0, 0.1, 7)
    for fn in (
        _floor_division_by_a_literal,
        _floor_division_by_an_argument,
        _floor_division_of_an_int,
        # The floor used as a float builds the expression of ``s // r``.
        _floor_used_as_a_float,
        # An integer made from ``s // r`` holds its float.
        _floor_of_a_floor_division,
        # The floor itself, an integer.
        _floor_of_a_quotient,
    ):
        with pytest.raises(exc.BackendUnsupported, match=refused):
            bound = cpu_bind(helion.kernel(fn, static_shapes=True), args)
            bound.to_code(bound.config_spec.default_config())
