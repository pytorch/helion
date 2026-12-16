"""Host scalars in device code: what the printers write for them.

A kernel's ``float`` and ``int`` arguments, and what Python computes from
them, are symbols of an expression that device code evaluates.  The checks
bind on the CPU and read the generated code; ``test_misc.py`` runs the same
kernels on a GPU.
"""

from __future__ import annotations

import ast
import functools
import math
from types import SimpleNamespace
from typing import TYPE_CHECKING
from unittest.mock import patch

import pytest
import sympy
import torch
from torch._inductor.codegen.triton import TritonPrinter
from torch.fx.experimental.symbolic_shapes import ShapeEnv
from torch.utils._sympy.functions import CeilToInt
from torch.utils._sympy.functions import FloorDiv
from torch.utils._sympy.functions import FloorToInt
from torch.utils._sympy.functions import IntTrueDiv
from torch.utils._sympy.functions import PythonMod
from torch.utils._sympy.functions import RoundToInt
from torch.utils._sympy.functions import TruncToFloat
from torch.utils._sympy.functions import TruncToInt

import helion
from helion import exc
from helion._compiler.backend_registry import get_backend_class
from helion._compiler.compile_environment import CompileEnvironment
from helion._compiler.cute.printer import cute_texpr
from helion._compiler.flydsl.backend import FlyDSLBackend
from helion._compiler.host_function import FloatSymbol
from helion._compiler.host_function import named_symbol
from helion._compiler.metal.msl_ast_walker import _ast_expr_to_msl
from helion._compiler.metal.printer import _SignedIndexPrinter
from helion._compiler.metal.printer import metal_texpr
from helion._compiler.pallas.printer import pallas_texpr
from helion._compiler.triton import printer as triton_printer
from helion._testing import cpu_render_target
from helion._testing import onlyBackends
from helion._testing import skipIfRefEagerMark
from helion._testing import skipIfTileIR
from helion._testing import skipUnlessBackends
from helion._testing.cpu_generated_code import run_on_cpu
from helion._testing.cute_codegen import cpu_bind
from helion._testing.cute_codegen import forbid_cuda_work
from helion._testing.host_scalars import DECIMAL_ARGUMENTS
from helion._testing.host_scalars import REFUSED_ROUNDINGS
from helion._testing.host_scalars import extent_of_a_rounded_argument
from helion._testing.host_scalars import floats_computed_by_the_host
from helion._testing.host_scalars import floor_of_a_min_of_float_scalars
from helion._testing.host_scalars import floor_of_a_quotient
from helion._testing.host_scalars import floor_of_an_int_quotient
from helion._testing.host_scalars import index_bound_and_condition
from helion._testing.host_scalars import max_of_a_float_and_an_int
from helion._testing.host_scalars import min_and_max_of_int_scalars
from helion._testing.host_scalars import min_of_float_scalars
from helion._testing.host_scalars import power_computed_by_the_host
from helion._testing.host_scalars import power_of_arguments
from helion._testing.host_scalars import power_of_integer_arguments
from helion._testing.host_scalars import quotient_rounded_to_a_decimal
from helion._testing.host_scalars import rounded_and_compared
from helion._testing.host_scalars import rounded_by_the_host
from helion._testing.host_scalars import rounded_for_floats
from helion._testing.host_scalars import rounded_for_integers
from helion._testing.host_scalars import rounded_into_a_compare_and_swap
from helion._testing.host_scalars import rounded_into_an_atomic
from helion._testing.host_scalars import rounded_to_a_decimal
from helion._testing.host_scalars import rounded_to_the_nearest
from helion._testing.host_scalars import signed_arithmetic_beside_a_float
from helion._testing.host_scalars import square_of_an_integer_argument
from helion._testing.host_scalars import truncated_float_remainder
from helion._testing.host_scalars import truncated_int_quotient
import helion.language as hl
from helion.runtime.settings import _get_backend

if TYPE_CHECKING:
    from collections.abc import Callable
    from pathlib import Path

pytestmark = [
    pytest.mark.cpu_only,
    skipIfRefEagerMark("reads generated code, which ref mode does not build"),
]


def _code(fn: Callable[..., object], args: tuple[object, ...]) -> str:
    with cpu_render_target():
        bound = cpu_bind(helion.kernel(fn, static_shapes=True), args)
        return bound.to_code(bound.config_spec.default_config())


# PyTorch's functions and Inductor's printer differ between the PyTorch
# builds that CI runs, so what the installed one does is asked of it.
_ROUNDINGS = {"floor": FloorToInt, "ceil": CeilToInt, "trunc": TruncToInt}
_N, _M = sympy.symbols("n m", integer=True)
# Whether the rounding of an integer symbol is the symbol: the rounding that
# a kernel computed without while a float argument's symbol was named an
# integer.  A PyTorch that keeps it printed the rounding.
_DROPS_AN_INTEGER_S_ROUNDING = not isinstance(FloorToInt(_N), FloorToInt)
# Whether the truncation of a remainder is the remainder.
_DROPS_A_REMAINDER_S_TRUNCATION = not isinstance(
    TruncToInt(PythonMod(_N, _M)), TruncToInt
)


def _inductor_rounding(rounding: str, operand: str) -> str:
    """Inductor's text of ``operand`` rounded to an int64, as its printer
    writes it under the installed PyTorch: the call of its helper,
    ``triton_helpers.rounding_to_int``, or in a PyTorch without the helper
    the libdevice call that the helper makes for a float."""
    text = TritonPrinter().doprint(_ROUNDINGS[rounding](sympy.Symbol("operand")))
    return text.replace("operand", operand)


_TILEIR_KEEPS_THE_SCALAR = (
    "TileIR does not round a float scalar (it stays unrounded, or is a "
    "libdevice call that TileIR's compiler fails on): KNOWN_GAPS.md, "
    "float-scalar-rounding-without-libdevice"
)


@functools.cache
def _rounded_and_compared_code() -> str:
    return _code(rounded_and_compared, (torch.arange(8, dtype=torch.float32), 1.5))


@onlyBackends(["triton"])
@skipIfTileIR(_TILEIR_KEEPS_THE_SCALAR)
def test_a_float_argument_s_roundings_reach_the_code() -> None:
    # The argument's symbol was named as an integer, and a PyTorch that
    # takes the rounding of an integer symbol for the integer dropped it:
    # the kernel added 1.5 for ``math.floor(1.5)``.  (A PyTorch that keeps
    # it rounded the float32 argument.)  The scalar is widened before it is
    # rounded: libdevice's float32 floor and ceiling flush a subnormal on a
    # GPU.
    code = _rounded_and_compared_code()
    for rounding in ("floor", "ceil", "trunc"):
        # An operand among float tensors: the float rounding, whose zero
        # is the integer's +0.0 (the ceiling of -0.25 is -0.0 before the
        # sum).
        float_rounding = f"libdevice.{rounding}(tl.cast(s, tl.float64)) + 0.0"
        assert f"tl.cast({float_rounding}, tl.float32)" in code
    # ``-s`` is a value that the host computes and passes in.
    assert "libdevice.floor(tl.cast(host_float, tl.float64)) + 0.0" in code
    # Compared with an integer, the rounding is one, in Inductor's text for
    # the widened scalar.
    floor = _inductor_rounding("floor", "tl.cast(s, tl.float64)")
    assert f"gt = {floor} > 1" in code


@onlyBackends(["triton"])
@skipIfTileIR(_TILEIR_KEEPS_THE_SCALAR)
def test_a_float_takes_a_rounding_with_no_integer_in_between() -> None:
    # An int64 does not hold a whole float from 2**63, for which the kernel
    # was right while the rounding was dropped.  Where a float takes one
    # rounding of float scalars, it is the float rounding.
    x = torch.arange(8, dtype=torch.float32)
    code = _code(rounded_for_floats, (x, 1.5, 2.0))
    # A stored value, ``torch.where``'s number, an operand, and the rounding
    # of a remainder.
    ceiling = "libdevice.ceil(tl.cast(s, tl.float64)) + 0.0"
    floor = "libdevice.floor(tl.cast(s, tl.float64)) + 0.0"
    assert f", {ceiling}, None)" in code
    assert f"tl.full([], {floor}, tl.float32)" in code
    assert "tl.cast(libdevice.trunc(tl.cast(s, tl.float64)) + 0.0, tl.float32)" in code
    assert "mod = triton_helpers.remainder_integer(s, r)" in code
    remainder = "libdevice.floor(tl.cast(mod, tl.float64)) + 0.0"
    assert f"tl.cast({remainder}, tl.float32)" in code
    # ``masked_fill``'s number is the float of the rounding.
    assert f"tl.full([], {ceiling}, tl.float32)" in code
    # An atomic's value, and both values of a compare-and-swap, which has
    # a lowering of its own.
    code = _code(rounded_into_an_atomic, (x, 1.5))
    assert f"indices_0 * 1, {floor}, mask=" in code
    code = _code(rounded_into_a_compare_and_swap, (x, 1.5))
    assert f"tl.broadcast_to(tl.cast({floor}, tl.float32), " in code
    assert f"tl.broadcast_to(tl.cast({ceiling}, tl.float32), " in code
    # A rounding that a host statement computed is the host's number: the
    # host rounds the float64 argument, and the kernel has its float32.
    code = _code(rounded_by_the_host, (x, 1.5))
    assert "def _helion_rounded_by_the_host(x, out, ceiling, floor, s):" in code
    assert "v_0 = tl.cast(ceiling, tl.float32)" in code
    # The float of the host's rounding (``masked_fill``'s number) is the
    # float of that number, not a rounding of the kernel's own float32:
    # the kernel has no float rounding, each of which ends as below.
    assert "scalar_tensor_1 = tl.full([], ceiling, tl.float32)" in code
    float_rounding = "tl.float64)) + 0.0"
    assert float_rounding in floor
    assert float_rounding not in code
    # An integer tensor's operand is the integer, and integer arithmetic
    # over the rounding is computed in integers for a float too.
    widened = "tl.cast(s, tl.float64)"
    code = _code(rounded_for_integers, (x, torch.arange(8, dtype=torch.int32), 1.5))
    assert f"trunc = {_inductor_rounding('trunc', widened)}" in code
    assert "tl.cast(trunc, tl.int32)" in code
    assert f"add_1 = 1 + {_inductor_rounding('floor', widened)}" in code
    assert float_rounding not in code
    # ``round(s)`` was an int64 in between on origin/main too.
    code = _code(rounded_to_the_nearest, (x, 1.5))
    nearest = "libdevice.nearbyint(tl.cast(s, tl.float64)) + 0.0"
    assert f"tl.cast({nearest}, tl.float32)" in code
    # An ``int`` argument's quotient keeps Inductor's text as it did: its
    # helper's path for an integer is exact, and a cast to float64 is not
    # (a quotient of integers is a float32 there: KNOWN_GAPS.md,
    # int-quotient-divided-in-float32).
    code = _code(floor_of_an_int_quotient, (x, 3))
    assert f"floor = {_inductor_rounding('floor', 'n / 2')}" in code


@onlyBackends(["triton", "cute"])
def test_a_float_argument_s_comparisons_reach_the_code() -> None:
    # The comparison with 1.5 was decided when the kernel was compiled, an
    # integer being no number with a fraction: never equal.
    if _get_backend() == "cute" and not _DROPS_AN_INTEGER_S_ROUNDING:
        # The kernel rounds the argument too, and under a PyTorch that keeps
        # the floor of an integer symbol CuTe refuses that rounding, the
        # error that the kernel ended in there.
        with pytest.raises(
            exc.BackendUnsupported, match=r"'cute'.*scalar expression FloorToInt"
        ):
            _rounded_and_compared_code()
        return
    code = _rounded_and_compared_code()
    assert "eq = s == 1.5" in code
    assert "ne = s != 1.5" in code


@onlyBackends(["triton", "cute"])
def test_a_float_that_the_host_computes_is_an_argument() -> None:
    # ``s // r`` and ``float(math.ceil(s))`` in host statements are floats
    # the host computes, from the float64 arguments, and passes in: the
    # kernel rounds nothing, and does not read ``s`` or ``r`` at all.
    x = torch.arange(8, dtype=torch.float32)
    code = _code(floats_computed_by_the_host, (x, 1.5, 1.0))
    kernel, _, host = code.partition("def floats_computed_by_the_host(")
    assert (
        "def _helion_floats_computed_by_the_host(out, x, quotient, ceiling):" in kernel
    )
    for rounding in ("libdevice", "rounding_to_int", "math."):
        assert rounding not in kernel, rounding
    assert "quotient = s // r" in host
    assert "ceiling = float(math.ceil(s))" in host


@onlyBackends(["triton"])
@skipIfTileIR(_TILEIR_KEEPS_THE_SCALAR)
def test_a_rounded_argument_is_a_bound_and_a_condition_in_the_code() -> None:
    # The bound was the float itself where PyTorch dropped the rounding of
    # an integer symbol, and the condition was ``if False:``.
    x = torch.arange(8, dtype=torch.float32)
    code = _code(index_bound_and_condition, (x, x * 10.0, 1.5))
    assert f"ceil = {_inductor_rounding('ceil', 'tl.cast(s, tl.float64)')}" in code
    assert "tl.range(0, tl.cast(ceil, tl.int32))" in code
    assert "if False:" not in code
    assert "if eq:" in code


@onlyBackends(["triton", "cute"])
def test_the_host_rounds_a_float_argument_for_the_launch_grid() -> None:
    # The grid's size is host code: it was computed from ``s``, the float
    # itself.
    x = torch.arange(8, dtype=torch.float32)
    code = _code(extent_of_a_rounded_argument, (x, 2.5))
    # The host counts the grid ahead of the launch, from the bound that it
    # rounds itself: the kernel's source is quoted in comments beside it.
    assert "    grid_bound = math.ceil(s)\n" in code
    (launch,) = [line for line in code.splitlines() if "_launcher(_helion_" in line]
    assert "grid_length" in launch


@onlyBackends(["triton"])
def test_a_float_argument_rounds_to_a_decimal_place_in_float64() -> None:
    # Inductor's printer took the argument for an integer, which has no
    # decimal place to round to, and asserted.  Its form for a float rounds
    # ten times the argument in float32: 0.8 for the float32 0.85.
    x = torch.zeros(8)
    args = (x, DECIMAL_ARGUMENTS[0])
    code = _code(rounded_to_a_decimal, args)
    assert "libdevice.nearbyint(tl.cast(s, tl.float64) * 10.0) / 10.0" in code
    assert "libdevice.nearbyint(tl.cast(s, tl.float64) * 100.0) / 100.0" in code
    quotient = (x, 0.85, 1.0)
    code = _code(quotient_rounded_to_a_decimal, quotient)
    assert "libdevice.nearbyint(tl.cast(s / r, tl.float64) * 10.0) / 10.0" in code
    # A device without float64 has only the float32 product.  The argument
    # itself failed there (the assertion) and is refused; a quotient keeps
    # Inductor's form, which it had (KNOWN_GAPS.md,
    # round-decimal-in-float32-without-float64).
    with patch.object(triton_printer, "device_supports_fp64", return_value=False):
        with pytest.raises(exc.BackendUnsupported, match="without float64"):
            _code(rounded_to_a_decimal, args)
        code = _code(quotient_rounded_to_a_decimal, quotient)
    assert "round_1 = libdevice.nearbyint(10.0 * (s / r)) * 0.1" in code


@onlyBackends(["triton"])
def test_a_power_of_float_arguments_is_refused_by_name() -> None:
    # Inductor's form of ``s ** r`` asks its graph for the device, and no
    # graph is installed where a scalar expression is printed: "'NullHandler'
    # object has no attribute 'current_device'".  Python computes the power
    # and the scalar operations behind it in doubles, and a float scalar of
    # the kernel is a float32: the power is refused in device code.
    with pytest.raises(
        exc.BackendUnsupported,
        match=(
            r"scalar expression FloatPow\(s, r\) \(a power with a float scalar "
            r"in device code; compute it in a host statement above the device "
            r"loop\)"
        ),
    ):
        _code(power_of_arguments, (torch.zeros(8), 8193.0, 2.0))
    # The way out that the message names: the host computes the power, and
    # the kernel takes its number as an argument.
    code = _code(power_computed_by_the_host, (torch.zeros(8), 8193.0, 2.0))
    assert "power = s ** r" in code
    assert "libdevice.pow" not in code


@onlyBackends(["triton"])
def test_an_integer_power_of_arguments_is_refused_by_name() -> None:
    # Inductor's form of ``n ** m`` is ``libdevice.pow`` of floats: a float
    # where the expression is an integer, and another number than the power
    # past 2**53.  It asked its graph for the device first, and ended in the
    # internal error that ``s ** r`` ended in.
    with pytest.raises(
        exc.BackendUnsupported, match=r"scalar expression PowByNatural\(n, m\)"
    ):
        _code(power_of_integer_arguments, (torch.zeros(8), 3, 2))
    # A constant exponent is a product, as before.
    code = _code(square_of_an_integer_argument, (torch.zeros(8), 3))
    assert "pow_1 = n * n" in code


@onlyBackends(["triton"])
def test_the_float_truncation_takes_the_float_type_of_the_environment() -> None:
    # Inductor reads the scalar float type from a graph that Helion does
    # not install; the printer answers with the compile environment's.  The
    # float truncation is the one form that Inductor prints with the type,
    # in a PyTorch that prints it through a helper (one without the helper
    # writes the libdevice call, which names no type); no kernel expression
    # is known to reach it, so it is printed here.
    s = FloatSymbol("s")
    # Inductor's form under the installed PyTorch, with a name for the type.
    with patch.object(TritonPrinter, "_get_scalar_float_type", return_value="TYPE"):
        form = TritonPrinter().doprint(TruncToFloat(sympy.Symbol("s")))
    backend = get_backend_class("triton")()
    for device_has_float64, float_type in ((True, "tl.float64"), (False, "tl.float32")):
        environment = SimpleNamespace(backend=backend, device=torch.device("cpu"))
        with (
            patch.object(CompileEnvironment, "current", return_value=environment),
            patch.object(
                triton_printer,
                "device_supports_fp64",
                return_value=device_has_float64,
            ),
        ):
            printer = triton_printer.HelionTritonPrinter()
            assert printer._get_scalar_float_type() == float_type
            text = printer.doprint(TruncToFloat(s))
        assert text == form.replace("TYPE", float_type)


def test_tileir_keeps_a_float_scalar_s_rounding_as_it_was() -> None:
    # TileIR's compiler fails on the libdevice calls of a rounding.  Where
    # PyTorch dropped the rounding while the scalar's symbol was named an
    # integer, the floor, ceiling and truncation of a float scalar stay the
    # scalar there, as on every backend before (KNOWN_GAPS.md,
    # float-scalar-rounding-without-libdevice); where it kept the rounding,
    # the text is Inductor's, on which TileIR fails as before.  Printed
    # without TileIR's driver, which selecting the backend asks for.
    s, r = FloatSymbol("s"), FloatSymbol("r")
    remainder = "triton_helpers.remainder_integer(s, r)"
    backend = get_backend_class("tileir")()
    environment = SimpleNamespace(backend=backend, device=torch.device("cpu"))
    with patch.object(CompileEnvironment, "current", return_value=environment):
        printer = triton_printer.HelionTritonPrinter()
        for name, rounding in _ROUNDINGS.items():
            # The scalar, and a remainder of scalars, whose helper calls no
            # libdevice: each beside what it was as an integer.
            for operand, integer, text in (
                (s, _N, "s"),
                (PythonMod(s, r), PythonMod(_N, _M), remainder),
            ):
                if isinstance(rounding(integer), rounding):
                    text = _inductor_rounding(name, f"tl.cast({text}, tl.float64)")
                assert printer.doprint(rounding(operand)) == text
        # A rounding that PyTorch kept for integers is Inductor's text,
        # which TileIR fails on as before, and so is ``round(s)``.
        kept = printer.doprint(FloorToInt(2 * s))
        assert kept == _inductor_rounding("floor", "tl.cast(2*s, tl.float64)")
        assert printer.doprint(RoundToInt(s)) == "libdevice.llrint(s).to(tl.int64)"
        # Among float tensors TileIR has no float rounding either: the
        # operand is what the printer writes.
        assert not backend.rounds_floats_as_floats


def test_a_float_scalar_s_rounding_is_the_backend_s_where_pytorch_dropped_it() -> None:
    # Inductor hands the three roundings to one method only in a PyTorch
    # that has it, and the printers' forms hang on that method:
    # ``HelionTritonPrinter`` hands each rounding to it under every
    # PyTorch.  Where PyTorch dropped the rounding of an integer symbol, a
    # kernel with the floor, the ceiling or the truncation of a float scalar
    # compiled without it on CuTe, Metal and Pallas, and has the backend's
    # function.  Where PyTorch kept the rounding, the kernel ended in the
    # error of Inductor's text there, and is refused by name: the backend's
    # function would read the float32 argument (KNOWN_GAPS.md,
    # float-arguments-read-as-fp32), a wrong number in place of an error.
    s = FloatSymbol("s")
    for name, rounding in _ROUNDINGS.items():
        rounded = rounding(s)
        cute = f"cute.math.{name}(cutlass.Float64(s))"
        pallas = f"jnp.{name}(s)"
        for backend, texpr, text in (
            ("cute", cute_texpr, f"cutlass.Int64({cute})"),
            ("metal", metal_texpr, f"static_cast(long, metal.{name}(s))"),
            ("pallas", pallas_texpr, f"jnp.where({pallas} == 0, 0.0, {pallas})"),
        ):
            if isinstance(rounding(_N), rounding):
                with pytest.raises(
                    exc.BackendUnsupported,
                    match=rf"'{backend}'.*scalar expression {rounding.__name__}",
                ):
                    texpr(rounded)
            else:
                assert texpr(rounded) == text
    # ``round(s)`` has no form there: refused by name.
    for backend, texpr in (
        ("cute", cute_texpr),
        ("metal", metal_texpr),
        ("pallas", pallas_texpr),
    ):
        with pytest.raises(
            exc.BackendUnsupported,
            match=rf"'{backend}'.*scalar expression RoundToInt",
        ):
            texpr(RoundToInt(s))


def _ceiling_added(x: torch.Tensor, s: float) -> torch.Tensor:
    out = torch.empty_like(x)
    for tile in hl.tile(x.size(0)):
        out[tile] = x[tile] + math.ceil(s)
    return out


@pytest.mark.parametrize("backend", ["pallas", "metal"])
def test_a_rounding_that_ended_in_an_error_stays_refused(backend: str) -> None:
    # ``x[tile] + math.ceil(s)`` at ``s = 1 + 2**-30`` adds 2 in Python.  The
    # kernel reads its float argument as a float32, which is 1.0 there, and
    # the ceiling of that is 1 (KNOWN_GAPS.md, float-arguments-read-as-fp32).
    # Where PyTorch dropped the rounding of an integer symbol the kernel
    # compiled, with the unrounded scalar, and compiles with the backend's
    # ceiling.  Where PyTorch kept the rounding the kernel ended in the error
    # of Inductor's text, and is refused by name: no number that misses
    # Python's where there was an error.  Bound on the CPU; CuTe's printer
    # is asked in the test above (the CuTe DSL is not beside every PyTorch).
    # Neither backend has the dtype asserts of a debug run.
    kernel = helion.kernel(
        _ceiling_added, backend=backend, static_shapes=True, debug_dtype_asserts=False
    )
    with cpu_render_target():
        bound = kernel.bind((torch.zeros(8), 1.0 + 2.0**-30))
        if isinstance(CeilToInt(_N), CeilToInt):
            with pytest.raises(
                exc.BackendUnsupported,
                match=rf"'{backend}'.*scalar expression CeilToInt",
            ):
                bound.to_code(bound.config_spec.default_config())
        else:
            code = bound.to_code(bound.config_spec.default_config())
            assert {"pallas": "jnp.ceil(s)", "metal": "metal.ceil(s)"}[backend] in code


@skipUnlessBackends(["metal"])
@forbid_cuda_work()
def test_metal_rounds_a_float_argument_with_msl_s_functions() -> None:
    # The rounding of a float argument was dropped (``static_cast(float,
    # s)``); kept, the parent printer's text is a Triton helper's call.
    kernel = helion.kernel(rounded_and_compared, backend="metal", static_shapes=True)
    bound = kernel.bind((torch.zeros(8), 1.5))
    code = bound.to_code(bound.config_spec.default_config())
    for rounding in ("floor", "ceil", "trunc"):
        text = f"static_cast(long, metal.{rounding}(s))"
        assert f"{rounding} = {text}" in code
        assert (
            _ast_expr_to_msl(ast.parse(text, mode="eval").body)
            == f"static_cast<long>(metal::{rounding}(s))"
        )
    # Values the host computes from the argument, and a rounding compared.
    assert "static_cast(long, metal.floor(host_float))" in code
    assert "gt = static_cast(long, metal.floor(s)) > 1" in code
    assert "triton_helpers" not in code
    # Among float tensors the rounding is a float, with no long in between,
    # which does not hold a whole float from 2**63.
    assert "v_0 = static_cast(float, metal.floor(s) + 0.0)" in code
    kernel = helion.kernel(rounded_for_floats, backend="metal", static_shapes=True)
    bound = kernel.bind((torch.zeros(8), 1.5, 2.0))
    code = bound.to_code(bound.config_spec.default_config())
    assert ", metal.ceil(s) + 0.0, mask_0)" in code
    assert "scalar_tensor = float(metal.floor(s) + 0.0)" in code
    assert "static_cast(float, metal.trunc(s) + 0.0)" in code
    assert "= float(metal.ceil(s) + 0.0)" in code
    # The rounding of a float remainder was the remainder of the truncated
    # arguments (``static_cast(long, s)``); as an integer its text was
    # refused once the rounding was kept.
    assert "mod = c10.metal.remainder(s, r)" in code
    remainder = "static_cast(long, metal.floor(c10.metal.remainder(s, r)))"
    assert f"floor_1 = {remainder}" in code
    assert "static_cast(float, metal.floor(mod) + 0.0)" in code
    assert (
        _ast_expr_to_msl(ast.parse(remainder, mode="eval").body)
        == "static_cast<long>(metal::floor(c10::metal::remainder(s, r)))"
    )
    # ``round(s)`` was ``libdevice.llrint(s)``, which MSL does not have:
    # SymPy never dropped it, and it stays an error, by name.
    kernel = helion.kernel(rounded_to_the_nearest, backend="metal", static_shapes=True)
    bound = kernel.bind((torch.zeros(8), 1.5))
    with pytest.raises(
        exc.BackendUnsupported, match=r"'metal'.*scalar expression RoundToInt\(s\)"
    ):
        bound.to_code(bound.config_spec.default_config())


@skipUnlessBackends(["metal"])
@forbid_cuda_work()
def test_metal_s_signed_arithmetic_leaves_a_float_argument_a_float() -> None:
    # Integer floor divisions and remainders are computed in long, by a cast
    # of every symbol, which were all integers: ``s % r`` was the remainder
    # of the truncated arguments.
    kernel = helion.kernel(
        signed_arithmetic_beside_a_float, backend="metal", static_shapes=True
    )
    bound = kernel.bind((torch.zeros(8), 7.5, 2.0, 7, 3))
    code = bound.to_code(bound.config_spec.default_config())
    assert "mod = c10.metal.remainder(s, r)" in code
    remainder = (
        "c10.metal.remainder(static_cast(long, metal.floor(s)), static_cast(long, m))"
    )
    assert f"mod_1 = {remainder}" in code
    assert (
        _ast_expr_to_msl(ast.parse(remainder, mode="eval").body)
        == "c10::metal::remainder(static_cast<long>(metal::floor(s)), static_cast<long>(m))"
    )
    assert "floordiv = static_cast(long, n) // static_cast(long, m)" in code
    assert "static_cast(long, s)" not in code
    # A symbol that does not say what it is, as code generation builds for
    # an offset, is cast as before.
    signed = _SignedIndexPrinter()
    assert signed.doprint(sympy.Symbol("off")) == "static_cast(long, off)"
    assert signed.doprint(FloatSymbol("s")) == "s"


@skipUnlessBackends(["metal"])
@forbid_cuda_work()
def test_metal_refuses_a_scalar_function_it_has_no_text_for() -> None:
    # ``round(s, 1)`` would be Inductor's ``libdevice`` text in the MSL.
    kernel = helion.kernel(rounded_to_a_decimal, backend="metal", static_shapes=True)
    bound = kernel.bind((torch.zeros(8), 0.85))
    with pytest.raises(
        exc.BackendUnsupported, match="'metal'.*scalar expression RoundDecimal"
    ):
        bound.to_code(bound.config_spec.default_config())
    # ``s // 0.1`` is the floor of the rounded quotient, one above Python's
    # result where that quotient rounds up to a whole number.  Its text was
    # a Triton helper's call here, and it stays an error rather than compute
    # that.
    kernel = helion.kernel(floor_of_a_quotient, backend="metal", static_shapes=True)
    bound = kernel.bind((torch.zeros(8), 1.0))
    with pytest.raises(
        exc.BackendUnsupported, match="'metal'.*scalar expression FloorToInt"
    ):
        bound.to_code(bound.config_spec.default_config())
    # So does every rounding that was Inductor's Triton text here: of a
    # float quotient, which float32 can round to a whole number that
    # Python's quotient is below, of an int times a float, of a quotient of
    # ints, and ``round``.
    for fn, scalars, expression in REFUSED_ROUNDINGS:
        kernel = helion.kernel(fn, backend="metal", static_shapes=True)
        bound = kernel.bind((torch.zeros(8), *scalars))
        with pytest.raises(
            exc.BackendUnsupported,
            match=rf"'metal'.*scalar expression {expression}\(",
        ):
            bound.to_code(bound.config_spec.default_config())


def test_flydsl_refuses_a_scalar_function_it_has_no_text_for() -> None:
    # A FlyDSL module has no ``tl_math``, ``triton_helpers`` or ``libdevice``.
    with cpu_render_target():
        backend = FlyDSLBackend()
    s = sympy.Symbol("s")
    with pytest.raises(
        exc.BackendUnsupported, match=r"'flydsl'.*scalar expression Abs\(s\)"
    ):
        backend.sympy_printer_expr(sympy.Abs(s))
    assert backend.sympy_printer_expr(2 * s) == "2*s"
    # Where PyTorch dropped the rounding of an integer symbol, the floor of
    # a float scalar was the scalar, and stays it (KNOWN_GAPS.md,
    # float-scalar-rounding-without-libdevice); where it kept the rounding,
    # the floor was text that names ``libdevice``, as ``round(s)`` was.
    environment = SimpleNamespace(backend=backend, device=torch.device("cpu"))
    with patch.object(CompileEnvironment, "current", return_value=environment):
        floor = FloorToInt(FloatSymbol("s"))
        if _DROPS_AN_INTEGER_S_ROUNDING:
            assert backend.sympy_printer_expr(floor) == "s"
        else:
            with pytest.raises(
                exc.BackendUnsupported,
                match=r"'flydsl'.*scalar expression FloorToInt",
            ):
                backend.sympy_printer_expr(floor)
        with pytest.raises(
            exc.BackendUnsupported, match=r"'flydsl'.*scalar expression RoundToInt"
        ):
            backend.sympy_printer_expr(RoundToInt(FloatSymbol("s")))
        # The rounding of a remainder is refused with or without the
        # rounding around it: the remainder's text names ``triton_helpers``,
        # as it did.
        remainder = FloorToInt(PythonMod(FloatSymbol("s"), FloatSymbol("r")))
        with pytest.raises(
            exc.BackendUnsupported, match=r"'flydsl'.*scalar expression FloorToInt"
        ):
            backend.sympy_printer_expr(remainder)


def test_a_named_symbol_keeps_its_symbol_s_kind() -> None:
    size = sympy.Symbol("u0", integer=True)
    argument = sympy.Symbol("zuf0")
    assert named_symbol(size, "n") == sympy.Symbol("n", integer=True)
    # A float scalar's symbol has no assumptions, and neither has its named
    # one; its class says that it is a float.
    named = named_symbol(argument, "s")
    assert type(named) is FloatSymbol and named.name == "s"
    assert named.assumptions0 == argument.assumptions0
    assert type(named_symbol(sympy.Symbol("zf0"), "r")) is FloatSymbol
    # A symbol that is neither stays a plain one: an index or an offset
    # that code generation built without saying that it is an integer.
    assert type(named_symbol(sympy.Symbol("i0"), "i")) is sympy.Symbol
    # What the false fact did: named an integer, the argument's rounding is
    # what PyTorch makes of an integer's, the integer itself where it drops
    # that rounding.  The float scalar's rounding stays one.
    rounded = FloorToInt(argument)
    integer = sympy.Symbol("s", integer=True)
    assert rounded.xreplace({argument: integer}) == FloorToInt(integer)
    assert rounded.xreplace({argument: named}) == FloorToInt(FloatSymbol("s"))
    assert isinstance(rounded.xreplace({argument: named}), FloorToInt)


@pytest.mark.parametrize(
    ("fn", "scalars", "name"),
    [
        (min_of_float_scalars, (0.7, 0.1), "min"),
        (max_of_a_float_and_an_int, (0.7, 3), "max"),
        (floor_of_a_min_of_float_scalars, (0.7, 0.1), "min"),
    ],
)
def test_a_min_or_max_of_a_float_scalar_is_refused_by_name(
    fn: Callable[..., object], scalars: tuple[object, ...], name: str
) -> None:
    # The symbolic ``min`` and ``max`` of device code are those of sizes
    # and block sizes.  A float scalar ended in an assertion there.
    with pytest.raises(
        exc.TypeInferenceError,
        match=rf"{name}\(\) of a float scalar is not supported in device code",
    ):
        _code(fn, (torch.arange(8, dtype=torch.float32), *scalars))


@onlyBackends(["triton", "cute"])
def test_a_min_and_a_max_of_int_scalars_bind() -> None:
    assert _code(min_and_max_of_int_scalars, (torch.arange(8.0), 7, 3))


def test_pytorch_rewrites_two_truncations_of_scalars() -> None:
    # KNOWN_GAPS.md, scalar-truncation-rewritten-before-lowering: what
    # Helion is handed for ``math.trunc(n / m)`` of ints and for
    # ``math.trunc(s % r)`` of floats.  The first is rewritten when an
    # expression is simplified, the second when it is built, by a PyTorch
    # that takes the truncation of a remainder for the remainder; one that
    # keeps it for integers keeps it for float scalars, and the printer
    # truncates.
    n, m = sympy.symbols("n m", integer=True)
    quotient = TruncToInt(IntTrueDiv(n, m))
    assert isinstance(quotient, TruncToInt)
    assert ShapeEnv().simplify(quotient) == FloorDiv(n, m)
    s, r = FloatSymbol("s"), FloatSymbol("r")
    truncated = TruncToInt(PythonMod(s, r))
    if _DROPS_A_REMAINDER_S_TRUNCATION:
        assert truncated == PythonMod(s, r)
    else:
        assert isinstance(truncated, TruncToInt)
    # The floor and the ceiling of the remainder are kept.
    assert isinstance(FloorToInt(PythonMod(s, r)), FloorToInt)
    assert isinstance(CeilToInt(PythonMod(s, r)), CeilToInt)


@onlyBackends(["triton"])
def test_a_truncation_that_pytorch_rewrites_computes_another_number(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # KNOWN_GAPS.md, scalar-truncation-rewritten-before-lowering.
    x = torch.arange(8, dtype=torch.float32)
    # ``math.trunc(-7 / 3)`` is -2; the kernel divides with a floor: -3.
    code = _code(truncated_int_quotient, (x, -7, 3))
    assert "triton_helpers.div_floor_integer(n, m)" in code
    result = run_on_cpu("triton", code, (x, -7, 3), tmp_path, monkeypatch)
    torch.testing.assert_close(result, x - 3)
    code = _code(truncated_float_remainder, (x, 7.5, 2.0))
    if not _DROPS_A_REMAINDER_S_TRUNCATION:
        # This PyTorch keeps the truncation, and the kernel truncates the
        # remainder: that half of the gap is not there.  The truncation is
        # a libdevice call, which Triton's interpreter does not run, so
        # the code is what the CPU shows.
        remainder = "tl.cast(triton_helpers.remainder_integer(s, r), tl.float64)"
        assert f"trunc = {_inductor_rounding('trunc', remainder)}" in code
        return
    # ``math.trunc(7.5 % 2.0)`` is 1; the kernel adds the remainder, 1.5.
    assert "'trunc'" not in code
    result = run_on_cpu("triton", code, (x, 7.5, 2.0), tmp_path, monkeypatch)
    torch.testing.assert_close(result, x + 1.5)
