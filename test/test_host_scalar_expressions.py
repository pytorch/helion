"""Host scalars in device code: what the printers write for them.

A kernel's ``float`` and ``int`` arguments, and what Python computes from
them, are symbols of an expression that device code evaluates.  The checks
bind on the CPU and read the generated code; ``test_misc.py`` runs the same
kernels on a GPU.
"""

from __future__ import annotations

import ast
from contextlib import nullcontext
import functools
import math
import operator
import sys
from types import ModuleType
from types import SimpleNamespace
from typing import TYPE_CHECKING
from unittest.mock import patch

import pytest
import sympy
import torch
from torch._inductor.codegen.triton import TritonPrinter
from torch.fx.experimental.symbolic_shapes import ShapeEnv
from torch.utils._sympy.functions import CeilToInt
from torch.utils._sympy.functions import FloatTrueDiv
from torch.utils._sympy.functions import FloorDiv
from torch.utils._sympy.functions import FloorToInt
from torch.utils._sympy.functions import IntTrueDiv
from torch.utils._sympy.functions import PythonMod
from torch.utils._sympy.functions import RoundToInt
from torch.utils._sympy.functions import ToFloat
from torch.utils._sympy.functions import TruncToFloat
from torch.utils._sympy.functions import TruncToInt

import helion
from helion import exc
from helion._compiler.backend_registry import get_backend_class
from helion._compiler.compile_environment import CompileEnvironment
from helion._compiler.cute.printer import cute_texpr
from helion._compiler.flydsl.backend import FlyDSLBackend
from helion._compiler.host_function import FloatSymbol
from helion._compiler.host_function import HostFunction
from helion._compiler.host_function import named_symbol
from helion._compiler.metal.msl_ast_walker import _ast_expr_to_msl
from helion._compiler.metal.printer import _SignedIndexPrinter
from helion._compiler.metal.printer import metal_texpr
from helion._compiler.pallas.printer import pallas_texpr
from helion._compiler.scalar_expressions import FloatAdd
from helion._compiler.scalar_expressions import FloatMul
from helion._compiler.triton import printer as triton_printer
from helion._compiler.type_info import NumericType
from helion._testing import cpu_render_target
from helion._testing import onlyBackends
from helion._testing import skipIfRefEagerMark
from helion._testing import skipIfTileIR
from helion._testing import skipUnlessBackends
from helion._testing.cpu_generated_code import run_on_cpu
from helion._testing.cute_codegen import cpu_bind
from helion._testing.cute_codegen import forbid_cuda_work
from helion._testing.host_scalars import DECIMAL_ARGUMENTS
from helion._testing.host_scalars import QUOTIENT_ARGUMENTS
from helion._testing.host_scalars import REFUSED_ROUNDINGS
from helion._testing.host_scalars import compare_quotient
from helion._testing.host_scalars import conditional_quotient
from helion._testing.host_scalars import device_quotient_rows
from helion._testing.host_scalars import extent_of_a_rounded_argument
from helion._testing.host_scalars import float_divmod_readers
from helion._testing.host_scalars import float_divmod_readers_in_python
from helion._testing.host_scalars import float_floor_rows
from helion._testing.host_scalars import floats_computed_by_the_host
from helion._testing.host_scalars import floor_of_a_min_of_float_scalars
from helion._testing.host_scalars import floor_of_a_quotient
from helion._testing.host_scalars import floor_of_an_int_quotient
from helion._testing.host_scalars import index_bound_and_condition
from helion._testing.host_scalars import integer_quotient_readers
from helion._testing.host_scalars import integer_quotient_readers_in_python
from helion._testing.host_scalars import max_of_a_float_and_an_int
from helion._testing.host_scalars import min_and_max_of_int_scalars
from helion._testing.host_scalars import min_of_float_scalars
from helion._testing.host_scalars import negative_block_quotient
from helion._testing.host_scalars import power_computed_by_the_host
from helion._testing.host_scalars import power_of_arguments
from helion._testing.host_scalars import power_of_integer_arguments
from helion._testing.host_scalars import quotient_rounded_to_a_decimal
from helion._testing.host_scalars import rounded_and_compared
from helion._testing.host_scalars import rounded_and_compared_in_python
from helion._testing.host_scalars import rounded_by_the_host
from helion._testing.host_scalars import rounded_for_floats
from helion._testing.host_scalars import rounded_for_integers
from helion._testing.host_scalars import rounded_into_a_compare_and_swap
from helion._testing.host_scalars import rounded_into_an_atomic
from helion._testing.host_scalars import rounded_scalar_rows
from helion._testing.host_scalars import rounded_to_a_decimal
from helion._testing.host_scalars import rounded_to_the_nearest
from helion._testing.host_scalars import signed_arithmetic_beside_a_float
from helion._testing.host_scalars import square_of_an_integer_argument
from helion._testing.host_scalars import truncated_float_remainder
from helion._testing.host_scalars import truncated_int_quotient
from helion.autotuner.config_fragment import EnumFragment
import helion.language as hl
from helion.runtime.settings import _get_backend

if TYPE_CHECKING:
    from collections.abc import Callable
    from contextlib import AbstractContextManager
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


_TRITON_ROUNDING_TEXT = "TileIR computes these roundings in the host wrapper"


@functools.cache
def _rounded_and_compared_code() -> str:
    return _code(rounded_and_compared, (torch.arange(8, dtype=torch.float32), 1.5))


@onlyBackends(["triton"])
@skipIfTileIR(_TRITON_ROUNDING_TEXT)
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
@skipIfTileIR(_TRITON_ROUNDING_TEXT)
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
    # The wrapper floors the Python quotient before the ABI can narrow it.
    code = _code(floor_of_an_int_quotient, (x, 3))
    assert "scalar_value = n / 2" in code
    assert ".floor(scalar_value)" in code
    assert "rounding_to_int" not in code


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


def _negate_float_comparison(a: float) -> bool:
    return torch.sym_not(a > 5.0)


def _float_predicates(x: torch.Tensor, a: float) -> torch.Tensor:
    out = torch.empty([13, x.size(0)], dtype=x.dtype, device=x.device)
    for t in hl.tile(x.size(0)):
        p = a > 5.0
        q = a <= 5.0
        out[0, t] = x[t] + p
        out[1, t] = x[t] + (not q)
        out[2, t] = x[t] + (p ^ True)
        out[3, t] = x[t] + _negate_float_comparison(a)
        out[4, t] = x[t] + (p | q)
        out[5, t] = x[t] + (p or q)
        out[6, t] = x[t] + (p ^ q)
        out[7, t] = x[t] + (not (a >= 5.0))
        out[8, t] = x[t] + (not (a < 5.0) and not (a >= 5.0))
        out[9, t] = x[t] + (a == a)
        out[10, t] = x[t] + (a != a)
        out[11, t] = x[t] + (a <= a)
        out[12, t] = x[t] + (a >= a)
    return out


@onlyBackends(["triton", "cute", "pallas"])
def test_float_comparisons_keep_unordered_results(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    backend = _get_backend()
    x = torch.arange(16, dtype=torch.float32)
    if backend == "pallas":
        kernel = helion.kernel(
            _float_predicates,
            backend="pallas",
            static_shapes=True,
            pallas_interpret=True,
            config=helion.Config(block_sizes=[16]),
        )
    else:
        with cpu_render_target():
            bound = cpu_bind(
                helion.kernel(_float_predicates, static_shapes=True), (x, 5.0)
            )
            code = bound.to_code(bound.config_spec.default_config())
            # The equality proof used at control-flow joins must account
            # for NaN too. Check the actual values the frontend traced.
            with bound.env:
                values = {
                    n.target: n.meta["val"]
                    for graph in bound.host_function.device_ir.graphs
                    for n in graph.graph.nodes
                    if isinstance(n.meta.get("val"), torch.SymBool)
                    and n.args[-1:] == (5.0,)
                }
                assert not NumericType.known_equal(
                    values[operator.gt], torch.sym_not(values[operator.le])
                )
    for a in (math.nan, -math.inf, 5.0, 6.0, math.inf):
        p, q = a > 5.0, a <= 5.0
        rows = [
            p,
            not q,
            p ^ True,
            not p,
            p | q,
            p or q,
            p ^ q,
            not (a >= 5.0),
            not (a < 5.0) and not (a >= 5.0),
            a == a,
            a != a,
            a <= a,
            a >= a,
        ]
        expected = x + torch.tensor(rows)[:, None]
        actual = (
            kernel(x, a)
            if backend == "pallas"
            else run_on_cpu(backend, code, (x, a), tmp_path, monkeypatch)
        )
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)


@onlyBackends(["triton", "cute"])
def test_negated_float_comparison_in_while(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def apply(x: torch.Tensor, a: float, stop: float) -> torch.Tensor:
        out = torch.empty_like(x)
        for t in hl.tile(x.size(0)):
            b = a
            v = x[t]
            while torch.sym_not(b <= 5.0):
                v = v + 1
                b = stop
            out[t] = v
        return out

    x = torch.zeros(16)
    code = _code(apply, (x, 6.0, 4.0))
    for a in (math.nan, 5.0):
        actual = run_on_cpu(_get_backend(), code, (x, a, 4.0), tmp_path, monkeypatch)
        torch.testing.assert_close(actual, x + (not (a <= 5.0)))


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
@skipIfTileIR(_TRITON_ROUNDING_TEXT)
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


def test_tileir_rounds_device_scalars_without_libdevice() -> None:
    backend = get_backend_class("tileir")()
    environment = SimpleNamespace(backend=backend, device=torch.device("cpu"))
    with patch.object(CompileEnvironment, "current", return_value=environment):
        printer = triton_printer.HelionTritonPrinter()
        # A preserved operand that reduced to s used to take that same
        # path. Never introduce a libdevice call on the builds that
        # elided the rounding.
        s, r = FloatSymbol("s"), FloatSymbol("r")
        preserved = FloatAdd(FloatAdd(s, r), FloatMul(-1, r))
        assert "libdevice" not in printer.doprint(CeilToInt(preserved))
        for name, rounding in _ROUNDINGS.items():
            operand = "s" if name == "trunc" else f"tl.{name}(s)"
            assert (
                printer.doprint(rounding(FloatSymbol("s")))
                == f"tl.cast({operand}, tl.int64)"
            )
        # A device offset prevents host evaluation. These are still
        # fp32 divisions (KNOWN_GAPS.md, float-arguments-read-as-fp32).
        quotient = FloatTrueDiv(FloatSymbol("s"), ToFloat(_N + 1))
        division = printer.doprint(quotient)
        assert printer.doprint(TruncToInt(quotient)) == f"tl.cast({division}, tl.int64)"
        assert (
            printer.doprint(CeilToInt(quotient))
            == f"tl.cast(tl.ceil({division}), tl.int64)"
        )


@pytest.mark.parametrize("backend", ["tileir", "flydsl"])
def test_rounding_without_libdevice(
    backend: str, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setenv("ENABLE_TILE", "1")
    x = torch.zeros(4, 256)
    kernel = helion.kernel(
        rounded_scalar_rows,
        backend=backend,
        static_shapes=True,
        debug_dtype_asserts=False,
    )
    monkeypatch.setitem(sys.modules, "flydsl", ModuleType("flydsl"))
    with cpu_render_target():
        bound = cpu_bind(kernel, (x, 1.5))
        code = bound.to_code(bound.config_spec.default_config())
    assert "libdevice" not in code and "rounding_to_int" not in code
    wrapper = _recorded_wrapper(code, "host_integer")
    for s in (1.5, -1.5, 3.0, 1 + 2**-30):
        values = wrapper(x, s)
        assert values == [math.floor(s), math.ceil(s), math.trunc(s)]
        assert all(type(v) is int for v in values)
        if backend == "tileir":
            actual = run_on_cpu("triton", code, (x, s), tmp_path, monkeypatch)
            expected = x + math.floor(s) + math.ceil(s) + 2 * math.trunc(s)
            torch.testing.assert_close(actual, expected, rtol=0, atol=0)
        else:
            with pytest.raises(ValueError):
                wrapper(x, math.nan)


def _recorded_wrapper(
    code: str, prefix: str | tuple[str, ...]
) -> Callable[..., list[object]]:
    # Execute the generated wrapper with a recording launcher. No driver
    # or SDK is needed to check the actual runtime values and their types.
    tree = ast.parse(code)
    device = next(node for node in tree.body if isinstance(node, ast.FunctionDef))
    parameters = [arg.arg for arg in device.args.args]
    wrapper = tree.body[-1]
    assert isinstance(wrapper, ast.FunctionDef)
    tree.body = [
        n
        for n in tree.body
        if isinstance(n, ast.Import) and n.names[0].name in ("builtins", "math")
    ]
    tree.body.append(wrapper)
    scope = {
        "torch": torch,
        device.name: None,
        "_default_launcher": None,
        "_default_flydsl_launcher": None,
        "_default_metal_launcher": None,
    }
    exec(compile(tree, "<scalar wrapper>", "exec"), scope)
    values: list[object] = []

    def record(*args: object, **kwargs: object) -> None:
        values.extend(
            v for k, v in zip(parameters, args[2:], strict=True) if k.startswith(prefix)
        )

    def call(*args: object) -> list[object]:
        values.clear()
        scope[wrapper.name](*args, _launcher=record)
        return values

    return call


@pytest.mark.parametrize("backend", ["tileir", "flydsl"])
def test_scalar_floor_division_without_libdevice(
    backend: str, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setenv("ENABLE_TILE", "1")
    x = torch.ones(4, 256)
    kernel = helion.kernel(
        float_floor_rows, backend=backend, static_shapes=True, debug_dtype_asserts=False
    )
    monkeypatch.setitem(sys.modules, "flydsl", ModuleType("flydsl"))
    with cpu_render_target():
        bound = cpu_bind(kernel, (x, 1.0, 0.1))
        code = bound.to_code(helion.Config(block_sizes=[4]))
    wrapper = _recorded_wrapper(code, "host_float")
    for s, r in ((1.0, 0.1), (7.0, 0.1), (7.5, -3.0)):
        assert wrapper(x, s, r) == [s // r]
        if backend == "tileir":
            actual = run_on_cpu("triton", code, (x, s, r), tmp_path, monkeypatch)
            torch.testing.assert_close(actual, x + s // r, rtol=0, atol=0)
    with pytest.raises(ZeroDivisionError):
        wrapper(x, 1.0, 0.0)


def test_tileir_uses_the_original_integer_in_a_comparison_beside_float_reads(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setenv("ENABLE_TILE", "1")
    x = torch.ones(8)
    kernel = helion.kernel(
        rounded_and_compared,
        backend="tileir",
        static_shapes=True,
        debug_dtype_asserts=False,
    )
    with cpu_render_target():
        bound = cpu_bind(kernel, (x, 1.5))
        code = bound.to_code(bound.config_spec.default_config())
    for s in (1.5, -1.5, 2.0**65):
        actual = run_on_cpu("triton", code, (x, s), tmp_path, monkeypatch)
        torch.testing.assert_close(
            actual, rounded_and_compared_in_python(x, s), rtol=0, atol=0
        )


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


def test_metal_can_skip_an_invalid_division() -> None:
    x = torch.ones(8)
    kernel = helion.kernel(conditional_quotient, backend="metal", static_shapes=True)
    bound = kernel.bind((x, -7, 3))
    wrapper = _recorded_wrapper(
        bound.to_code(bound.config_spec.default_config()), "host_integer"
    )
    assert wrapper(x, -7, 3) == [-2]
    assert wrapper(-x, -7, 0) == [0]


def test_metal_can_skip_a_comparison_of_an_invalid_division() -> None:
    def compare(x: torch.Tensor, n: int, m: int) -> torch.Tensor:
        out = torch.empty_like(x)
        for tile in hl.tile(x.size(0)):
            if x[0] > 0:
                out[tile] = x[tile] + (math.trunc(n / m) > 1)
            else:
                out[tile] = x[tile]
        return out

    x = torch.ones(8)
    bound = helion.kernel(compare, backend="metal", static_shapes=True).bind((x, 7, 3))
    wrapper = _recorded_wrapper(
        bound.to_code(bound.config_spec.default_config()), "quotient_compare"
    )
    # The Metal launcher accepts int and float by value. A bool would
    # be rejected before the device could skip the branch.
    for args, expected in (((-x, 7, 0), 0), ((x, 7, 3), 1)):
        values = wrapper(*args)
        assert values == [expected] and type(values[0]) is int


def _conditional_rows(x: torch.Tensor, n: int, m: int) -> torch.Tensor:
    out = torch.empty_like(x)
    for tile in hl.tile(x.size(0)):
        if tile.begin == 4:
            out[tile, :] = x[tile, :] + math.trunc(n / m)
        else:
            out[tile, :] = x[tile, :]
    return out


@pytest.mark.parametrize("rows", [4, 8])
def test_flydsl_traps_a_failed_division_only_in_the_reading_tile(
    rows: int, monkeypatch: pytest.MonkeyPatch
) -> None:
    x = torch.ones(rows, 256)
    kernel = helion.kernel(
        _conditional_rows,
        backend="flydsl",
        static_shapes=True,
        debug_dtype_asserts=False,
    )
    monkeypatch.setitem(sys.modules, "flydsl", ModuleType("flydsl"))
    with cpu_render_target():
        bound = cpu_bind(kernel, (x, -7, 3))
        code = bound.to_code(helion.Config(block_sizes=[4]))
    # The first tile skips the division. The second (if present) must
    # trap before reading the placeholder, only when the division failed.
    wrapper = _recorded_wrapper(code, ("scalar_failed", "host_integer"))
    assert wrapper(x, 7, 0) == [True, 0]
    assert wrapper(x, -7, 3) == [False, -2]
    assert "from flydsl._mlir.dialects import llvm as _flydsl_llvm" in code
    branch, check = (n for n in ast.walk(ast.parse(code)) if isinstance(n, ast.If))
    assert check in branch.body
    assert ast.unparse(check) == "if scalar_failed:\n    _flydsl_llvm.intr_trap()"


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_flydsl_narrows_a_double_only_for_the_tensor_operand(
    dtype: torch.dtype, monkeypatch: pytest.MonkeyPatch
) -> None:
    kernel = helion.kernel(
        device_quotient_rows,
        backend="flydsl",
        static_shapes=True,
        debug_dtype_asserts=False,
    )
    x = torch.ones(4, 256, dtype=dtype)
    s = 1.0 - 2**-30
    monkeypatch.setitem(sys.modules, "flydsl", ModuleType("flydsl"))
    with cpu_render_target():
        bound = cpu_bind(kernel, (x, s))
        code = bound.to_code(helion.Config(block_sizes=[4]))
    assert _recorded_wrapper(code, "s")(x, s) == [s]
    assert "fmath.trunc(s / " in code
    assert ("fx.Float32(s)" in code) == (dtype == torch.float32)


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
    # Any residual device operation uses native math, even on versions
    # of PyTorch that simplify roundings of integer symbols.
    environment = SimpleNamespace(backend=backend, device=torch.device("cpu"))
    with patch.object(CompileEnvironment, "current", return_value=environment):
        for name, rounding in _ROUNDINGS.items():
            rendered = backend.sympy_printer_expr(rounding(FloatSymbol("s")))
            assert rendered == f"fmath.{name}(s).to(fx.Int64)"
        with pytest.raises(
            exc.BackendUnsupported, match=r"'flydsl'.*scalar expression RoundToInt"
        ):
            backend.sympy_printer_expr(RoundToInt(FloatSymbol("s")))
        quotient = FloatTrueDiv(FloatSymbol("s"), FloatSymbol("r"))
        with pytest.raises(exc.BackendUnsupported, match="FloorToInt"):
            backend.sympy_printer_expr(ToFloat(FloorToInt(quotient)))
        residual = FloatTrueDiv(FloatSymbol("s"), ToFloat(_N + 1))
        division = backend.sympy_printer_expr(residual)
        for name in ("ceil", "trunc"):
            rendered = backend.sympy_printer_expr(_ROUNDINGS[name](residual))
            assert rendered == f"fmath.{name}({division}).to(fx.Int64)"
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
    # The upstream rewrites the compiler has to avoid. This is what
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


@onlyBackends(["triton", "cute"])
def test_truncation_of_an_integer_quotient_and_a_float_remainder(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    x = torch.arange(8, dtype=torch.float32)
    backend = _get_backend()
    for fn, pairs in (
        (truncated_int_quotient, ((-7, 3), (7, -3), (9, 2))),
        (truncated_float_remainder, ((7.5, 2.0), (7.5, -3.0), (-1.5, 3.0))),
    ):
        code = _code(fn, (x, *pairs[0]))
        for a, b in pairs:
            value = a / b if fn is truncated_int_quotient else a % b
            result = run_on_cpu(backend, code, (x, a, b), tmp_path, monkeypatch)
            torch.testing.assert_close(result, x + math.trunc(value), rtol=0, atol=0)


@onlyBackends(["triton"])
def test_integer_division_before_conversion(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    x = torch.ones(8, dtype=torch.float64)
    code = _code(integer_quotient_readers, (x, -7, 3))
    assert ast.unparse(ast.parse(code)).count(" = n / m\n") == 1
    assert "bitcast=True" in code
    for n, m in QUOTIENT_ARGUMENTS:
        args = (x, n, m)
        result = run_on_cpu("triton", code, args, tmp_path, monkeypatch)
        torch.testing.assert_close(
            result, integer_quotient_readers_in_python(*args), rtol=0, atol=0
        )


@onlyBackends(["triton"])
def test_float_floor_division_is_not_floor_of_quotient(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    x = torch.ones(8, dtype=torch.float64)
    code = _code(float_divmod_readers, (x, 1.0, 0.1))
    for s, r in (
        (1.0, 0.1),
        (7.0, 0.1),
        (2.5, 0.1),
        (0.7, 0.1),
        (-1.0, 0.1),
        (7.5, -3.0),
        (-0.0, 1.0),
        (0.0, -1.0),
    ):
        args = (x, s, r)
        result = run_on_cpu("triton", code, args, tmp_path, monkeypatch)
        expected = float_divmod_readers_in_python(*args)
        torch.testing.assert_close(result, expected, rtol=0, atol=0)
        assert isinstance(result, torch.Tensor)
        assert torch.equal(result.signbit(), expected.signbit())


@onlyBackends(["triton"])
def test_compare_both_sides_in_the_same_precision(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    x = torch.zeros(8)
    code = _code(compare_quotient, (x, 7, 3, 7 / 3, 1.0))
    assert ast.unparse(ast.parse(code).body[-1]).count(" = s / r\n") == 1
    for s, r in (
        (7 / 3, 1.0),
        (math.nextafter(7 / 3, math.inf), 1.0),
        (7.0, 3.0),
        (math.nextafter(7.0, math.inf), 3.0),
    ):
        result = run_on_cpu("triton", code, (x, 7, 3, s, r), tmp_path, monkeypatch)
        compare = x + (s / r == 7 / 3)
        expected = torch.stack(
            [x + (s == 7 / 3), x + 1, x + math.floor(7 / 3 - s), compare, compare]
        )
        torch.testing.assert_close(result, expected)


def _unrolled_quotient(x: torch.Tensor, n: int, m: int) -> torch.Tensor:
    out = torch.empty_like(x)
    for tile in hl.tile(x.size(0)):
        acc = x[tile]
        for _ in hl.static_range(int(n / m)):
            acc = acc + 1
        out[tile] = acc
    return out


@onlyBackends(["triton", "cute"])
def test_an_explicit_integer_quotient_can_still_be_unrolled(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    x = torch.arange(8, dtype=torch.float32)
    kernel = helion.kernel(_unrolled_quotient, static_shapes=True)
    with cpu_render_target():
        for n, m in ((7, 3), (11, 3), (7, 2)):
            args = (x, n, m)
            bound = kernel.bind(args)
            code = bound.to_code(bound.config_spec.default_config())
            result = run_on_cpu(_get_backend(), code, args, tmp_path, monkeypatch)
            torch.testing.assert_close(result, x + int(n / m))


def _stored_quotient(x: torch.Tensor, n: int, m: int) -> torch.Tensor:
    out = torch.empty_like(x)
    for tile in hl.tile(x.size(0)):
        out[tile] = n / m
    return out


@onlyBackends(["triton"])
def test_quotient_precision_at_the_store(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    for dtype in (torch.int64, torch.float32):
        x = torch.zeros(8, dtype=dtype)
        args = (x, 2**24 + 1, 1)
        code = _code(_stored_quotient, args)
        # No fp64 transport for the ordinary fp32 path.
        assert ("bitcast=True" in code) == (dtype is torch.int64)
        actual = run_on_cpu("triton", code, args, tmp_path, monkeypatch)
        torch.testing.assert_close(
            actual, torch.full_like(x, 2**24 + 1), rtol=0, atol=0
        )


def _skipped_divisions(
    x: torch.Tensor, n: int, m: int, s: float, r: float
) -> torch.Tensor:
    out = torch.empty_like(x)
    for tile in hl.tile(x.size(0)):
        if x[0] > 0:
            out[tile] = (
                torch.add(x[tile], x[tile], alpha=n / m)
                + math.trunc(n / m)
                + s // r
                + torch.sym_int(s % r)
            )
        else:
            out[tile] = x[tile]
    return out


@onlyBackends(["triton"])
def test_divisions_in_a_skipped_branch(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    x = torch.ones(8)
    args = (x, -7, 3, 7.5, 2.0)
    code = _code(_skipped_divisions, args)
    result = run_on_cpu("triton", code, (-x, -7, 0, 7.5, 0.0), tmp_path, monkeypatch)
    torch.testing.assert_close(result, -x)
    result = run_on_cpu("triton", code, args, tmp_path, monkeypatch)
    torch.testing.assert_close(result, x + x * (-7 / 3) - 2 + 3 + 1)


@onlyBackends(["triton", "cute"])
def test_truncation_of_a_negative_block_width_quotient(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    x = torch.arange(8, dtype=torch.float32)
    code = _code(negative_block_quotient, (x,))
    result = run_on_cpu(_get_backend(), code, (x,), tmp_path, monkeypatch)
    torch.testing.assert_close(result, torch.stack([x - 1] * 5 + [x - 5]))


def _configured_quotients(x: torch.Tensor, n: int) -> torch.Tensor:
    out = torch.empty((2, x.size(0)), dtype=x.dtype, device=x.device)
    for tile in hl.tile(x.size(0)):
        out[0, tile] = x[tile] * (n / (tile.block_size - 1))
        out[1, tile] = x[tile] + int((tile.block_size - n) / 3)
    return out


@onlyBackends(["triton"])
def test_configured_width_and_runtime_argument_keep_their_values(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    x = torch.ones(8, dtype=torch.float64)
    kernel = helion.kernel(_configured_quotients, static_shapes=True)
    with cpu_render_target():
        bound = kernel.bind((x, 7))
        for width in (4, 8):
            code = bound.to_code(helion.Config(block_sizes=[width]))
            for n in (7, 9, 2**53 + 1):
                assert kernel.bind((x, n)) is bound
                actual = run_on_cpu("triton", code, (x, n), tmp_path, monkeypatch)
                expected = torch.stack(
                    [x * (n / (width - 1)), x + int((width - n) / 3)]
                )
                torch.testing.assert_close(actual, expected, rtol=0, atol=0)


def _static_consumers(x: torch.Tensor, n: int, m: int) -> torch.Tensor:
    out = torch.empty_like(x)
    for tile in hl.tile(x.size(0)):
        acc = x[tile] + (4, 9)[int(n / m)]
        acc = acc + (1, 2)[int(n / m) % 2]
        for _ in hl.static_range(int(n / m + 1)):
            acc = acc + 1
        for _ in hl.static_range(int(x.size(0) / 8) - 1):
            acc = acc + 2
        out[tile] = acc
    return out


@onlyBackends(["triton", "cute"])
def test_static_consumers_guard_each_quotient_input(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    kernel = helion.kernel(_static_consumers, static_shapes=False)
    with cpu_render_target():
        for size, n, m in ((8, 3, 2), (8, 1, 2), (16, 1, 2), (16, 1, 1)):
            x = torch.arange(size, dtype=torch.float32)
            args = (x, n, m)
            bound = kernel.bind(args)
            code = bound.to_code(bound.config_spec.default_config())
            result = run_on_cpu(_get_backend(), code, args, tmp_path, monkeypatch)
            expected = (
                x
                + (4, 9)[int(n / m)]
                + (1, 2)[int(n / m) % 2]
                + int(n / m + 1)
                + 2 * (size // 8 - 1)
            )
            torch.testing.assert_close(result, expected)


def _repeated_tuple(x: torch.Tensor, n: int, m: int) -> torch.Tensor:
    out = torch.empty_like(x)
    for tile in hl.tile(x.size(0)):
        count = int(n / m)
        out[tile] = x[tile] + len((4, 9) * count)
    return out


@onlyBackends(["triton", "cute"])
@pytest.mark.parametrize("suppress", [False, True])
def test_implicit_python_integer_read_guards_the_original_inputs(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, suppress: bool
) -> None:
    x = torch.zeros(8)
    kernel = helion.kernel(_repeated_tuple, static_shapes=True)
    with (
        cpu_render_target(),
        patch.object(
            HostFunction,
            "_suppress_guards_if_profiler_enabled",
            lambda env: env.shape_env.suppress_guards(),
        )
        if suppress
        else nullcontext(),
    ):
        for n, m in ((3, 2), (7, 2), (7, 3)):
            args = (x, n, m)
            bound = kernel.bind(args)
            code = bound.to_code(bound.config_spec.default_config())
            actual = run_on_cpu(_get_backend(), code, args, tmp_path, monkeypatch)
            torch.testing.assert_close(actual, x + 2 * int(n / m))


def _reduction_dimension(x: torch.Tensor, n: int, m: int) -> torch.Tensor:
    out = torch.empty_like(x)
    for tile in hl.tile(x.size(0)):
        out[tile] = torch.sum(x[tile].unsqueeze(1), dim=int(n / m))
    return out


@onlyBackends(["triton"])
def test_a_reduction_dimension_reads_the_quotient_at_binding(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    args = (torch.arange(8, dtype=torch.float32), 3, 2)
    code = _code(_reduction_dimension, args)
    actual = run_on_cpu("triton", code, args, tmp_path, monkeypatch)
    torch.testing.assert_close(actual, args[0])


def _saved_grid_choices(x: torch.Tensor, n: int, m: int) -> torch.Tensor:
    out = torch.empty_like(x)
    for tile in hl.tile(x.size(0)):
        acc = x[tile]
        for _ in hl.grid(int(n / m)):
            acc = acc + 1
        for _ in hl.grid(3):
            acc = acc + 2
        out[tile] = acc
    return out


@onlyBackends(["triton"])
def test_saved_static_ranges_keep_their_positions(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    kernel = helion.kernel(_saved_grid_choices, static_shapes=True)
    x = torch.zeros(8)
    with cpu_render_target():
        for n, choices in ((7, [True, False]), (29, [True])):
            args = (x, n, 3)
            bound = kernel.bind(args)
            config = helion.Config(block_sizes=[8], static_ranges=choices)
            code = bound.to_code(config)
            assert len(bound.config_spec.static_ranges) == len(choices)
            assert "tl.static_range" in code
            result = run_on_cpu("triton", code, args, tmp_path, monkeypatch)
            torch.testing.assert_close(result, x + int(n / 3) + 6)


_CAPTURED_SCALE = 6


def _quotient_domain(x: torch.Tensor) -> torch.Tensor:
    out = torch.empty_like(x)
    for tile in hl.tile(x.size(0)):
        factor = hl.register_tunable("factor", EnumFragment((_CAPTURED_SCALE / 2,)))
        out[tile] = x[tile] * factor
    return out


@onlyBackends(["triton"])
def test_captured_division_supplies_a_concrete_tunable_choice(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    x = torch.ones(8)
    code = _code(_quotient_domain, (x,))
    result = run_on_cpu("triton", code, (x,), tmp_path, monkeypatch)
    torch.testing.assert_close(result, x * 3)


def _scalar_trap(
    backend: str, monkeypatch: pytest.MonkeyPatch
) -> AbstractContextManager[object]:
    if backend == "cute":
        return pytest.raises(ArithmeticError, match="device trap")

    from triton.runtime.errors import InterpreterError

    from helion.runtime.triton import helpers

    def device_error(message: str) -> None:
        raise ArithmeticError(message)

    # The CPU interpreter cannot run Triton's assertion builtin.
    monkeypatch.setattr(helpers, "device_error", device_error)
    return pytest.raises(InterpreterError, match="invalid scalar arithmetic")


@onlyBackends(["triton", "cute"])
def test_invalid_division_checks_only_the_branch_that_reads_it(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    backend = _get_backend()
    x = torch.ones(8)
    code = _code(conditional_quotient, (x, -7, 3))
    skipped = run_on_cpu(backend, code, (-x, -7, 0), tmp_path, monkeypatch)
    torch.testing.assert_close(skipped, -x)
    taken = run_on_cpu(backend, code, (x, -7, 3), tmp_path, monkeypatch)
    torch.testing.assert_close(taken, x - 2)
    with _scalar_trap(backend, monkeypatch):
        run_on_cpu(backend, code, (x, -7, 0), tmp_path, monkeypatch)


@onlyBackends(["triton", "cute"])
def test_out_of_range_integer_operand_is_never_sent_as_float(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    x = torch.ones(8, dtype=torch.int64)
    code = _code(truncated_float_remainder, (x, 7.5, 2.0))
    for s, r in ((2.0**63 + 2048, 2.0**64), (2.0**65, 2.0**66)):
        with pytest.raises(OverflowError, match="scalar integer out of range"):
            run_on_cpu(_get_backend(), code, (x, s, r), tmp_path, monkeypatch)


def _store_truncated_remainder(x: torch.Tensor, s: float, r: float) -> torch.Tensor:
    out = torch.empty_like(x)
    for tile in hl.tile(x.size(0)):
        out[tile] = math.trunc(s % r)
    return out


@onlyBackends(["triton"])
def test_uint64_launch_value_is_reserved_for_floating_consumers(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    s, r = 2.0**63 + 2048, 2.0**64
    for dtype in (torch.int64, torch.float64):
        x = torch.zeros(8, dtype=dtype)
        args = (x, s, r)
        code = _code(_store_truncated_remainder, args)
        if dtype is torch.int64:
            with pytest.raises(OverflowError, match="scalar integer out of range"):
                run_on_cpu("triton", code, args, tmp_path, monkeypatch)
        else:
            actual = run_on_cpu("triton", code, args, tmp_path, monkeypatch)
            torch.testing.assert_close(actual, x + s, rtol=0, atol=0)


def _mixed_integer_reads(
    x: torch.Tensor, s: float, r: float, n: int, device_test: hl.constexpr
) -> torch.Tensor:
    out = torch.empty((2, x.size(0)), dtype=x.dtype, device=x.device)
    for tile in hl.tile(x.size(0)):
        k = math.trunc(s % r)
        out[0, tile] = k
        take = x[0] > 0 if device_test else n > 0
        if take:
            out[1, tile] = k + 1
        else:
            out[1, tile] = x[tile]
    return out


@onlyBackends(["triton", "cute"])
@pytest.mark.parametrize("device_test", [False, True])
def test_signed_range_is_checked_only_where_an_integer_is_read(
    device_test: bool, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    backend = _get_backend()
    x = torch.ones(8, dtype=torch.float64 if backend == "triton" else torch.float32)
    args = (x, 7.5, 2.0, 1, device_test)
    code = _code(_mixed_integer_reads, args)
    assert ast.unparse(ast.parse(code).body[-1]).count(" = s % r\n") == 1
    actual = run_on_cpu(backend, code, args, tmp_path, monkeypatch)
    torch.testing.assert_close(actual, torch.stack([x, x + 1]))
    # The first result fits Triton's unsigned ABI, the second needs a
    # float. The unused integer operand must stay integral in both cases.
    for s, r in ((2.0**63 + 2048, 2.0**64), (2.0**65, 2.0**66)):
        skipped = (-x, s, r, 0, device_test)
        actual = run_on_cpu(backend, code, skipped, tmp_path, monkeypatch)
        expected = torch.stack([torch.full_like(x, s), -x])
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)
        error = (
            _scalar_trap(backend, monkeypatch)
            if device_test
            else pytest.raises(OverflowError, match="scalar integer out of range")
        )
        with error:
            run_on_cpu(backend, code, (x, s, r, 1, device_test), tmp_path, monkeypatch)


def _integer_arithmetic(x: torch.Tensor, n: int, m: int) -> torch.Tensor:
    out = torch.empty((3, x.size(0)), dtype=x.dtype, device=x.device)
    for tile in hl.tile(x.size(0)):
        out[0, tile] = math.trunc(n / m) // 2 + 1
        out[1, tile] = math.trunc(n / m) % (2**31) + 1
        out[2, tile] = math.floor(n / m) + 1
    return out


@onlyBackends(["triton"])
@pytest.mark.parametrize("backend", ["triton", "tileir"])
def test_integer_arithmetic_after_a_host_division_is_signed_int64(
    backend: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    if backend == "tileir":
        monkeypatch.setenv("ENABLE_TILE", "1")
    x = torch.zeros(8, dtype=torch.int64)
    kernel = helion.kernel(_integer_arithmetic, backend=backend, static_shapes=True)
    with cpu_render_target():
        bound = cpu_bind(kernel, (x, 7, 3))
        code = bound.to_code(bound.config_spec.default_config())
    # Each host operation can return INT32_MAX, which the launcher
    # passes as an int32. The addition in the kernel needs one more bit.
    for n in (2**32 - 2, 2**31 - 1):
        result = run_on_cpu("triton", code, (x, n, 1), tmp_path, monkeypatch)
        expected = torch.stack([x + n // 2 + 1, x + n % (2**31) + 1, x + n + 1])
        torch.testing.assert_close(result, expected)


def _scaled_width(x: torch.Tensor) -> torch.Tensor:
    out = torch.empty((2, x.size(0)), dtype=x.dtype, device=x.device)
    for tile in hl.tile(x.size(0), block_size=4):
        out[0, tile] = math.trunc((-4503599627370497 * tile.block_size) / 3)
        out[1, tile] = torch.sym_int((4503599627370497 * tile.block_size) / 3)
    return out


@onlyBackends(["triton", "cute"])
def test_scaled_width_truncates_the_rounded_python_quotient(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    x = torch.zeros(8, dtype=torch.int64)
    code = _code(_scaled_width, (x,))
    positive = 4503599627370497 * 4
    value = math.trunc(positive / 3)
    assert value == positive // 3 + 1
    result = run_on_cpu(_get_backend(), code, (x,), tmp_path, monkeypatch)
    torch.testing.assert_close(result, torch.stack([x - value, x + value]))


def _list_store(x: torch.Tensor, n: int, m: int) -> torch.Tensor:
    out = torch.empty_like(x)
    for tile in hl.tile(x.size(0)):
        items = [None, None]
        alias = items
        items[int(n / m)] = x[tile]
        out[tile] = items[int(n / m)] + alias[int(n / m)]
    return out


@onlyBackends(["triton", "cute"])
def test_integer_quotient_selects_a_single_list_element_for_assignment(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    x = torch.arange(8, dtype=torch.float32)
    args = (x, 3, 2)
    code = _code(_list_store, args)
    result = run_on_cpu(_get_backend(), code, args, tmp_path, monkeypatch)
    torch.testing.assert_close(result, x + x)


def _compound_bounds(x: torch.Tensor, n: int, m: int, p: int, q: int) -> torch.Tensor:
    out = torch.empty_like(x)
    for tile in hl.tile(x.size(0)):
        acc = x[tile]
        for _ in hl.static_range(int(n / m) % int(p / q)):
            acc = acc + 1
        for _ in hl.grid(int(n / m) // int(p / q)):
            acc = acc + 10
        out[tile] = acc
    return out


@onlyBackends(["triton", "cute"])
def test_compound_static_ranges_guard_both_quotients(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    x = torch.ones(8)
    kernel = helion.kernel(_compound_bounds, static_shapes=True)
    with cpu_render_target():
        for n, m, p, q in ((11, 2, 7, 2), (11, 2, 7, 3), (13, 2, 7, 3)):
            args = (x, n, m, p, q)
            bound = kernel.bind(args)
            assert len(bound.config_spec.static_ranges) == 1
            code = bound.to_code(helion.Config(block_sizes=[8], static_ranges=[True]))
            result = run_on_cpu(_get_backend(), code, args, tmp_path, monkeypatch)
            a, b = int(n / m), int(p / q)
            torch.testing.assert_close(result, x + a % b + 10 * (a // b))


def _captured_bound(x: torch.Tensor, n: int) -> torch.Tensor:
    scale = _CAPTURED_SCALE
    out = torch.empty_like(x)
    for tile in hl.tile(x.size(0)):
        acc = x[tile]
        for _ in hl.static_range(int(scale / 2)):
            acc = acc + 1
        for _ in hl.static_range(int(_CAPTURED_SCALE / n)):
            acc = acc + 10
        out[tile] = acc
    return out


@onlyBackends(["triton", "cute"])
def test_static_quotient_guards_only_runtime_inputs(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    x = torch.ones(8)
    kernel = helion.kernel(_captured_bound, static_shapes=True)
    with cpu_render_target():
        for n in (2, 3):
            args = (x, n)
            bound = kernel.bind(args)
            code = bound.to_code(bound.config_spec.default_config())
            result = run_on_cpu(_get_backend(), code, args, tmp_path, monkeypatch)
            torch.testing.assert_close(result, x + 3 + 10 * int(_CAPTURED_SCALE / n))
