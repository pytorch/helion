"""An in-place method computes what its functional form computes.

Inductor registers a lowering for the few in-place overloads it meets, and
``inductor_lowering._functional_twins`` lowers those as their functional
twins.  A unary or a pointwise method such as ``x.abs_()``, ``x.floor_()``,
``x.fmod_(y)`` or ``x.clamp_max_(b)`` had neither, and its kernel did not
compile (it reached Inductor's fallback).  It is the op on its operands,
with the tensor's dtype kept: the trace decomposes it into the functional
form and a ``copy_`` of the result (``device_ir._kept_in_the_tensor``), so
the graph holds the op's own nodes.
"""

from __future__ import annotations

import functools
from pathlib import Path
import tempfile
import unittest

import pytest
import torch

import helion
from helion._compiler.device_ir import _get_custom_decomp_table
from helion._compiler.inductor_lowering import _functional_twins
from helion._testing import TestCase
from helion._testing import cpu_render_target
from helion._testing import onlyBackends
from helion._testing import skipIfCute
from helion._testing import skipIfRefEager
from helion._testing.cute_codegen import cpu_bind
from helion._testing.triton_codegen import interpret_triton_selection
import helion.language as hl

pytestmark = pytest.mark.cpu_only

_FP8 = (torch.float8_e4m3fn, torch.float8_e5m2)


def _in_place(x: torch.Tensor) -> torch.Tensor:
    out = torch.empty([12, x.size(0)], dtype=x.dtype, device=x.device)
    for tile in hl.tile(x.size(0)):
        a = x[tile]
        a.abs_()
        out[0, tile] = a
        b = x[tile]
        b.neg_()
        out[1, tile] = b
        c = x[tile]
        c.floor_()
        out[2, tile] = c
        d = x[tile]
        d.trunc_()
        out[3, tile] = d
        e = x[tile]
        e.ceil_()
        out[4, tile] = e
        f = x[tile]
        f.round_()
        out[5, tile] = f
        g = x[tile]
        g.sign_()
        out[6, tile] = g
        h = x[tile]
        h.reciprocal_()
        out[7, tile] = h
        i = x[tile]
        i.exp_()
        out[8, tile] = i
        j = x[tile]
        j.tanh_()
        out[9, tile] = j
        k = x[tile]
        k.rsqrt_()
        out[10, tile] = k
        # An alias: ``negative_`` is ``neg_``.
        m = x[tile]
        m.negative_()
        out[11, tile] = m
    return out


def _functional(x: torch.Tensor) -> torch.Tensor:
    out = torch.empty([12, x.size(0)], dtype=x.dtype, device=x.device)
    for tile in hl.tile(x.size(0)):
        a = x[tile]
        out[0, tile] = torch.abs(a)
        b = x[tile]
        out[1, tile] = torch.neg(b)
        c = x[tile]
        out[2, tile] = torch.floor(c)
        d = x[tile]
        out[3, tile] = torch.trunc(d)
        e = x[tile]
        out[4, tile] = torch.ceil(e)
        f = x[tile]
        out[5, tile] = torch.round(f)
        g = x[tile]
        out[6, tile] = torch.sign(g)
        h = x[tile]
        out[7, tile] = torch.reciprocal(h)
        i = x[tile]
        out[8, tile] = torch.exp(i)
        j = x[tile]
        out[9, tile] = torch.tanh(j)
        k = x[tile]
        out[10, tile] = torch.rsqrt(k)
        m = x[tile]
        out[11, tile] = torch.negative(m)
    return out


def _integers_in_place(x: torch.Tensor) -> torch.Tensor:
    out = torch.empty([3, x.size(0)], dtype=x.dtype, device=x.device)
    for tile in hl.tile(x.size(0)):
        a = x[tile]
        a.abs_()
        out[0, tile] = a
        b = x[tile]
        b.neg_()
        out[1, tile] = b
        c = x[tile]
        c.sign_()
        out[2, tile] = c
    return out


def _integers_functional(x: torch.Tensor) -> torch.Tensor:
    out = torch.empty([3, x.size(0)], dtype=x.dtype, device=x.device)
    for tile in hl.tile(x.size(0)):
        a = x[tile]
        out[0, tile] = torch.abs(a)
        b = x[tile]
        out[1, tile] = torch.neg(b)
        c = x[tile]
        out[2, tile] = torch.sign(c)
    return out


def _pointwise_in_place(x: torch.Tensor) -> torch.Tensor:
    out = torch.empty([7, x.size(0)], dtype=x.dtype, device=x.device)
    for tile in hl.tile(x.size(0)):
        y = x[tile] + 1
        a = x[tile]
        a.fmod_(y)
        out[0, tile] = a
        b = x[tile]
        b.remainder_(0.7)
        out[1, tile] = b
        c = x[tile]
        c.atan2_(y)
        out[2, tile] = c
        d = x[tile]
        d.copysign_(-1.0)
        out[3, tile] = d
        e = x[tile]
        e.fmod_(0.7)
        out[4, tile] = e
        f = x[tile]
        f.addcmul_(y, y, value=0.5)
        out[5, tile] = f
        g = x[tile]
        g.addcdiv_(y, y, value=0.5)
        out[6, tile] = g
    return out


def _pointwise_functional(x: torch.Tensor) -> torch.Tensor:
    out = torch.empty([7, x.size(0)], dtype=x.dtype, device=x.device)
    for tile in hl.tile(x.size(0)):
        y = x[tile] + 1
        a = x[tile]
        out[0, tile] = torch.fmod(a, y)
        b = x[tile]
        out[1, tile] = torch.remainder(b, 0.7)
        c = x[tile]
        out[2, tile] = torch.atan2(c, y)
        d = x[tile]
        out[3, tile] = torch.copysign(d, -1.0)
        e = x[tile]
        out[4, tile] = torch.fmod(e, 0.7)
        f = x[tile]
        out[5, tile] = torch.addcmul(f, y, y, value=0.5)
        g = x[tile]
        out[6, tile] = torch.addcdiv(g, y, y, value=0.5)
    return out


def _decomposed_in_place(x: torch.Tensor) -> torch.Tensor:
    out = torch.empty([6, x.size(0)], dtype=x.dtype, device=x.device)
    for tile in hl.tile(x.size(0)):
        y = x[tile] + 1
        a = x[tile]
        a.clamp_max_(0.5)
        out[0, tile] = a
        b = x[tile]
        b.clamp_(0.25, 0.75)
        out[1, tile] = b
        c = x[tile]
        c.pow_(3)
        out[2, tile] = c
        d = x[tile]
        d.pow_(2)
        out[3, tile] = d
        e = x[tile]
        e.square_()
        out[4, tile] = e
        f = x[tile]
        f.lerp_(y, 0.3)
        out[5, tile] = f
    return out


def _decomposed_functional(x: torch.Tensor) -> torch.Tensor:
    out = torch.empty([6, x.size(0)], dtype=x.dtype, device=x.device)
    for tile in hl.tile(x.size(0)):
        y = x[tile] + 1
        a = x[tile]
        out[0, tile] = torch.clamp_max(a, 0.5)
        b = x[tile]
        out[1, tile] = torch.clamp(b, 0.25, 0.75)
        c = x[tile]
        out[2, tile] = torch.pow(c, 3)
        d = x[tile]
        out[3, tile] = torch.pow(d, 2)
        e = x[tile]
        out[4, tile] = torch.square(e)
        f = x[tile]
        out[5, tile] = torch.lerp(f, y, 0.3)
    return out


def _rounded_to_decimals(x: torch.Tensor) -> torch.Tensor:
    out = torch.empty_like(x)
    for tile in hl.tile(x.size(0)):
        a = x[tile]
        a.round_(decimals=1)
        out[tile] = a
    return out


def _fp8_compares_in_place(x: torch.Tensor) -> torch.Tensor:
    out = torch.empty([3, x.size(0)], dtype=x.dtype, device=x.device)
    for tile in hl.tile(x.size(0)):
        a = x[tile]
        a.eq_(0.3)
        out[0, tile] = a
        b = x[tile]
        b.gt_(0.3)
        out[1, tile] = b
        c = x[tile]
        c.ne_(1e9)
        out[2, tile] = c
    return out


def _wider_operand_in_place(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    out = torch.empty([4, x.size(0)], dtype=x.dtype, device=x.device)
    for tile in hl.tile(x.size(0)):
        a = x[tile]
        a.remainder_(y[tile])
        out[0, tile] = a
        b = x[tile]
        b.fmod_(y[tile])
        out[1, tile] = b
        c = x[tile]
        c.eq_(y[tile])
        out[2, tile] = c
        d = x[tile]
        d.lt_(y[tile])
        out[3, tile] = d
    return out


def _wider_operand_functional(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    out = torch.empty([4, x.size(0)], dtype=x.dtype, device=x.device)
    for tile in hl.tile(x.size(0)):
        a = x[tile]
        out[0, tile] = torch.remainder(a, y[tile]).to(x.dtype)
        b = x[tile]
        out[1, tile] = torch.fmod(b, y[tile]).to(x.dtype)
        c = x[tile]
        out[2, tile] = torch.eq(c, y[tile]).to(x.dtype)
        d = x[tile]
        out[3, tile] = torch.lt(d, y[tile]).to(x.dtype)
    return out


def _fp8_compares_functional(x: torch.Tensor) -> torch.Tensor:
    out = torch.empty([3, x.size(0)], dtype=x.dtype, device=x.device)
    for tile in hl.tile(x.size(0)):
        a = x[tile]
        out[0, tile] = torch.eq(a, 0.3).to(x.dtype)
        b = x[tile]
        out[1, tile] = torch.gt(b, 0.3).to(x.dtype)
        c = x[tile]
        out[2, tile] = torch.ne(c, 1e9).to(x.dtype)
    return out


def _integer_clamps_in_place(x: torch.Tensor) -> torch.Tensor:
    out = torch.empty([2, x.size(0)], dtype=x.dtype, device=x.device)
    for tile in hl.tile(x.size(0)):
        a = x[tile]
        a.clamp_max_(300)
        out[0, tile] = a
        b = x[tile]
        b.clamp_(-200, 300)
        out[1, tile] = b
    return out


def _integer_clamps_functional(x: torch.Tensor) -> torch.Tensor:
    out = torch.empty([2, x.size(0)], dtype=x.dtype, device=x.device)
    for tile in hl.tile(x.size(0)):
        a = x[tile]
        out[0, tile] = torch.clamp_max(a, 300)
        b = x[tile]
        out[1, tile] = torch.clamp(b, -200, 300)
    return out


def _power_of_an_integer(x: torch.Tensor) -> torch.Tensor:
    out = torch.empty_like(x)
    for tile in hl.tile(x.size(0)):
        a = x[tile]
        a.pow_(0.5)
        out[tile] = a
    return out


def _comparisons_in_place(x: torch.Tensor) -> torch.Tensor:
    out = torch.empty([4, x.size(0)], dtype=x.dtype, device=x.device)
    for tile in hl.tile(x.size(0)):
        y = x[tile] * -1
        a = x[tile]
        a.eq_(0)
        out[0, tile] = a
        b = x[tile]
        b.lt_(3)
        out[1, tile] = b
        c = x[tile]
        c.ge_(y)
        out[2, tile] = c
        # The conjugate of a real tensor is the tensor.
        d = x[tile]
        d.conj_physical_()
        out[3, tile] = d
    return out


def _exponential_of_an_integer(x: torch.Tensor) -> torch.Tensor:
    out = torch.empty_like(x)
    for tile in hl.tile(x.size(0)):
        a = x[tile]
        a.exp_()
        out[tile] = a
    return out


@functools.cache
def _render(fn: object, dtype: torch.dtype, other: torch.dtype | None = None) -> str:
    """``fn``'s generated code for a ``dtype`` operand, and a second one of
    the dtype ``other`` if ``fn`` takes two, bound on the CPU."""
    # A one-byte float tensor is made from its bytes: eager fills none.
    x = (
        torch.zeros(64, dtype=torch.uint8).view(dtype)
        if dtype in _FP8
        else torch.ones(64, dtype=dtype)
    )
    operands = (x,) if other is None else (x, torch.ones(64, dtype=other))
    with cpu_render_target():
        bound = cpu_bind(
            helion.kernel(fn, static_shapes=True),  # pyrefly: ignore [bad-argument-type]
            operands,
        )
        return bound.to_code(bound.config_spec.default_config())


def _device_statements(code: str) -> list[str]:
    """The statements of the device function in ``code``."""
    start = code.index("def _helion")
    body = code[start : code.index("\ndef ", start)].splitlines()[1:]
    return [line for line in body if line.strip() and "# src[" not in line]


@onlyBackends(["triton", "cute"])
class TestInPlaceMethods(TestCase):
    @skipIfRefEager("checks the generated code")
    def test_a_unary_method_generates_its_functional_forms_statements(self) -> None:
        for in_place, functional, dtype in (
            (_in_place, _functional, torch.float32),
            # A 16-bit tensor's math runs in float32 and is rounded back.
            (_in_place, _functional, torch.float16),
            (_integers_in_place, _integers_functional, torch.int32),
        ):
            with self.subTest(dtype=dtype):
                statements = _device_statements(_render(in_place, dtype))
                self.assertEqual(
                    statements, _device_statements(_render(functional, dtype))
                )
                self.assertGreater(len(statements), 8)

    @skipIfCute("Triton's interpreter runs Triton code")
    @skipIfRefEager("runs the generated code")
    def test_integer_methods_are_eagers_in_triton_s_interpreter(self) -> None:
        x = torch.arange(-32, 32, dtype=torch.int32)
        with (
            tempfile.TemporaryDirectory() as directory,
            pytest.MonkeyPatch.context() as monkeypatch,
        ):
            got = interpret_triton_selection(
                _render(_integers_in_place, torch.int32),
                (x,),
                Path(directory) / "in_place.py",
                monkeypatch,
            )
        expected = torch.stack([x.clone().abs_(), x.clone().neg_(), x.clone().sign_()])
        self.assertTrue(torch.equal(got, expected))
        self.assertEqual(got.dtype, torch.int32)

    @skipIfRefEager("checks the generated code")
    def test_a_pointwise_method_generates_its_functional_forms_statements(
        self,
    ) -> None:
        # A second operand, a tensor or a number, and a keyword are read as
        # the functional form reads them: seven calls of six methods, in
        # float32 and in float16, whose remainders, atan2, copysign and
        # scaled products are computed in float32.  (No ``hypot_`` and no
        # power by a tensor here: their functional forms do not compile on
        # every backend.)
        for dtype in (torch.float32, torch.float16):
            with self.subTest(dtype=dtype):
                statements = _device_statements(_render(_pointwise_in_place, dtype))
                self.assertEqual(
                    statements,
                    _device_statements(_render(_pointwise_functional, dtype)),
                )
                self.assertGreater(len(statements), 16)

    @skipIfRefEager("checks the generated code")
    def test_a_decomposed_method_generates_its_functional_forms_statements(
        self,
    ) -> None:
        # A clamp by a bound, a power, a square and an interpolation: the
        # methods whose functional form is decomposed itself or has another
        # overload.  The functional form's own rules decide what they
        # compute, a written integer bound outside an integer dtype among
        # them (``x_uint8.clamp_max_(300)`` changes nothing in eager, where
        # a clamp by the converted bound is a minimum with 44).
        for in_place, functional, dtype in (
            (_decomposed_in_place, _decomposed_functional, torch.float32),
            (_decomposed_in_place, _decomposed_functional, torch.float16),
            (_integer_clamps_in_place, _integer_clamps_functional, torch.uint8),
        ):
            with self.subTest(dtype=dtype):
                statements = _device_statements(_render(in_place, dtype))
                self.assertEqual(
                    statements, _device_statements(_render(functional, dtype))
                )
                self.assertGreater(len(statements), 4)

    @skipIfCute("Triton's interpreter runs Triton code")
    @skipIfRefEager("runs the generated code")
    def test_a_comparison_is_stored_in_the_tensors_dtype(self) -> None:
        # ``x.eq_(0)`` keeps the dtype of ``x``: the comparison's bool is
        # converted to it, as eager's method does.  ``x.conj_physical_()``
        # of a real tensor leaves it as it is.
        x = torch.arange(-32, 32, dtype=torch.int32)
        with (
            tempfile.TemporaryDirectory() as directory,
            pytest.MonkeyPatch.context() as monkeypatch,
        ):
            got = interpret_triton_selection(
                _render(_comparisons_in_place, torch.int32),
                (x,),
                Path(directory) / "comparisons.py",
                monkeypatch,
            )
        expected = torch.stack(
            [
                x.clone().eq_(0),
                x.clone().lt_(3),
                x.clone().ge_(x * -1),
                x.clone().conj_physical_(),
            ]
        )
        self.assertTrue(torch.equal(got, expected))
        self.assertEqual(got.dtype, torch.int32)

    @skipIfRefEager("checks the generated code")
    def test_a_method_with_a_wider_operand_generates_its_functional_forms_statements(
        self,
    ) -> None:
        # ``x.remainder_(y)`` with a ``y`` of a wider dtype is computed in
        # that dtype and converted to the tensor's, as the functional form
        # is: the node that is lowered is the op's own, with the op's dtype.
        # (An operand narrowed to the tensor's dtype ahead of the op gives
        # another remainder for a ``y`` past it.)
        for dtype, other in (
            (torch.int8, torch.int64),
            (torch.float32, torch.float64),
            (torch.float16, torch.float32),
        ):
            with self.subTest(dtype=dtype, other=other):
                statements = _device_statements(
                    _render(_wider_operand_in_place, dtype, other)
                )
                self.assertEqual(
                    statements,
                    _device_statements(
                        _render(_wider_operand_functional, dtype, other)
                    ),
                )
                self.assertGreater(len(statements), 8)

    @skipIfCute("the constants are Triton's")
    @skipIfRefEager("checks the generated code")
    def test_a_number_compared_in_place_with_an_fp8_value_is_the_functional_forms(
        self,
    ) -> None:
        # The compare that ``x.eq_(0.3)`` is decomposed into is the author's:
        # its number is written as eager converts it (0.3 is 0.3125, 1e9 is
        # the value the dtype saturates to), as ``torch.eq(x, 0.3)`` has it,
        # and not as the fp8 constant that no fp8 dtype holds.
        for dtype, large in zip(_FP8, ("448.0", "float('inf')"), strict=True):
            with self.subTest(dtype=dtype):
                code = _render(_fp8_compares_in_place, dtype)
                self.assertEqual(
                    _device_statements(code),
                    _device_statements(_render(_fp8_compares_functional, dtype)),
                )
                self.assertEqual(code.count("tl.full([], 0.3125, tl.float32)"), 2)
                self.assertEqual(code.count(f"tl.full([], {large}, tl.float32)"), 1)
                self.assertNotIn("tl.full([], 0.3,", code)

    @skipIfRefEager("binds a kernel")
    def test_rounding_to_decimals_in_place_is_refused(self) -> None:
        # ``torch.round(x, decimals=d)`` is Inductor's decomposition, which
        # multiplies by a reciprocal where eager divides: the method is not
        # given that form.
        with self.assertRaisesRegex(
            helion.exc.InductorLoweringError,
            r"aten\.round_\.decimals calls the operation's eager kernel",
        ):
            _render(_rounded_to_decimals, torch.float32)

    def test_which_overloads_the_trace_decomposes(self) -> None:
        decomposed = _get_custom_decomp_table()
        for overload in (
            torch.ops.aten.abs_.default,
            torch.ops.aten.fmod_.Scalar,
            torch.ops.aten.eq_.Tensor,
            torch.ops.aten.clamp_max_.default,
            torch.ops.aten.pow_.Scalar,
        ):
            self.assertIn(overload, decomposed)
        # The functional overload of the same name is another operation
        # (``aten.polygamma`` takes its arguments in the other order), or
        # departs from eager (``aten.round.decimals``).
        self.assertNotIn(torch.ops.aten.polygamma_.default, decomposed)
        self.assertNotIn(torch.ops.aten.round_.decimals, decomposed)
        # A method that Inductor lowers keeps its way, as its functional
        # twin, and no decomposed method is one.
        twins = _functional_twins()
        self.assertIs(twins[torch.ops.aten.mul_.Tensor], torch.ops.aten.mul.Tensor)
        self.assertNotIn(torch.ops.aten.mul_.Tensor, decomposed)
        self.assertNotIn(torch.ops.aten.abs_.default, twins)

    @skipIfRefEager("binds a kernel")
    def test_a_result_the_tensor_cannot_hold_is_eagers_error(self) -> None:
        # ``int_tensor.exp_()`` raises in eager: a float result cannot be cast
        # to the integer tensor.  The traced method raises the same.
        x = torch.ones(64, dtype=torch.int32)
        with self.assertRaisesRegex(RuntimeError, "can't be cast"):
            x.clone().exp_()
        with self.assertRaisesRegex(helion.exc.TorchOpTracingError, "can't be cast"):
            cpu_bind(helion.kernel(_exponential_of_an_integer), (x,))
        # A decomposed method keeps the functional form's result in the
        # tensor, and refuses one the tensor cannot hold as well.
        with self.assertRaisesRegex(RuntimeError, "can't be cast"):
            x.clone().pow_(0.5)
        with self.assertRaisesRegex(helion.exc.TorchOpTracingError, "can't be cast"):
            cpu_bind(helion.kernel(_power_of_an_integer), (x,))


if __name__ == "__main__":
    unittest.main()
