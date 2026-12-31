"""A Python host scalar (a SymFloat or SymInt) in fp16/bf16 arithmetic.

Torch computes ``x * s``, ``x + s``, ``s - x`` on a 16-bit ``x`` at float32
opmath with the scalar at float32, rounding only the result.  A SymFloat
operand (``1.0 / n`` with dynamic shapes, or a float kernel argument) or a
SymInt operand (``n``, or an int kernel argument) was rounded to the 16-bit
dtype first, so these results differed from eager, and from a static-shape
literal scalar, in many elements.  A scalar computed from a full slice's
size, a constant with static shapes, computes at float32 too.

Static literals and the ``alpha=`` keyword must also preserve the result's
16-bit rounding before a later conversion to float32.
"""

from __future__ import annotations

import math

import torch

import helion
from helion._testing import DEVICE
from helion._testing import TestCase
from helion._testing import code_and_output
from helion._testing import onlyBackends
from helion._testing import skipIfRefEager
from helion._testing import skipIfRocm
from helion._testing import skipIfTileIR
from helion.autotuner import EnumFragment
import helion.language as hl


@helion.kernel(autotune_effort="none")
def config_scalar_conversions(
    x: torch.Tensor, y: torch.Tensor, s: float
) -> tuple[torch.Tensor, torch.Tensor]:
    e = hl.register_tunable("e", EnumFragment((0.1, 2.5)))
    h = e + 0.2
    n = hl.register_tunable("big", EnumFragment((2**62 + 2**38 + 1, 5)))
    m = n + 1
    out = torch.empty([7, x.size(0)], dtype=x.dtype, device=x.device)
    wide = torch.empty_like(x, dtype=torch.float64)
    for tile in hl.tile(x.size(0)):
        a, b = x[tile], y[tile]
        out[0, tile] = torch.full_like(a, n)
        out[1, tile] = a.masked_fill(a > 0, m)
        out[2, tile] = a * (2**31 + 129)
        out[3, tile] = a * (2**62 + 2**38 + 1)
        out[4, tile] = torch.add(a, b, alpha=e)
        out[5, tile] = torch.addcmul(a, b, b, value=h)
        out[6, tile] = torch.addcdiv(a, a, b, value=s)
        wide[tile] = a.double() * h
    return out, wide


@helion.kernel(autotune_effort="none")
def constexpr_integer_fill(out: torch.Tensor, value: hl.constexpr) -> torch.Tensor:
    for tile in hl.tile(out.numel()):
        out[tile] = hl.full([tile], value, dtype=out.dtype)
    return out


@helion.kernel(autotune_effort="none")
def runtime_integer_fill(out: torch.Tensor, value: float) -> torch.Tensor:
    for tile in hl.tile(out.numel()):
        out[tile] = hl.full([tile], value, dtype=out.dtype)
    return out


@helion.kernel(static_shapes=False, autotune_effort="none")
def scalar_arith(x: torch.Tensor, scale: float) -> torch.Tensor:
    m, n = x.shape
    out = torch.empty([5, m, n], dtype=x.dtype, device=x.device)
    for tile_m, tile_n in hl.tile([m, n]):
        v = x[tile_m, tile_n]
        out[0, tile_m, tile_n] = v * (1.0 / n)
        out[1, tile_m, tile_n] = v + 7.3 / n
        out[2, tile_m, tile_n] = 7.3 / n - v
        out[3, tile_m, tile_n] = v * scale
        out[4, tile_m, tile_n] = v * scale + v * scale
    return out


@helion.kernel(autotune_effort="none")
def boolean_sums(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    out = torch.zeros([4, x.size(0)], dtype=torch.int32, device=x.device)
    for tile in hl.tile(x.size(0)):
        a, b = x[tile] > 0, y[tile] > 0
        out[0, tile] = torch.add(a, b, alpha=2).int()
        out[1, tile] = torch.add(a, b, alpha=-1).int()
        out[2, tile] = torch.add(a, b, alpha=0).int()
        # (A mask has to be a boolean.)
        mask = torch.add(a, b, alpha=False)
        ones = hl.full([tile], 1, dtype=torch.int32)
        hl.store(out, [3, tile], ones, extra_mask=mask)
    return out


@helion.kernel(static_shapes=False, autotune_effort="none")
def scalar_carry(x: torch.Tensor, eps: float) -> torch.Tensor:
    m, n = x.shape
    out = torch.empty([m], dtype=x.dtype, device=x.device)
    for tile_m in hl.tile(m):
        acc = hl.zeros([tile_m], dtype=x.dtype)
        for tile_n in hl.tile(n, block_size=16):
            acc = acc + eps
            acc = acc + x[tile_m, tile_n].sum(-1) * (1.0 / n)
        out[tile_m] = acc
    return out


@helion.kernel(static_shapes=False, autotune_effort="none")
def int_scalar_arith(x: torch.Tensor, k: int) -> torch.Tensor:
    m, n = x.shape
    out = torch.empty([5, m, n], dtype=x.dtype, device=x.device)
    for tile_m, tile_n in hl.tile([m, n]):
        v = x[tile_m, tile_n]
        out[0, tile_m, tile_n] = v * k
        out[1, tile_m, tile_n] = v + k
        out[2, tile_m, tile_n] = (n + 2000) - v
        out[3, tile_m, tile_n] = v / n
        out[4, tile_m, tile_n] = v * k + v * k
    return out


@helion.kernel(static_shapes=False, autotune_effort="none")
def reciprocal_then_mul(x: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
    m, n = x.shape
    out = torch.empty([2, m, n], dtype=x.dtype, device=x.device)
    for tile_m, tile_n in hl.tile([m, n]):
        v = x[tile_m, tile_n]
        out[0, tile_m, tile_n] = torch.reciprocal(v) * w[tile_m, tile_n]
        out[1, tile_m, tile_n] = 7.3 / v
    return out


@helion.kernel(autotune_effort="none")
def literal_arith_then_widen(x: torch.Tensor) -> torch.Tensor:
    m, n = x.shape
    out = torch.empty([9, m, n], dtype=torch.float32, device=x.device)
    for tile_m, tile_n in hl.tile([m, n]):
        v = x[tile_m, tile_n]
        out[0, tile_m, tile_n] = (v * 3).to(torch.float32)
        out[1, tile_m, tile_n] = (v * 0.0657).to(torch.float32)
        out[2, tile_m, tile_n] = (v + 0.1).to(torch.float32)
        out[3, tile_m, tile_n] = (0.1 - v).to(torch.float32)
        out[4, tile_m, tile_n] = (v / 3).to(torch.float32)
        out[5, tile_m, tile_n] = v.to(torch.float32) * 3
        out[6, tile_m, tile_n] = v.to(torch.float32) + 0.1
        out[7, tile_m, tile_n] = torch.add(v, v, alpha=3).to(torch.float32)
        out[8, tile_m, tile_n] = torch.add(v, 0.1, alpha=2).to(torch.float32)
    return out


@helion.kernel(static_shapes=True, autotune_effort="none")
def row_size_arith(x: torch.Tensor) -> torch.Tensor:
    m, n = x.shape
    out = torch.empty([3, m, n], dtype=x.dtype, device=x.device)
    for tile_m in hl.tile(m):
        v = x[tile_m, :]
        out[0, tile_m, :] = v + v.size(1) / 3
        out[1, tile_m, :] = v * (1.0 / v.size(1))
        out[2, tile_m, :] = (v.size(1) + 2000) - v
    return out


def _scalar_arith_reference(x: torch.Tensor, scale: float) -> torch.Tensor:
    n = x.shape[1]
    return torch.stack(
        [
            x * (1.0 / n),
            x + 7.3 / n,
            7.3 / n - x,
            x * scale,
            x * scale + x * scale,
        ]
    )


@onlyBackends(["triton", "cute"])
class TestScalarFloatOpmath(TestCase):
    def test_boolean_add_with_a_runtime_scale(self) -> None:
        @helion.kernel(static_shapes=True, autotune_effort="none")
        def combine(x, y, scale: int):
            out = torch.empty_like(x)
            for tile in hl.tile(x.size(0)):
                out[tile] = torch.add(x[tile], y[tile], alpha=scale)
            return out

        x = torch.tensor([False, True, False, True], device=DEVICE)
        y = torch.tensor([False, False, True, True], device=DEVICE)
        for scale in (2, 0, -1):
            torch.testing.assert_close(
                combine(x, y, scale), torch.add(x, y, alpha=scale)
            )

    @skipIfRefEager("checks compiled lowering, CUDA eager lacks boolean addcmul")
    def test_boolean_addcmul_with_a_runtime_scale(self) -> None:
        @helion.kernel(static_shapes=True, autotune_effort="none")
        def combine(x, y, z, scale: int):
            out = torch.empty_like(x)
            for t in hl.tile(x.size(0)):
                out[t] = torch.addcmul(x[t], y[t], z[t], value=scale)
            return out

        x = torch.tensor([False, False, False, True], device=DEVICE)
        y = torch.tensor([True, True, False, False], device=DEVICE)
        z = torch.tensor([False, True, True, False], device=DEVICE)
        for scale in (2, 0, -1):
            expected = x | (bool(scale) & y & z)
            torch.testing.assert_close(combine(x, y, z, scale), expected)

    @onlyBackends(["triton"])
    def test_atomic_double_operands(self) -> None:
        @helion.kernel(static_shapes=True, autotune_effort="none")
        def update(x):
            e = hl.register_tunable("e", EnumFragment((0.1, 2.5)))
            for tile in hl.tile(x.size(1)):
                hl.atomic_xchg(x, [0, tile], e)
                hl.atomic_cas(x, [1, tile], e, 0.3)
                hl.atomic_add(x, [2, tile], e + 0.2)
            return x

        x = torch.zeros((3, 16), dtype=torch.float64, device=DEVICE)
        x[1].fill_(0.1)
        expected = torch.tensor([0.1, 0.3, 0.1 + 0.2], device=DEVICE, dtype=x.dtype)
        torch.testing.assert_close(
            update(x), expected[:, None].expand_as(x), atol=0, rtol=0
        )

    def test_config_scalar_conversions(self) -> None:
        x = torch.arange(64, device=DEVICE, dtype=torch.float32)
        y = torch.full_like(x, 2)
        y[0] = 1e-20  # addcmul must retain a subnormal product here.
        n = 2**62 + 2**38 + 1
        h = 0.1 + 0.2
        out, wide = config_scalar_conversions(x, y, 0.5)
        expected = torch.stack(
            [
                torch.full_like(x, n),
                x.masked_fill(x > 0, n + 1),
                x * (2**31 + 129),
                x * n,
                torch.add(x, y, alpha=0.1),
                torch.addcmul(x, y, y, value=h),
                torch.addcdiv(x, x, y, value=0.5),
            ]
        )
        torch.testing.assert_close(out, expected, rtol=0, atol=0)
        torch.testing.assert_close(wide, x.double() * h, rtol=0, atol=0)

    @onlyBackends(["triton"])
    @skipIfRefEager("reads compiler state, which ref mode does not build")
    def test_integer_fill_preserves_python_scalar_conversion(self) -> None:
        # Fractional truncation, bool truth conversion, float32 precision, and
        # float64 integer precision each need a distinct boundary witness.
        for value, dtype in (
            (0.5, torch.int32),
            (-2.75, torch.int32),
            (16777217.0, torch.int64),
            (2**53 + 1, torch.int64),
            (2**63 - 1, torch.int64),
            (0.5, torch.bool),
            (-0.0, torch.bool),
            (float("nan"), torch.bool),
        ):
            with self.subTest(value=value, dtype=dtype):
                out = torch.empty(33, device=DEVICE, dtype=dtype)
                bound = constexpr_integer_fill.bind((out, value))
                result = bound.compile_config(helion.Config(block_sizes=[32]))(
                    out, value
                )
                torch.testing.assert_close(
                    result, torch.full_like(out, value), rtol=0, atol=0
                )

    @onlyBackends(["triton"])
    @skipIfRefEager("reads compiler state, which ref mode does not build")
    def test_integer_fill_runtime_scalar(self) -> None:
        out = torch.empty(33, device=DEVICE, dtype=torch.int32)
        bound = runtime_integer_fill.bind((out, 0.5))
        compiled = bound.compile_config(helion.Config(block_sizes=[32]))
        for value in (0.5, -2.75, 0.5):
            with self.subTest(value=value):
                torch.testing.assert_close(
                    compiled(out, value), torch.full_like(out, value), rtol=0, atol=0
                )

    def test_literal_result_rounds_before_widening(self) -> None:
        """Integer/float literals round the result, with explicit FP32 controls."""
        torch.manual_seed(0)
        for dtype in (torch.float16, torch.bfloat16, torch.float32):
            x = torch.randn(8, 64, device=DEVICE, dtype=dtype)
            with self.subTest(dtype=dtype):
                _, out = code_and_output(literal_arith_then_widen, (x,))
                values = [
                    (x * 3).float(),
                    (x * 0.0657).float(),
                    (x + 0.1).float(),
                    (0.1 - x).float(),
                    (x / 3).float(),
                    x.float() * 3,
                    x.float() + 0.1,
                    torch.add(x, x, alpha=3).float(),
                ]
                # Power-of-two scaling is exact in FP32, so the witness does
                # not depend on FMA contraction. Its 0.2 inner product still
                # cannot be rounded to half before adding the tensor value.
                values.append(torch.add(x, 0.1, alpha=2).float())
                expected = torch.stack(values)
                torch.testing.assert_close(out, expected, rtol=0, atol=0)
                if dtype != torch.float32:
                    self.assertFalse(torch.equal(expected[0], expected[5]))

    def test_a_scaled_sum_of_booleans_is_an_or(self) -> None:
        """The scale is a boolean too: ``alpha=2`` made a 2 or a 3 of the sum."""
        x = torch.tensor([0, 0, 1, 1], device=DEVICE)
        y = torch.tensor([0, 1, 0, 1], device=DEVICE)
        _, out = code_and_output(boolean_sums, (x, y))
        either = ((x > 0) | (y > 0)).int()
        first = x.int()
        want = torch.stack([either, either, first, first])
        self.assertEqual(out.tolist(), want.tolist())

    def test_scalar_stays_float32_in_half_math(self) -> None:
        """Each op rounds only its result to the 16-bit dtype, bit for bit
        like eager, both for ``1.0 / n`` and for a float kernel argument."""
        torch.manual_seed(0)
        for dtype in (torch.float16, torch.bfloat16):
            x = torch.randn(40, 111, device=DEVICE, dtype=dtype) * 3
            with self.subTest(dtype=dtype):
                _, out = code_and_output(scalar_arith, (x, 0.0657))
                torch.testing.assert_close(
                    out, _scalar_arith_reference(x, 0.0657), rtol=0, atol=0
                )

    def test_half_carry_keeps_its_dtype(self) -> None:
        """A float32 scalar added to a 16-bit loop carry leaves the carry
        16-bit, rounded at each step like eager."""
        torch.manual_seed(0)
        for dtype in (torch.float16, torch.bfloat16):
            x = torch.randn(64, 64, device=DEVICE, dtype=dtype)
            with self.subTest(dtype=dtype):
                _, out = code_and_output(scalar_carry, (x, 0.013))
                acc = torch.zeros(64, dtype=dtype, device=DEVICE)
                for start in range(0, 64, 16):
                    acc = acc + 0.013
                    acc = acc + x[:, start : start + 16].sum(-1) * (1.0 / 64)
                torch.testing.assert_close(out, acc, rtol=0, atol=0)

    def test_int_scalar_stays_float32_in_half_math(self) -> None:
        """An int kernel argument or a dynamic size computes at float32 like
        eager, so 2049 is not rounded to 2048 in fp16 (257 to 256 in bf16)."""
        torch.manual_seed(0)
        for dtype in (torch.float16, torch.bfloat16):
            x = torch.randn(40, 257, device=DEVICE, dtype=dtype) * 3
            with self.subTest(dtype=dtype):
                _, out = code_and_output(int_scalar_arith, (x, 2049))
                expected = torch.stack(
                    [x * 2049, x + 2049, 2257 - x, x / 257, x * 2049 + x * 2049]
                )
                torch.testing.assert_close(out, expected, rtol=0, atol=0)

    def test_full_slice_size_scalars_stay_float32_in_half_math(self) -> None:
        """Scalars computed from a full slice's size, constants with static
        shapes, compute at float32 like eager: neither 257 / 3 nor 1 / 257 is
        rounded to the 16-bit dtype first, nor 2257 to 2256."""
        torch.manual_seed(0)
        for dtype in (torch.float16, torch.bfloat16):
            x = torch.randn(40, 257, device=DEVICE, dtype=dtype) * 3
            with self.subTest(dtype=dtype):
                _, out = code_and_output(row_size_arith, (x,))
                expected = torch.stack([x + 257 / 3, x * (1.0 / 257), 2257 - x])
                torch.testing.assert_close(out, expected, rtol=0, atol=0)

    @skipIfRocm("ROCm 16-bit reciprocal results differ from ROCm eager")
    def test_half_reciprocal_is_rounded(self) -> None:
        """``reciprocal`` rounds to the 16-bit dtype before the next op, as
        does ``s / x``, which traces through it."""
        torch.manual_seed(0)
        for dtype in (torch.float16, torch.bfloat16):
            x = torch.randn(40, 111, device=DEVICE, dtype=dtype) * 2
            w = torch.randn(40, 111, device=DEVICE, dtype=dtype)
            with self.subTest(dtype=dtype):
                _, out = code_and_output(reciprocal_then_mul, (x, w))
                expected = torch.stack([torch.reciprocal(x) * w, 7.3 / x])
                torch.testing.assert_close(out, expected, rtol=0, atol=0)


@onlyBackends(["triton"])
@skipIfTileIR("calls libdevice")
@skipIfRefEager("reads a selected config")
def test_rounding_a_tunable_times_a_runtime_integer():
    @helion.kernel(
        static_shapes=False,
        autotune_effort="none",
        config=helion.Config(block_sizes=[16], e=0.7),
    )
    def apply(x, m: int):
        out = torch.empty([3, x.size(0)], dtype=x.dtype, device=x.device)
        for tile in hl.tile(x.size(0)):
            e = hl.register_tunable("e", EnumFragment((0.7, 0.1)))
            u = x[tile]
            out[0, tile] = u * math.floor(e * m)
            out[1, tile] = u * math.ceil(e * m)
            out[2, tile] = u * math.trunc(e * m)
        return out

    x = torch.ones(16, dtype=torch.float64, device=DEVICE)
    for m in (10, -10, 10**7 + 1):
        expect = torch.stack(
            [x * op(0.7 * m) for op in (math.floor, math.ceil, math.trunc)]
        )
        torch.testing.assert_close(apply(x, m), expect, atol=0, rtol=0)


@onlyBackends(["cute"])
@skipIfRefEager("checks fragment lowering")
def test_fragment_takes_a_runtime_integer_scale_before_fp32_conversion():
    @helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
    def apply(x, scale: float):
        out = torch.empty_like(x)
        for t in hl.tile(x.size(0), block_size=1):
            u = x[t, :, :]
            out[t, :, :] = torch.addcmul(u, u, u, value=scale)
        return out

    x = torch.ones((3, 16, 16), dtype=torch.int32, device=DEVICE)
    torch.testing.assert_close(apply(x, 16777217.0), torch.full_like(x, 16777218))
